"""Modelo general: junta los tres submodelos y pronostica el día por Monte Carlo.

Es la "cañería" del profesor: los pacientes entran según el submodelo de llegadas, pasan por
la ventanilla y los puestos a la velocidad del submodelo de despacho, y lo que se acumula en
el camino es la sala de espera, que el submodelo de ocupación traduce en personas.

Cada réplica sortea quién llega y a qué hora, cuánto se demora cada atención y cuántos
acompañantes trae cada uno. Con cientos de réplicas sale, para cada paciente y para cada
franja, un valor típico (la mediana) y un rango (percentiles 10 y 90).

El pronóstico se puede hacer antes del día (solo con la agenda y el turno) o durante el día,
condicionado a lo que ya se registró hasta el minuto t0.
"""
from __future__ import annotations

import warnings
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import (DURACION_FRANJA, ESPERA_CURVA_MIN, GRUPOS, HORIZONTE_MIN, N_FRANJAS, SILLAS, TIPOS,
                     Servicio, etiqueta_franja)
from .des import Pacientes, Recorrido, _presentes, personas_en_sala, simular
from .submodelos import Modelo

CAMPOS = ["llamado_v", "confirmacion", "llamado1", "fin1", "llamado2", "fin2"]


@dataclass
class Estado:
    """Lo registrado en el día hasta el minuto t0 (una fila por visita, formato del registro)."""
    t0: float
    registro: pd.DataFrame


def _fijos(fijos: pd.DataFrame, t0: float, modelo: Modelo, rng: np.random.Generator):
    """Traduce lo registrado hasta t0 en la condición inicial del motor de colas."""
    md = modelo.despacho
    n = len(fijos)
    curva = (fijos["tipo"] == "Curva de glucosa").to_numpy()
    llv, conf, ll1, f1, ll2, f2 = (fijos[c].to_numpy(float) for c in CAMPOS)
    tipos = fijos["tipo"].to_numpy()
    vent = md.tiempos_ventanilla(n, rng)
    box1 = md.duraciones(tipos, rng); box2 = np.where(curva, md.duraciones(tipos, rng), 0)
    entrada = np.full(n, float(t0)); etapa = np.zeros(n, int); orden = fijos["llegada"].to_numpy(float).copy()
    sin_factor = np.zeros(n, bool)

    hecho = np.where(curva, ~np.isnan(f2), ~np.isnan(f1))
    en_box2 = curva & ~np.isnan(ll2) & np.isnan(f2)
    espera2 = curva & ~np.isnan(f1) & np.isnan(ll2)
    en_box1 = ~np.isnan(ll1) & np.isnan(f1)
    espera_box = ~np.isnan(conf) & np.isnan(ll1)
    en_vent = ~np.isnan(llv) & np.isnan(conf)

    def restante(base, tm, desde):
        f = np.array([md.velocidad.get(x, 1.0) if isinstance(x, str) else 1.0 for x in tm])
        total = base * f
        pasado = t0 - desde
        return np.where(total > pasado, total - pasado, rng.exponential(1.0, len(total)) + 0.2)

    vent[en_vent] = np.maximum(vent[en_vent] - (t0 - llv[en_vent]), 0.2)
    etapa[en_vent] = 5; orden[en_vent] = llv[en_vent]
    cita = fijos["hora_agendada"].to_numpy(float) if "hora_agendada" in fijos else np.full(n, np.nan)
    urg_f = fijos["urgencia"].to_numpy(bool)
    turno = np.where(urg_f | np.isnan(cita), conf, np.fmax(conf, cita))   # fila de los puestos por hora de la cita
    etapa[espera_box] = 1; orden[espera_box] = turno[espera_box]
    etapa[espera2] = 2; entrada[espera2] = np.maximum(f1[espera2] + ESPERA_CURVA_MIN, t0)
    orden[espera2] = entrada[espera2]
    etapa[en_box1] = 3; orden[en_box1] = ll1[en_box1]; sin_factor[en_box1] = True
    box1[en_box1] = restante(box1[en_box1], fijos["func1"].to_numpy()[en_box1], ll1[en_box1])
    etapa[en_box2] = 4; orden[en_box2] = ll2[en_box2]; sin_factor[en_box2] = True
    box2[en_box2] = restante(box2[en_box2], fijos["func2"].to_numpy()[en_box2], ll2[en_box2])
    entrada[hecho] = np.nan
    puesto = np.full(n, np.nan)
    if n:
        puesto[en_box1] = fijos["puesto1"].to_numpy(float)[en_box1]
        puesto[en_box2] = fijos["puesto2"].to_numpy(float)[en_box2]
    conocidos = {c: v for c, v in zip(CAMPOS, (llv, conf, ll1, f1, ll2, f2))}
    return entrada, etapa, orden, vent, box1, box2, sin_factor, puesto, conocidos


def muestrear_dia(modelo: Modelo, agenda: pd.DataFrame, servicio: Servicio, rng: np.random.Generator,
                  estado: Estado | None = None, sondas: bool = False):
    """Una réplica del día. Devuelve los pacientes para el motor, sus acompañantes, los tiempos
    ya conocidos (que reemplazan a los simulados) y la identidad de cada paciente."""
    ml, md, mo = modelo.llegadas, modelo.despacho, modelo.ocupacion
    t0 = estado.t0 if estado else 0.0
    ag = agenda
    columnas = ["id_visita", "id_agenda", "hora_agendada", "llegada", "puesto1", "puesto2", "acompanantes"] + CAMPOS
    fijos = pd.DataFrame({**{c: pd.Series(dtype=float) for c in columnas},
                          **{c: pd.Series(dtype=object) for c in ["grupo", "tipo", "programa", "func1", "func2"]},
                          "urgencia": pd.Series(dtype=bool)})
    if estado is not None and len(estado.registro):
        fijos = estado.registro[estado.registro["llegada"] <= t0]
        ya = set(fijos["id_agenda"].dropna().astype(int))
        ag = agenda[~agenda["id_agenda"].isin(ya)]

    grupos = ag["grupo"].to_numpy(); tipos = ag["tipo"].to_numpy(); ids = ag["id_agenda"].to_numpy()
    hora = ag["hora_agendada"].to_numpy(float)
    p = np.array([ml.asistencia[(g, t)] for g, t in zip(grupos, tipos)])
    llegada = np.empty(len(hora))
    if t0 <= 0:
        for g in GRUPOS:
            for t in TIPOS:
                sel = (grupos == g) & (tipos == t)
                if sel.any():
                    llegada[sel] = hora[sel] + ml.adelanto(g, t, sel.sum(), rng)
    else:
        # Quien no ha llegado a las t0: o llega después (con la parte de su distribución de
        # llegada posterior a t0) o no viene. Su probabilidad de venir se corrige por eso.
        pozo = {(g, t): ml.adelanto(g, t, 600, rng) for g in GRUPOS for t in TIPOS}
        for i in range(len(hora)):
            muestra = pozo[(grupos[i], tipos[i])]
            cond = muestra[hora[i] + muestra >= t0]
            f = len(cond) / len(muestra)
            p[i] = p[i] * f / (p[i] * f + 1 - p[i]) if f > 0 else 0.0
            llegada[i] = hora[i] + (rng.choice(cond) if len(cond) else 0.0)
    asiste = rng.random(len(hora)) < p
    grupos, tipos, ids, hora_cita = grupos[asiste], tipos[asiste], ids[asiste], hora[asiste]
    llegada = np.clip(llegada[asiste], max(t0, 0), None)

    ug, ul = [], []
    for k in range(N_FRANJAS):
        a, b = max(k * DURACION_FRANJA, t0), (k + 1) * DURACION_FRANJA
        if b <= a:
            continue
        n = rng.poisson(ml.urgencias_franja[k] * (b - a) / DURACION_FRANJA)
        ul += list(rng.uniform(a, b, n))
        ug += list(rng.choice(GRUPOS, n, p=[ml.mezcla_urgencias[g] for g in GRUPOS]))
    s_g, s_t, s_l, s_u, s_id = [], [], [], [], []
    if sondas:
        # Dos pacientes de prueba que "llegan ahora": uno agendado y uno de urgencia.
        s_g, s_t, s_l, s_u = ["Adulto (15-64)"] * 2, ["Sangre"] * 2, [t0, t0], [False, True]
        s_id = ["sonda_agendado", "sonda_urgencia"]

    n_nuevos = len(llegada) + len(ug) + len(s_g)
    t_nuevos = np.concatenate([tipos, np.array(["Sangre"] * len(ug) + s_t, dtype=object)])
    l_nuevos = np.concatenate([llegada, np.array(ul + s_l, float)])
    c_nuevos = t_nuevos == "Curva de glucosa"

    ent_f, eta_f, ord_f, v_f, b1_f, b2_f, sf_f, pu_f, con_f = _fijos(fijos, t0, modelo, rng)
    grupos_all = np.concatenate([fijos["grupo"].to_numpy(), grupos, np.array(ug + s_g, dtype=object)])
    tipos_all = np.concatenate([fijos["tipo"].to_numpy(), t_nuevos])
    ident = np.concatenate([np.array([f"v{int(x)}" for x in fijos["id_visita"]], dtype=object),
                            np.array([f"a{int(x)}" for x in ids], dtype=object),
                            np.array(["u"] * len(ug) + s_id, dtype=object)])
    pac = Pacientes(
        llegada=np.concatenate([fijos["llegada"].to_numpy(float), l_nuevos]),
        curva=tipos_all == "Curva de glucosa",
        urgencia=np.concatenate([fijos["urgencia"].to_numpy(bool), np.zeros(len(llegada), bool),
                                 np.ones(len(ug), bool), np.array(s_u, bool)]),
        ventanilla=np.concatenate([v_f, md.tiempos_ventanilla(n_nuevos, rng)]),
        box1=np.concatenate([b1_f, md.duraciones(t_nuevos, rng)]),
        box2=np.concatenate([b2_f, np.where(c_nuevos, md.duraciones(t_nuevos, rng), 0)]),
        entrada=np.concatenate([ent_f, l_nuevos]),
        etapa=np.concatenate([eta_f, np.zeros(n_nuevos, int)]),
        orden=np.concatenate([ord_f, l_nuevos]),
        sin_factor=np.concatenate([sf_f, np.zeros(n_nuevos, bool)]),
        puesto_ini=np.concatenate([pu_f, np.full(n_nuevos, np.nan)]),
        hora_cita=np.concatenate([np.where(fijos["urgencia"].to_numpy(bool), np.nan,
                                           fijos["hora_agendada"].to_numpy(float)),
                                  hora_cita, np.full(len(ug) + len(s_g), np.nan)]))
    conocidos = {c: np.concatenate([con_f[c], np.full(n_nuevos, np.nan)]) for c in CAMPOS}
    acomp = rng.poisson(mo.medias(grupos_all, tipos_all)).astype(float)
    # Los acompañantes que anotó recepción se usan tal cual.
    anotados = fijos["acompanantes"].to_numpy(float) if "acompanantes" in fijos else np.full(len(fijos), np.nan)
    sabe = ~np.isnan(anotados)
    acomp[: len(fijos)][sabe] = anotados[sabe]
    es_sonda = np.array([str(x).startswith("sonda") for x in ident])
    acomp[es_sonda] = 0
    return pac, acomp, conocidos, ident


def suponer_sin_confirmar(registro: pd.DataFrame, agenda: pd.DataFrame, modelo: Modelo, t0: float) -> pd.DataFrame:
    """Antes de la ventanilla no se sabe a qué viene cada paciente: solo su número, su llegada y
    si sacó número de urgencia. Para estimar, se supone lo más probable:

    - con hora: es la cita pendiente cuya llegada esperada (hora de la cita más la anticipación
      que aprendió el submodelo de llegadas) queda más cerca de su hora de llegada. Así esa cita
      no se vuelve a contar como alguien que todavía puede llegar;
    - urgencia: examen de sangre y el grupo de edad más común entre las urgencias.

    Cuando confirma en ventanilla, lo supuesto se reemplaza por lo anotado.
    """
    r = registro.copy()
    falta = (r["llegada"] <= t0) & r["confirmacion"].isna() & r["tipo"].isna()
    if not falta.any():
        return r
    ml = modelo.llegadas
    confirmadas = set(r.loc[~falta, "id_agenda"].dropna().astype(int))
    pend = agenda[~agenda["id_agenda"].isin(confirmadas)].copy()
    pend["esperada"] = pend["hora_agendada"].to_numpy(float) + np.array(
        [ml.adelanto_media[(g, t)] for g, t in zip(pend["grupo"], pend["tipo"])], float)
    grupo_urg = max(ml.mezcla_urgencias, key=ml.mezcla_urgencias.get) if ml.mezcla_urgencias else GRUPOS[1]
    for c in ["grupo", "tipo", "programa"]:
        r[c] = r[c].astype(object)
    for i in r.index[falta].to_numpy()[np.argsort(r.loc[falta, "llegada"].to_numpy(), kind="stable")]:
        if r.at[i, "urgencia"] or pend.empty:
            r.at[i, "tipo"], r.at[i, "grupo"] = "Sangre", grupo_urg
            continue
        k = (pend["esperada"] - r.at[i, "llegada"]).abs().idxmin()
        c = pend.loc[k]
        r.at[i, "id_agenda"], r.at[i, "hora_agendada"] = float(c["id_agenda"]), float(c["hora_agendada"])
        r.at[i, "grupo"], r.at[i, "tipo"] = c["grupo"], c["tipo"]
        pend = pend.drop(k)
    return r


def completar(rec: Recorrido, conocidos: dict) -> Recorrido:
    for c in CAMPOS:
        k = conocidos[c]
        setattr(rec, c, np.where(np.isnan(k), getattr(rec, c), k))
    return rec


def _filtrar(obj, mask: np.ndarray):
    return type(obj)(**{k: (v[mask] if isinstance(v, np.ndarray) else v) for k, v in obj.__dict__.items()})


@dataclass
class Pronostico:
    personas: np.ndarray          # réplicas x minutos
    tabla: pd.DataFrame           # por franja
    por_paciente: pd.DataFrame    # tiempos estimados de cada paciente
    total_pacientes: np.ndarray   # pacientes atendidos en el día, por réplica
    inicios: list                 # por réplica: minutos en que empieza una atención en un puesto
    sondas: dict                  # "agendado"/"urgencia" -> esperas simuladas de quien llega en t0
    umbral: float
    t0: float

    @property
    def banda(self) -> dict:
        q = np.percentile(self.personas, [10, 50, 90], axis=0)
        return {"p10": q[0], "p50": q[1], "p90": q[2]}

    @property
    def franja_pico(self) -> int:
        return int(self.tabla["Personas máx. (mediana)"].to_numpy().argmax())

    def atenciones(self, desde: float, hasta: float) -> np.ndarray:
        """Cuántas atenciones empiezan en los puestos entre 'desde' y 'hasta', en cada réplica."""
        return np.array([((x >= desde) & (x < hasta)).sum() for x in self.inicios])


def pronosticar(modelo: Modelo, agenda: pd.DataFrame, servicio: Servicio, replicas: int = 200,
                semilla: int = 0, estado: Estado | None = None) -> Pronostico:
    rng = np.random.default_rng(semilla)
    puestos = servicio.puestos_por_franja()
    factores = modelo.despacho.factores(servicio)
    sondas = estado is not None
    P = np.empty((replicas, HORIZONTE_MIN))
    Ev = np.full((replicas, N_FRANJAS), np.nan); Eb = np.full((replicas, N_FRANJAS), np.nan)
    Et = np.full((replicas, N_FRANJAS), np.nan)
    L = np.zeros((replicas, N_FRANJAS)); A = np.zeros((replicas, N_FRANJAS))
    Up = np.zeros((replicas, N_FRANJAS)); Uv = np.zeros((replicas, N_FRANJAS))
    total = np.zeros(replicas, int)
    inicios, s_esp = [], defaultdict(list)
    acum = defaultdict(lambda: defaultdict(list))
    jornada = np.arange(N_FRANJAS * DURACION_FRANJA)
    for r in range(replicas):
        pac, acomp, conocidos, ident = muestrear_dia(modelo, agenda, servicio, rng, estado, sondas)
        es_sonda = np.array([str(x).startswith("sonda") for x in ident])
        ventanillas = servicio.ventanillas_por_franja()
        # Los dos pacientes de prueba ("si llega alguien ahora") se simulan aparte, cada uno con los
        # que llegan hasta una hora y media después: así no atrasan a los pacientes de verdad.
        cerca = pac.llegada < (estado.t0 if estado else 0) + 90
        for nombre in ("agendado", "urgencia"):
            j = np.where(ident == f"sonda_{nombre}")[0]
            if len(j):
                sel = (cerca & ~es_sonda) | (ident == f"sonda_{nombre}")
                rs = completar(simular(_filtrar(pac, sel), puestos, ventanillas, factores),
                               {c: v[sel] for c, v in conocidos.items()})
                k = int(np.where(ident[sel] == f"sonda_{nombre}")[0][0])
                s_esp[nombre].append(rs.llamado1[k] - pac.llegada[j[0]])
        pac, acomp, ident = _filtrar(pac, ~es_sonda), acomp[~es_sonda], ident[~es_sonda]
        conocidos = {c: v[~es_sonda] for c, v in conocidos.items()}
        rec = completar(simular(pac, puestos, ventanillas, factores), conocidos)
        P[r] = personas_en_sala(pac, rec, acomp)
        total[r] = len(pac)
        ini = np.concatenate([rec.llamado1, rec.llamado2]); ini = ini[~np.isnan(ini)]
        inicios.append(ini)
        A[r] = np.bincount(np.clip((ini // DURACION_FRANJA).astype(int), 0, N_FRANJAS - 1), minlength=N_FRANJAS)
        k = np.clip((pac.llegada // DURACION_FRANJA).astype(int), 0, N_FRANJAS - 1)
        ev = rec.llamado_v - pac.llegada; eb = rec.llamado1 - rec.confirmacion; et = rec.llamado1 - pac.llegada
        L[r] = np.bincount(k, minlength=N_FRANJAS)
        for j in np.unique(k):
            sel = k == j
            Ev[r, j] = np.nanmean(ev[sel]); Eb[r, j] = np.nanmean(eb[sel]); Et[r, j] = np.nanmean(et[sel])
        ocup = _presentes(rec.llamado1, rec.fin1) + _presentes(rec.llamado2, rec.fin2)
        vent = _presentes(rec.llamado_v, rec.confirmacion)
        Up[r] = ocup[jornada].reshape(N_FRANJAS, DURACION_FRANJA).mean(axis=1)
        Uv[r] = vent[jornada].reshape(N_FRANJAS, DURACION_FRANJA).mean(axis=1)
        salida = rec.salida
        for i, x in enumerate(ident):
            if x != "u":
                d = acum[x]
                d["llegada"].append(pac.llegada[i]); d["llamado"].append(rec.llamado1[i])
                d["ventanilla"].append(rec.llamado_v[i])
                d["llamado2"].append(rec.llamado2[i]); d["salida"].append(salida[i])

    bloques = P[:, : N_FRANJAS * DURACION_FRANJA].reshape(replicas, N_FRANJAS, DURACION_FRANJA).max(axis=2)
    mo = modelo.ocupacion
    prob = (bloques > mo.umbral).mean(axis=0)
    k_ag = np.clip((agenda["hora_agendada"] // DURACION_FRANJA).astype(int), 0, N_FRANJAS - 1)
    mezcla = agenda["tipo"].value_counts(normalize=True).to_dict() if len(agenda) else {t: 1 / 3 for t in TIPOS}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # franjas sin llegadas en ninguna réplica
        ev_m, eb_m = np.nanmean(Ev, axis=0), np.nanmean(Eb, axis=0)
        et_m = np.nanpercentile(Et, 90, axis=0)
    tabla = pd.DataFrame({
        "Franja": [etiqueta_franja(k) for k in range(N_FRANJAS)],
        "Agendados": np.bincount(k_ag, minlength=N_FRANJAS)[:N_FRANJAS],
        "Llegadas esperadas": L.mean(axis=0),
        "Puestos": puestos,
        "Capacidad (pac/h)": modelo.despacho.capacidad_hora(servicio, mezcla).round(0),
        "Atenciones esperadas": A.mean(axis=0),
        "Espera en ventanilla (min)": ev_m,
        "Espera por el puesto (min)": eb_m,
        "Espera total P90 (min)": et_m,
        "Uso de puestos (%)": 100 * Up.mean(axis=0) / np.array(puestos),
        "Uso de ventanillas (%)": 100 * Uv.mean(axis=0) / np.maximum(servicio.ventanillas_por_franja(), 1),
        "Personas máx. (mediana)": np.median(bloques, axis=0).round(0),
        "Personas máx. (P90)": np.percentile(bloques, 90, axis=0).round(0),
        "Prob. sala llena": (bloques >= SILLAS).mean(axis=0),
        "Prob. de colapso": prob,
    })
    tabla["Estado"] = np.select([prob >= 0.5, prob >= 0.2], ["Colapso probable", "Riesgo"], "Normal")

    filas = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for x, d in acum.items():
            ll, la, l2, sa, lv = (np.array(d[c], float) for c in ("llegada", "llamado", "llamado2", "salida",
                                                                  "ventanilla"))
            esp = la - ll
            hay2 = (~np.isnan(l2)).any()
            filas.append({"id": x, "replicas": len(ll), "llegada": np.median(ll),
                          "ventanilla": np.nanmedian(lv),
                          "salida_p10": np.nanpercentile(sa, 10), "salida_p90": np.nanpercentile(sa, 90),
                          "llamado": np.nanmedian(la), "llamado_p10": np.nanpercentile(la, 10),
                          "llamado_p90": np.nanpercentile(la, 90), "espera": np.nanmedian(esp),
                          "espera_p90": np.nanpercentile(esp, 90), "salida": np.nanmedian(sa),
                          "llamado2": np.nanmedian(l2) if hay2 else np.nan,
                          "llamado2_p90": np.nanpercentile(l2, 90) if hay2 else np.nan})
    por_paciente = pd.DataFrame(filas, columns=["id", "replicas", "llegada", "ventanilla", "llamado", "llamado_p10",
                                                "llamado_p90", "espera", "espera_p90", "salida", "salida_p10",
                                                "salida_p90", "llamado2", "llamado2_p90"])
    por_paciente["prob_llega"] = por_paciente["replicas"] / replicas
    return Pronostico(P, tabla, por_paciente, total, inicios, {k: np.array(v) for k, v in s_esp.items()},
                      mo.umbral, estado.t0 if estado else 0.0)


def capacidad_maxima(modelo: Modelo, servicio: Servicio, desde: float, hasta: float, mezcla: dict) -> float:
    """Atenciones que cabrían entre 'desde' y 'hasta' si los puestos nunca se quedaran sin pacientes."""
    cap = modelo.despacho.capacidad_hora(servicio, mezcla)
    total = 0.0
    for k in range(N_FRANJAS):
        a, b = max(k * DURACION_FRANJA, desde), min((k + 1) * DURACION_FRANJA, hasta)
        if b > a:
            total += cap[k] * (b - a) / 60
    return total


def estado_puestos(modelo: Modelo, registro: pd.DataFrame, servicio: Servicio, t0: float,
                   semilla: int = 0) -> pd.DataFrame:
    """Para el personal: qué puestos están ocupados y cuándo se liberaría cada uno."""
    rng = np.random.default_rng(semilla)
    md = modelo.despacho
    k = min(int(t0 // DURACION_FRANJA), N_FRANJAS - 1)
    activos = servicio.puestos_por_franja()[k]
    filas = []
    for p in range(1, max(servicio.puestos_por_franja()) + 1):
        tm = servicio.funcionarias[p - 1]
        fila = {"Puesto": p, "Funcionaria": tm, "Velocidad": md.velocidad.get(tm, 1.0)}
        ocupante = None
        if len(registro):
            for etapa in (1, 2):
                sel = registro[(registro[f"puesto{etapa}"] == p) & registro[f"llamado{etapa}"].notna()
                               & registro[f"fin{etapa}"].isna()]
                if len(sel):
                    ocupante = (sel.iloc[0], etapa)
        if ocupante is not None:
            v, etapa = ocupante
            d = md.duraciones(np.array([v["tipo"]] * 3000, dtype=object), rng) * md.velocidad.get(tm, 1.0)
            pasado = t0 - v[f"llamado{etapa}"]
            resto = d[d > pasado] - pasado
            if len(resto) < 30:
                resto = rng.exponential(1.0, 300) + 0.2
            fila.update({"Estado": "Atendiendo", "Examen": v["tipo"], "Número": int(v["numero"]) if "numero" in v else int(v["id_visita"]),
                         "Minutos en el puesto": pasado,
                         "Se libera en (min)": float(np.median(resto)),
                         "A más tardar (min, P90)": float(np.percentile(resto, 90))})
        elif p <= activos:
            fila.update({"Estado": "Libre", "Examen": "", "Número": None, "Minutos en el puesto": np.nan,
                         "Se libera en (min)": 0.0, "A más tardar (min, P90)": 0.0})
        else:
            fila.update({"Estado": "Cerrado", "Examen": "", "Número": None, "Minutos en el puesto": np.nan,
                         "Se libera en (min)": np.nan, "A más tardar (min, P90)": np.nan})
        filas.append(fila)
    return pd.DataFrame(filas)
