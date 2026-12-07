"""Registro en vivo de un día de demostración (lo que usa el personal en el panel).

Eventos de cada visita, cada uno un clic (OE1):

  Sacar número        -> el paciente saca su número en el tótem (con hora o urgencia)
  Llamar número       -> la ventanilla llama al siguiente de la fila
  Confirmar           -> la ventanilla anota a qué viene (cita o examen, edad, programa) y lo
                         deja en la fila de los puestos
  Llamar al siguiente -> la funcionaria de un puesto libre llama al siguiente
  Terminó             -> la funcionaria cierra la toma

Antes de la ventanilla nadie sabe a qué viene el paciente: el registro solo tiene su número,
la hora de llegada y si es urgencia. El examen, la edad y el programa aparecen al confirmar.

Prioridades (las mismas en el panel y en el motor de colas):
  ventanilla: urgencias primero; después, por orden de llegada.
  puestos:    urgencias; después la segunda toma de la curva de glucosa (tiene hora fija);
              después cada agendado según la hora de su cita (o la de confirmación si llegó
              atrasado). Quien llegó temprano pasa antes solo si no hay otro a quien ya le toca.

En la demostración, además, el resto de los pacientes son virtuales: al avanzar el reloj, el
hospital virtual sigue desde lo que está anotado en el registro, con sus tiempos verdaderos y
con la dotación que tenga el día en ese momento. Así, si el personal sigue una recomendación
(abrir otra ventanilla, habilitar un puesto), los pacientes virtuales lo notan de verdad.
"""
from __future__ import annotations

import time
from datetime import date

import numpy as np
import pandas as pd

from . import db
from .config import (DURACION_FRANJA, ESPERA_CURVA_MIN, GRUPOS, HORIZONTE_MIN, JORNADA_MIN, N_FRANJAS,
                     PROGRAMAS, TIPOS, Mundo, Servicio)
from .des import Pacientes, simular
from .indicadores import personas_por_minuto
from .mundo import lognormal, nivel_de

COLUMNAS = ["fecha", "id_visita", "id_agenda", "hora_agendada", "grupo", "tipo", "programa", "urgencia",
            "llegada", "llamado_v", "confirmacion", "llamado1", "fin1", "llamado2", "fin2", "puesto1", "puesto2",
            "func1", "func2", "acompanantes", "fuente"]
TIEMPOS = ["llamado_v", "confirmacion", "llamado1", "fin1", "llamado2", "fin2"]
TOQUES = list(range(15, 270, 30)) + [330, 420]      # cuándo la pantalla pide el toque del estado de la sala


# ------------------------------------------------------------------ reloj y lectura
def reloj(fecha: str) -> float:
    with db.closing(db.conectar()) as con:
        con.execute("CREATE TABLE IF NOT EXISTS reloj (fecha TEXT PRIMARY KEY, minuto REAL)")
        fila = con.execute("SELECT minuto FROM reloj WHERE fecha = ?", (fecha,)).fetchone()
    return float(fila[0]) if fila else 0.0


def fijar_reloj(fecha: str, minuto: float) -> None:
    with db.closing(db.conectar()) as con:
        con.execute("CREATE TABLE IF NOT EXISTS reloj (fecha TEXT PRIMARY KEY, minuto REAL)")
        con.execute("INSERT OR REPLACE INTO reloj VALUES (?, ?)", (fecha, float(minuto)))
        con.commit()


def registro(fecha: str) -> pd.DataFrame:
    r = db.leer("registro", fecha)
    if not len(r):
        vacio = pd.DataFrame({c: pd.Series(dtype=float) for c in COLUMNAS})
        for c in ["fecha", "grupo", "tipo", "programa", "func1", "func2", "fuente"]:
            vacio[c] = vacio[c].astype(object)
        vacio["urgencia"] = vacio["urgencia"].astype(bool)
        return numerar(vacio)
    r["urgencia"] = r["urgencia"].astype(bool)
    # una columna sin ningún valor vuelve de SQLite como texto vacío: se deja como número
    for c in ["id_visita", "id_agenda", "hora_agendada", "llegada", "puesto1", "puesto2", "acompanantes"] + TIEMPOS:
        r[c] = pd.to_numeric(r[c], errors="coerce")
    for c in ["func1", "func2", "grupo", "tipo", "programa"]:
        r[c] = r[c].astype(object).where(r[c].notna(), None)
    return numerar(r)


def numerar(r: pd.DataFrame) -> pd.DataFrame:
    """El número del tótem: correlativo por orden de llegada (1, 2, 3...)."""
    r = r.copy()
    r["numero"] = 0
    if len(r):
        orden = r.sort_values(["llegada", "id_visita"], kind="stable").index
        r.loc[orden, "numero"] = np.arange(1, len(r) + 1)
    return r


def _guardar(fecha: str, r: pd.DataFrame) -> None:
    db.ejecutar("DELETE FROM registro WHERE fecha = ?", (fecha,))
    if len(r):
        db.escribir(r[COLUMNAS].sort_values("llegada", kind="stable"), "registro")


def _verdad(fecha: str) -> pd.DataFrame:
    v = db.leer("verdad_pacientes", fecha)
    v["urgencia"] = v["urgencia"].astype(bool)
    v["anota"] = v["anota"].astype(bool)
    return v


# ------------------------------------------------------------------ hospital virtual
def _simular_desde(t: float, r: pd.DataFrame, v: pd.DataFrame, servicio: Servicio):
    """Sigue el día desde el estado del registro a las t, con los tiempos verdaderos."""
    m = Mundo()
    fact = [m.velocidad_func.get(f, 1.0) for f in servicio.funcionarias]
    llegados = r.set_index("id_visita")
    ids = v["id_visita"].to_numpy()
    n = len(v)
    lleg = v["llegada"].to_numpy(float)
    entrada = np.where(lleg > t, lleg, t)
    etapa = np.zeros(n, int); orden = lleg.copy()
    vent = v["t_ventanilla"].to_numpy(float).copy()
    box1 = v["box1"].to_numpy(float).copy(); box2 = v["box2"].to_numpy(float).copy()
    sin_factor = np.zeros(n, bool); puesto = np.full(n, np.nan)
    conocidos = {c: np.full(n, np.nan) for c in TIEMPOS}
    curva = (v["tipo"] == "Curva de glucosa").to_numpy()
    for j, i in enumerate(ids):
        if i not in llegados.index:
            continue
        x = llegados.loc[i]
        val = {c: float(x[c]) if pd.notna(x[c]) else np.nan for c in TIEMPOS}
        for c in TIEMPOS:
            conocidos[c][j] = val[c]
        orden[j] = float(x["llegada"])
        llv, conf, ll1, f1, ll2, f2 = (val[c] for c in TIEMPOS)
        if (curva[j] and not np.isnan(f2)) or (not curva[j] and not np.isnan(f1)):
            entrada[j] = np.nan
        elif not np.isnan(ll2):
            etapa[j] = 4; puesto[j] = x["puesto2"]; sin_factor[j] = True
            box2[j] = max(box2[j] * m.velocidad_func.get(x["func2"], 1.0) - (t - ll2), 0.05)
        elif not np.isnan(f1):
            etapa[j] = 2; entrada[j] = max(f1 + ESPERA_CURVA_MIN, t); orden[j] = entrada[j]
        elif not np.isnan(ll1):
            etapa[j] = 3; puesto[j] = x["puesto1"]; sin_factor[j] = True
            box1[j] = max(box1[j] * m.velocidad_func.get(x["func1"], 1.0) - (t - ll1), 0.05)
        elif not np.isnan(conf):
            etapa[j] = 1
            hc = v["hora_agendada"].iloc[j]
            orden[j] = conf if (v["urgencia"].iloc[j] or pd.isna(hc)) else max(conf, float(hc))
        elif not np.isnan(llv):
            etapa[j] = 5; orden[j] = llv; vent[j] = max(vent[j] - (t - llv), 0.05)
    pac = Pacientes(hora_cita=np.where(v["urgencia"].to_numpy(bool), np.nan, v["hora_agendada"].to_numpy(float)),
                    llegada=lleg, curva=curva, urgencia=v["urgencia"].to_numpy(bool),
                    ventanilla=vent, box1=box1, box2=box2, entrada=entrada, etapa=etapa, orden=orden,
                    sin_factor=sin_factor, puesto_ini=puesto)
    rec = simular(pac, servicio.puestos_por_franja(), servicio.ventanillas_por_franja(), fact)
    for c in TIEMPOS:
        k = conocidos[c]
        setattr(rec, c, np.where(np.isnan(k), getattr(rec, c), k))
    for e in (1, 2):
        pk = np.array([llegados.loc[i, f"puesto{e}"] if i in llegados.index else np.nan for i in ids], float)
        setattr(rec, f"puesto{e}", np.where(np.isnan(pk), getattr(rec, f"puesto{e}"), pk))
    return rec


def avanzar(fecha: str, hasta: float) -> None:
    """Corre el reloj: los pacientes virtuales llegan y avanzan con sus tiempos verdaderos."""
    hasta = min(float(hasta), HORIZONTE_MIN)
    t = reloj(fecha)
    if hasta <= t:
        return
    servicio = db.servicio(fecha)
    r = registro(fecha)
    v = _verdad(fecha)
    rec = _simular_desde(t, r, v, servicio)
    previo = r.set_index("id_visita")
    funcs = np.array(servicio.funcionarias, dtype=object)
    filas = []
    for j, x in enumerate(v.itertuples(index=False)):
        if x.llegada > hasta:
            continue
        fila = {"fecha": fecha, "id_visita": int(x.id_visita), "id_agenda": x.id_agenda,
                "hora_agendada": x.hora_agendada, "grupo": x.grupo, "tipo": x.tipo, "programa": x.programa,
                "urgencia": bool(x.urgencia), "llegada": float(x.llegada)}
        for c in TIEMPOS:
            val = getattr(rec, c)[j]
            fila[c] = val if not np.isnan(val) and val <= hasta else np.nan
        if np.isnan(fila["confirmacion"]):
            # todavía no pasa por ventanilla: solo se sabe su número, su llegada y si es urgencia
            fila.update({"id_agenda": np.nan, "hora_agendada": np.nan, "grupo": None, "tipo": None, "programa": None})
        for e in (1, 2):
            p = getattr(rec, f"puesto{e}")[j]
            ok = not np.isnan(fila[f"llamado{e}"]) and not np.isnan(p)
            fila[f"puesto{e}"] = p if ok else np.nan
            fila[f"func{e}"] = funcs[int(p) - 1] if ok and int(p) <= len(funcs) else None
        if x.id_visita in previo.index:
            fila["acompanantes"] = previo.loc[x.id_visita, "acompanantes"]
            fila["fuente"] = previo.loc[x.id_visita, "fuente"]
        else:
            fila["acompanantes"] = float(x.acomp) if x.anota else np.nan
            fila["fuente"] = "virtual"
        filas.append(fila)
    nuevo = pd.DataFrame(filas, columns=COLUMNAS)
    _guardar(fecha, nuevo)
    _toques(fecha, t, hasta, nuevo, v)
    fijar_reloj(fecha, hasta)


def _toques(fecha: str, desde: float, hasta: float, r: pd.DataFrame, v: pd.DataFrame) -> None:
    """El personal virtual toca el estado de la sala cuando la pantalla se lo pide."""
    pendientes = [m for m in TOQUES if desde < m <= hasta]
    if not pendientes or not len(r):
        return
    acomp = r["id_visita"].map(v.set_index("id_visita")["acomp"]).fillna(0).to_numpy(float)
    _, pers = personas_por_minuto(r, acomp)
    rng = np.random.default_rng(int(desde * 7 + hasta))
    niveles = nivel_de(pers[pendientes], Mundo(), rng)
    db.escribir(pd.DataFrame({"fecha": fecha, "minuto": pendientes, "estado": niveles, "fuente": "virtual"}), "marcas")


def personas_verdaderas(fecha: str, r: pd.DataFrame) -> np.ndarray:
    """Solo para la demostración: personas que de verdad hay en la sala (el modelo no lo ve)."""
    v = _verdad(fecha)
    acomp = r["id_visita"].map(v.set_index("id_visita")["acomp"]).fillna(0).to_numpy(float)
    return personas_por_minuto(r, acomp)[1]


# ------------------------------------------------------------------ acciones del personal
def _tomas(rng: np.random.Generator, tipo: str) -> tuple[float, float]:
    m = Mundo()
    b1 = float(lognormal(rng, *m.box[tipo], 1)[0])
    b2 = float(lognormal(rng, *m.box[tipo], 1)[0]) if tipo == "Curva de glucosa" else 0.0
    return b1, b2


def sacar_numero(fecha: str, t: float, urgencia: bool) -> tuple[int | None, str]:
    """El paciente saca su número en el tótem. Solo queda la hora y si es urgencia.

    Demostración: si es con hora, el paciente virtual con la cita más cercana a esta hora es
    el que llega ahora (la demanda del día no cambia). Si es urgencia, llega una más.
    """
    r = registro(fecha)
    v = _verdad(fecha)
    rng = np.random.default_rng(int(t * 1000) + len(v))
    if not urgencia:
        cand = v[v["id_agenda"].notna() & (v["llegada"] > t)]
        if cand.empty:
            return None, "No quedan pacientes con hora por llegar"
        j = (cand["hora_agendada"] - t).abs().idxmin()
        idv = int(v.loc[j, "id_visita"])
        v.loc[j, "llegada"] = t
    else:
        m = Mundo()
        usados = r["id_visita"].dropna().astype(int).tolist() + v["id_visita"].astype(int).tolist()
        idv = max(usados, default=0) + 1
        b1, b2 = _tomas(rng, "Sangre")
        grupo = GRUPOS[rng.choice(3, p=(0.05, 0.5, 0.45))]
        nuevo = {"fecha": fecha, "id_visita": idv, "id_agenda": np.nan, "hora_agendada": np.nan, "grupo": grupo,
                 "tipo": "Sangre", "programa": PROGRAMAS[rng.choice(3, p=m.mezcla_programas_urgencia)],
                 "urgencia": True, "llegada": t, "t_ventanilla": float(lognormal(rng, *m.ventanilla, 1)[0]),
                 "box1": b1, "box2": b2, "acomp": float(rng.poisson(m.acompanantes[(grupo, "Sangre")])),
                 "anota": False}
        v = pd.concat([v, pd.DataFrame([nuevo])], ignore_index=True)
    db.ejecutar("DELETE FROM verdad_pacientes WHERE fecha = ?", (fecha,))
    db.escribir(v, "verdad_pacientes")
    fila_r = {c: np.nan for c in COLUMNAS}
    fila_r.update(fecha=fecha, id_visita=idv, urgencia=bool(urgencia), llegada=t, fuente="manual",
                  grupo=None, tipo=None, programa=None, func1=None, func2=None)
    _guardar(fecha, pd.concat([r[COLUMNAS], pd.DataFrame([fila_r])], ignore_index=True))
    num = int(registro(fecha).set_index("id_visita").loc[idv, "numero"])
    return idv, f"Número {num} ({'urgencia' if urgencia else 'con hora'})"


IMPREVISTOS = {
    "Accidente: 15 urgencias en 30 minutos": (15, 30),
    "Brote: 20 urgencias en las próximas 2 horas": (20, 120),
}


def provocar_imprevisto(fecha: str, t: float, cuantas: int, minutos: float) -> int:
    """Demostración de la prueba de rigor: llegan urgencias que el modelo no esperaba. Se agregan
    al hospital virtual (no al registro): aparecen cuando el reloj avanza. Reiniciar las quita."""
    v = _verdad(fecha)
    r = registro(fecha)
    m = Mundo()
    rng = np.random.default_rng(int(t * 1000) + len(v) + 17)
    idv = max(r["id_visita"].dropna().astype(int).tolist() + v["id_visita"].astype(int).tolist(), default=0) + 1
    nuevos = []
    for j, llegada in enumerate(np.sort(rng.uniform(t + 0.5, t + minutos, cuantas))):
        b1, b2 = _tomas(rng, "Sangre")
        grupo = GRUPOS[rng.choice(3, p=(0.15, 0.6, 0.25))]
        nuevos.append({"fecha": fecha, "id_visita": idv + j, "id_agenda": np.nan, "hora_agendada": np.nan,
                       "grupo": grupo, "tipo": "Sangre",
                       "programa": PROGRAMAS[rng.choice(3, p=m.mezcla_programas_urgencia)],
                       "urgencia": True, "llegada": float(llegada),
                       "t_ventanilla": float(lognormal(rng, *m.ventanilla, 1)[0]), "box1": b1, "box2": b2,
                       "acomp": float(rng.poisson(m.acompanantes[(grupo, "Sangre")])), "anota": False})
    v = pd.concat([v, pd.DataFrame(nuevos)], ignore_index=True)
    db.ejecutar("DELETE FROM verdad_pacientes WHERE fecha = ?", (fecha,))
    db.escribir(v, "verdad_pacientes")
    return len(nuevos)


def orden_del_paciente(fecha: str, id_visita: int) -> dict:
    """Demostración: lo que dice la orden que trae el paciente virtual (para precargar la ventanilla)."""
    v = _verdad(fecha).set_index("id_visita").loc[id_visita]
    return {"urgencia": bool(v["urgencia"]), "id_agenda": None if pd.isna(v["id_agenda"]) else int(v["id_agenda"]),
            "grupo": v["grupo"], "tipo": v["tipo"], "programa": v["programa"]}


def _manual(r: pd.DataFrame, i, cambios: dict) -> None:
    for c, val in cambios.items():
        r.loc[i, c] = val


def ventanillas_abiertas(servicio: Servicio, t: float) -> int:
    return servicio.ventanillas_por_franja()[min(int(t // DURACION_FRANJA), N_FRANJAS - 1)]


def puestos_abiertos(servicio: Servicio, t: float) -> int:
    return servicio.puestos_por_franja()[min(int(t // DURACION_FRANJA), N_FRANJAS - 1)]


# ------------------------------------------------------------------ filas y prioridades
def fila_ventanilla(r: pd.DataFrame, t: float) -> pd.DataFrame:
    """Quienes esperan que los llamen a ventanilla, en el orden en que serán llamados."""
    f = r[(r["llegada"] <= t) & r["llamado_v"].isna()]
    return f.sort_values(["urgencia", "llegada"], ascending=[False, True])


def en_ventanilla(r: pd.DataFrame) -> pd.DataFrame:
    return r[r["llamado_v"].notna() & r["confirmacion"].isna()].sort_values("llamado_v")


def fila_puestos(r: pd.DataFrame, t: float) -> pd.DataFrame:
    """Quienes esperan un puesto, en el orden en que serán llamados. Incluye a la curva de
    glucosa entre las dos tomas (_p = 3 mientras no se cumplen las dos horas)."""
    curva = r["tipo"] == "Curva de glucosa"
    primera = r[r["confirmacion"].notna() & r["llamado1"].isna()].assign(
        _etapa=1, _p=lambda d: np.where(d["urgencia"], 0, 2),
        _o=lambda d: np.where(d["urgencia"] | d["hora_agendada"].isna(), d["confirmacion"],
                              np.fmax(d["confirmacion"], d["hora_agendada"])))
    entre = r[curva & r["fin1"].notna() & r["llamado2"].isna()]
    segunda = entre.assign(_etapa=2, _p=lambda d: np.where(d["fin1"] + ESPERA_CURVA_MIN <= t, 1, 3),
                           _o=lambda d: d["fin1"])
    partes = [x for x in (primera, segunda) if len(x)]
    if not partes:
        return primera
    return pd.concat(partes).sort_values(["_p", "_o"])


def llamar_ventanilla(fecha: str, t: float, servicio: Servicio) -> str:
    r = registro(fecha)
    esperan = fila_ventanilla(r, t)
    if esperan.empty:
        return "No hay nadie esperando la ventanilla"
    if len(en_ventanilla(r)) >= ventanillas_abiertas(servicio, t):
        return "Todas las ventanillas están atendiendo: confirma a alguien primero"
    i = esperan.index[0]
    _manual(r, i, {"llamado_v": t})
    _guardar(fecha, r)
    return f"Número {int(r.loc[i, 'numero'])} a ventanilla"


def confirmar(fecha: str, t: float, id_visita: int, urgencia: bool, id_agenda: int | None, grupo: str | None,
              tipo: str | None, programa: str | None, acompanantes: int | None, agenda: pd.DataFrame,
              hora_cita: float | None = None) -> str:
    """La ventanilla anota a qué viene el paciente y lo deja en la fila de los puestos.

    Con agenda se elige la cita (de ahí salen examen, edad y programa). Sin agenda cargada (uso
    real), se anota la hora de la cita y los datos de la orden. En el uso real no hay pacientes
    virtuales que actualizar.
    """
    r = registro(fecha)
    virtual = not es_real(fecha)
    v = _verdad(fecha) if virtual else None
    sel = r.index[r["id_visita"] == id_visita]
    if not len(sel):
        return "Ese número no está en el registro"
    i = sel[0]
    if pd.isna(r.loc[i, "llamado_v"]) or pd.notna(r.loc[i, "confirmacion"]):
        return f"El número {int(r.loc[i, 'numero'])} no está en ventanilla"
    cita = None
    if not urgencia and id_agenda is None:
        if hora_cita is None:
            return "Falta elegir la cita"
        if not all([grupo, tipo, programa]):
            return "Falta el examen, la edad o el programa"
    elif not urgencia:
        otro_r = r[(r["id_agenda"] == id_agenda) & (r["id_visita"] != id_visita)]
        if len(otro_r):
            return f"Esa cita ya se confirmó con el número {int(otro_r['numero'].iloc[0])}"
        cita = agenda[agenda["id_agenda"] == id_agenda].iloc[0]
        grupo, tipo, programa = cita["grupo"], cita["tipo"], cita["programa"]
    elif not all([grupo, tipo, programa]):
        return "Falta el examen, la edad o el programa"
    if not virtual:
        _manual(r, i, {"confirmacion": t, "urgencia": bool(urgencia),
                       "id_agenda": float(id_agenda) if cita is not None else np.nan,
                       "hora_agendada": (float(cita["hora_agendada"]) if cita is not None else
                                         float(hora_cita) if (hora_cita is not None and not urgencia) else np.nan),
                       "grupo": grupo, "tipo": tipo, "programa": programa,
                       "acompanantes": float(acompanantes) if acompanantes is not None else np.nan})
        _guardar(fecha, r)
        return f"Número {int(r.loc[i, 'numero'])} confirmado: pasa a la fila de los puestos"
    rng = np.random.default_rng(int(t * 1000) + int(id_visita))
    j = v.index[v["id_visita"] == id_visita][0]
    tipo_antes = v.loc[j, "tipo"]
    # Demostración: si la ventanilla anota otra cita, el paciente virtual pasa a ser el de esa cita.
    if cita is not None and v.loc[j, "id_agenda"] != id_agenda:
        otro = v.index[(v["id_agenda"] == id_agenda) & (v["id_visita"] != id_visita)]
        if len(otro):
            k = otro[0]
            if pd.notna(v.loc[j, "id_agenda"]):
                cols = ["id_agenda", "hora_agendada", "grupo", "tipo", "programa"]
                v.loc[[j, k], cols] = v.loc[[k, j], cols].to_numpy()
                if v.loc[k, "tipo"] != v.loc[j, "tipo"]:
                    v.loc[k, ["box1", "box2"]] = _tomas(rng, v.loc[k, "tipo"])
            elif v.loc[k, "llegada"] > t:
                v = v.drop(k)        # esa cita ya no llega por su cuenta: es este paciente
            else:
                return "Esa cita es de otro paciente que ya está en la sala"
    if cita is not None:
        v.loc[j, ["id_agenda", "hora_agendada"]] = [float(id_agenda), float(cita["hora_agendada"])]
    else:
        v.loc[j, ["id_agenda", "hora_agendada"]] = [np.nan, np.nan]
    v.loc[j, ["grupo", "tipo", "programa"]] = [grupo, tipo, programa]
    v.loc[j, "urgencia"] = bool(urgencia)
    if tipo != tipo_antes:
        v.loc[j, ["box1", "box2"]] = _tomas(rng, tipo)
    if acompanantes is not None:
        v.loc[j, ["acomp", "anota"]] = [float(acompanantes), True]
    db.ejecutar("DELETE FROM verdad_pacientes WHERE fecha = ?", (fecha,))
    db.escribir(v, "verdad_pacientes")
    _manual(r, i, {"confirmacion": t, "urgencia": bool(urgencia),
                   "id_agenda": float(id_agenda) if cita is not None else np.nan,
                   "hora_agendada": float(cita["hora_agendada"]) if cita is not None else np.nan,
                   "grupo": grupo, "tipo": tipo, "programa": programa,
                   "acompanantes": float(acompanantes) if acompanantes is not None else np.nan})
    _guardar(fecha, r)
    return f"Número {int(r.loc[i, 'numero'])} confirmado: pasa a la fila de los puestos"


def puestos_ocupados(r: pd.DataFrame) -> dict:
    ocup = {}
    for i, v in r.iterrows():
        for etapa in (1, 2):
            if pd.notna(v[f"llamado{etapa}"]) and pd.isna(v[f"fin{etapa}"]) and pd.notna(v[f"puesto{etapa}"]):
                ocup[int(v[f"puesto{etapa}"])] = (i, etapa)
    return ocup


def llamar_puesto(fecha: str, t: float, servicio: Servicio, puesto: int) -> str:
    r = registro(fecha)
    cola = fila_puestos(r, t)
    cola = cola[cola["_p"] < 3]          # la curva que aún no cumple las dos horas no se llama
    if cola.empty:
        return "No hay nadie esperando el puesto"
    if puesto in puestos_ocupados(r):
        return f"El puesto {puesto} está atendiendo"
    i, etapa = cola.index[0], int(cola.iloc[0]["_etapa"])
    _manual(r, i, {f"llamado{etapa}": t, f"puesto{etapa}": puesto, f"func{etapa}": servicio.funcionarias[puesto - 1]})
    _guardar(fecha, r)
    return f"Número {int(r.loc[i, 'numero'])} al puesto {puesto}"


def terminar(fecha: str, t: float, puesto: int) -> str:
    r = registro(fecha)
    ocup = puestos_ocupados(r)
    if puesto not in ocup:
        return f"El puesto {puesto} no está atendiendo"
    i, etapa = ocup[puesto]
    _manual(r, i, {f"fin{etapa}": t})
    _guardar(fecha, r)
    return f"Puesto {puesto} libre"


def marcar_estado(fecha: str, t: float, estado: str) -> None:
    db.escribir(pd.DataFrame([{"fecha": fecha, "minuto": t, "estado": estado, "fuente": "manual"}]), "marcas")


def registrar_conteo(fecha: str, t: float, personas: int) -> None:
    db.escribir(pd.DataFrame([{"fecha": fecha, "minuto": t, "personas": personas, "fuente": "manual"}]), "conteos")


def aplicar_plan(fecha: str, t: float, puestos: list[int], ventanillas: list[int]) -> None:
    """La jefatura sigue la recomendación desde ahora: lo ya pasado no cambia."""
    actual = db.servicio(fecha)
    k = min(int(t // DURACION_FRANJA), N_FRANJAS - 1)
    pp = actual.puestos_por_franja()[:k] + list(puestos)[k:]
    vv = actual.ventanillas_por_franja()[:k] + list(ventanillas)[k:]
    db.guardar_plan(fecha, pp, vv)


def cerrar_dia(fecha: str) -> None:
    """Termina el día y lo deja disponible para calibrar."""
    avanzar(fecha, HORIZONTE_MIN)
    r = registro(fecha)
    curva = r["tipo"] == "Curva de glucosa"
    abiertas = np.where(curva, r["fin2"].isna(), r["fin1"].isna())
    if abiertas.any():
        _guardar(fecha, r[~abiertas])
    db.ejecutar("UPDATE dias SET cerrado = 1 WHERE fecha = ?", (fecha,))


def reiniciar_dia(fecha: str) -> None:
    db.borrar_dia_vivo(fecha)
    db.ejecutar("DELETE FROM verdad_pacientes WHERE fecha = ?", (fecha,))
    orig = db.leer("verdad_original", fecha)
    if len(orig):
        db.escribir(orig, "verdad_pacientes")
    fijar_reloj(fecha, 0.0)


def resumen_ahora(r: pd.DataFrame) -> dict:
    if not len(r):
        return {"por_ventanilla": 0, "en_ventanilla": 0, "esperando_puesto": 0, "en_puesto": 0, "atendidos": 0}
    curva = r["tipo"] == "Curva de glucosa"
    return {"por_ventanilla": int(r["llamado_v"].isna().sum()),
            "en_ventanilla": int((r["llamado_v"].notna() & r["confirmacion"].isna()).sum()),
            "esperando_puesto": int((r["confirmacion"].notna() & r["llamado1"].isna()).sum()
                                    + (curva & r["fin1"].notna() & r["llamado2"].isna()).sum()),
            "en_puesto": len(puestos_ocupados(r)),
            "atendidos": int(np.where(curva, r["fin2"].notna(), r["fin1"].notna()).sum())}


# ------------------------------------------------------------------ avance automático de la simulación
def avance_automatico(fecha: str, paso_min: float, cada_s: float) -> bool:
    """Avanza el reloj de la simulación si pasaron 'cada_s' segundos reales desde el último paso.

    El control queda en la base, así que con varias pestañas abiertas el día no avanza al doble.
    Al terminar la jornada, el día vuelve a empezar: la simulación queda corriendo siempre.
    """
    ahora = time.time()
    with db.closing(db.conectar()) as con:
        con.execute("CREATE TABLE IF NOT EXISTS auto_reloj (fecha TEXT PRIMARY KEY, ultimo REAL)")
        con.execute("INSERT OR IGNORE INTO auto_reloj VALUES (?, ?)", (fecha, ahora))
        cur = con.execute("UPDATE auto_reloj SET ultimo = ? WHERE fecha = ? AND ultimo <= ?",
                          (ahora, fecha, ahora - cada_s))
        con.commit()
        if cur.rowcount == 0:
            return False
    if bool(db.leer("dias", fecha)["cerrado"].iloc[0]):
        return False
    t = reloj(fecha)
    if t >= JORNADA_MIN:
        reiniciar_dia(fecha)
    else:
        avanzar(fecha, min(t + paso_min, JORNADA_MIN))
    return True


# ------------------------------------------------------------------ uso real (sin pacientes virtuales)
PREFIJO_REAL = "real-"


def clave_real(dia: date) -> str:
    """El registro real se guarda aparte de los días de la simulación (pueden ser la misma fecha)."""
    return f"{PREFIJO_REAL}{dia.isoformat()}"


def es_real(fecha: str) -> bool:
    return str(fecha).startswith(PREFIJO_REAL)


def asegurar_dia_real(fecha: str) -> None:
    """Crea el día real con el turno típico si todavía no existe."""
    if len(db.leer("dias", fecha)):
        return
    s = Servicio()
    db.escribir(pd.DataFrame([{"fecha": fecha, "conjunto": "real", "cerrado": 0}]), "dias")
    db.escribir(pd.DataFrame([{"fecha": fecha, "puestos_manana": s.puestos_manana, "puestos_tarde": s.puestos_tarde,
                               "n_ventanillas": s.n_ventanillas, "funcionarias": ",".join(s.funcionarias)}]), "servicio")


def guardar_turno(fecha: str, puestos_manana: int, puestos_tarde: int, ventanillas: int,
                  funcionarias: list[str]) -> None:
    """La jefatura fija el turno del día: puestos, ventanillas y quién está en cada puesto."""
    db.ejecutar("DELETE FROM servicio WHERE fecha = ?", (fecha,))
    db.ejecutar("DELETE FROM plan_dia WHERE fecha = ?", (fecha,))
    db.escribir(pd.DataFrame([{"fecha": fecha, "puestos_manana": int(puestos_manana),
                               "puestos_tarde": int(puestos_tarde), "n_ventanillas": int(ventanillas),
                               "funcionarias": ",".join(f.strip().replace(",", " ") or f"Puesto {k + 1}"
                                                        for k, f in enumerate(funcionarias))}]), "servicio")


def _buscar(valor: str, opciones: list[str]) -> str | None:
    v = str(valor).strip().lower()
    for o in opciones:
        if o.lower() == v or o.lower().startswith(v) or o.split(" (")[0].lower() == v:
            return o
    return None


def cargar_agenda(fecha: str, tabla: pd.DataFrame) -> tuple[int, list[str]]:
    """Carga la agenda del día desde una planilla con columnas hora, examen, edad y programa."""
    tabla = tabla.rename(columns=lambda c: str(c).strip().lower())
    falta = [c for c in ["hora", "examen", "edad", "programa"] if c not in tabla]
    if falta:
        return 0, [f"Falta la columna: {', '.join(falta)}"]
    filas, problemas = [], []
    for n, x in enumerate(tabla.itertuples(index=False), start=2):
        try:
            hh, mm = str(x.hora).strip()[:5].split(":")
            hora = int(hh) * 60 + int(mm) - 8 * 60
        except ValueError:
            problemas.append(f"Fila {n}: la hora debe ir como 08:30")
            continue
        tipo, grupo, prog = _buscar(x.examen, TIPOS), _buscar(x.edad, GRUPOS), _buscar(x.programa, PROGRAMAS)
        if None in (tipo, grupo, prog) or not 0 <= hora <= JORNADA_MIN:
            problemas.append(f"Fila {n}: revisar examen, edad, programa u hora")
            continue
        filas.append({"fecha": fecha, "hora_agendada": float(hora), "grupo": grupo, "tipo": tipo, "programa": prog})
    if filas:
        ag = pd.DataFrame(filas).sort_values("hora_agendada").reset_index(drop=True)
        ag.insert(1, "id_agenda", np.arange(1, len(ag) + 1))
        db.ejecutar("DELETE FROM agenda WHERE fecha = ?", (fecha,))
        db.escribir(ag[db.leer("agenda").columns.tolist()] if len(db.leer("agenda")) else ag, "agenda")
    return len(filas), problemas


def sacar_numero_real(fecha: str, t: float, urgencia: bool) -> tuple[int, str]:
    """Tótem en uso real: solo queda la hora y si es urgencia."""
    r = registro(fecha)
    idv = int(r["id_visita"].max()) + 1 if len(r) else 1
    fila_r = {c: np.nan for c in COLUMNAS}
    fila_r.update(fecha=fecha, id_visita=idv, urgencia=bool(urgencia), llegada=t, fuente="real",
                  grupo=None, tipo=None, programa=None, func1=None, func2=None)
    _guardar(fecha, pd.concat([r[COLUMNAS], pd.DataFrame([fila_r])], ignore_index=True))
    num = int(registro(fecha).set_index("id_visita").loc[idv, "numero"])
    return idv, f"Número {num} ({'urgencia' if urgencia else 'con hora'})"


def cerrar_dia_real(fecha: str) -> bool:
    """Termina el día real y lo deja para que el modelo aprenda de él. Las visitas sin terminar
    no se usan: un registro a medias haría creer que la toma fue más corta. Un día sin ninguna
    atención terminada no se cierra: el modelo creería que no vino ninguno de los citados."""
    r = registro(fecha)
    curva = r["tipo"] == "Curva de glucosa"
    abiertas = np.where(curva, r["fin2"].isna(), r["fin1"].isna())
    if not (~abiertas).any():
        return False
    if abiertas.any():
        _guardar(fecha, r[~abiertas])
    db.ejecutar("UPDATE dias SET cerrado = 1 WHERE fecha = ?", (fecha,))
    return True


def borrar_dia_real(fecha: str) -> None:
    """Borra todo lo registrado hoy (para practicar antes de usarlo de verdad)."""
    db.borrar_dia_vivo(fecha)
