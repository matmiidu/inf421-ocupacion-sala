"""Pruebas de rigor: lo que pidió el profesor en la revisión del 25-11.

"Tratar al modelo lo más mal posible, forzarlo a fallar y ver cómo falla" y "comparar el
rendimiento del hospital en un día normal sin esto y al hospital con esto". Por eso, cada día
de prueba se vive dos veces en el hospital virtual, con los mismos pacientes:

- SIN la herramienta: el turno planificado de siempre (7 puestos hasta las 10:00, 5 después y
  2 ventanillas) y al paciente solo se le sabe decir la hora de su cita.
- CON la herramienta, tal como funciona el panel:
  1. antes del día, la dotación recomendada para cada franja;
  2. durante el día, cada hora se recalcula la dotación de las dos horas siguientes;
  3. al confirmar en ventanilla, a cada paciente se le dice a qué hora lo van a llamar
     (el pronóstico se recalcula cada 15 minutos con lo registrado);
  4. si la espera que se le anuncia es larga, puede salir de la sala y volver un poco antes
     de la hora más temprana probable (así no ocupa una silla, como propuso el estudiante);
  5. un detector compara lo que va pasando con lo que el modelo aprendió. Si el día se sale
     de lo aprendido por sobrecarga, la herramienta lo dice y pasa a un modo por defecto:
     abre todos los puestos y ventanillas disponibles, deja de recomendar salir de la sala
     y anuncia horas con margen amplio ("prepárense para lo peor").

Además se corre una tercera vez CON la herramienta pero sin el modo por defecto, para ver qué
aporta el detector.

Los días de prueba no se usaron para entrenar el modelo. Los tipos de día van desde uno común
hasta extremos impensables (brote, accidente, ventanilla caída, lluvia, demanda doble), y la
prueba de estrés sube la demanda hasta encontrar dónde se quiebra el modelo.

Todo es sintético: los valores del hospital virtual son inventados. La prueba muestra cómo se
comporta la herramienta frente a situaciones distintas, no cuánto mejoraría la sala real.
"""
from __future__ import annotations

import copy
import dataclasses
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import (DURACION_FRANJA, HORIZONTE_MIN, JORNADA_MIN, N_FRANJAS, PUESTOS_MAX, SILLAS, Mundo,
                     INMUNODEPRIMIDOS, Servicio)
from .des import _presentes
AYUNO = ("Sangre en ayuno", "Curva de glucosa")
from .dotacion import VENTANILLAS_MAX, dotacion_necesaria
from .mundo import DiaVirtual, generar_agenda, generar_mundo, realizar_dia, servicio_del_dia
from .pronostico import Estado, muestrear_dia, pronosticar, suponer_sin_confirmar
from .submodelos import Modelo
from .validacion import entrenar, estado_hasta

PASO = 15            # cada cuántos minutos se recalcula el pronóstico de los pacientes
CADA_PLAN = 60       # cada cuántos minutos se recalcula la dotación de las dos horas siguientes
CADA_DETECTOR = 30   # cada cuántos minutos revisa el detector
REPLICAS = 20        # réplicas del pronóstico durante el día
SALE_SI_FALTAN = 25  # minutos de espera anunciada desde los que se le ofrece salir y volver
VUELVE_ANTES = 5     # vuelve 5 min antes de la hora más temprana probable
LARGA = 30           # espera en la sala que el profesor considera excesiva ("esa media hora")
DIAS_POR_TIPO = 6
DIAS_ESTRES = 3
INICIO_PRUEBA = "2026-12-07"

BRAZOS = ["Sin la herramienta", "Con la herramienta", "Con la herramienta, sin modo por defecto"]


# ------------------------------------------------------------------ catálogo de días
@dataclass(frozen=True)
class TipoDia:
    clave: str
    nombre: str
    descripcion: str
    entrenamiento: str              # "Dentro" o "Fuera" de lo que el modelo vio
    mundo: dict = field(default_factory=dict)       # cambios al hospital virtual
    escala_agenda: float = 1.0
    puestos_turno: tuple | None = None              # (mañana, tarde) si el turno cambia
    reemplazos: tuple = ()                          # (velocidad, ...) funcionarias que el modelo no conoce

    def hacer_mundo(self) -> Mundo:
        m = Mundo()
        cambios = dict(self.mundo)
        if self.escala_agenda != 1.0:
            cambios["agenda_por_hora"] = tuple(int(round(a * self.escala_agenda)) for a in m.agenda_por_hora)
        if self.reemplazos:
            vel = dict(m.velocidad_func)
            vel.update({f"TENS-R{i + 1}": v for i, v in enumerate(self.reemplazos)})
            cambios["velocidad_func"] = vel
        return dataclasses.replace(m, **cambios)


TIPOS_DIA = [
    TipoDia("normal", "Día común", "Un día como los que el modelo vio: la agenda y las urgencias de siempre.", "Dentro"),
    TipoDia("agenda", "Agenda recargada", "20 % más citas en todas las horas. La agenda la conoce el modelo.",
            "Dentro", escala_agenda=1.2),
    TipoDia("faltan", "Faltan dos funcionarias", "Solo 5 puestos en la mañana y 4 en la tarde. El turno lo conoce el modelo.",
            "Dentro", puestos_turno=(5, 4)),
    TipoDia("brote", "Brote (rotavirus)", "Entre las 9:00 y las 12:00 llegan 10 urgencias más por hora.",
            "Fuera", mundo={"urgencias_extra": ((60, 240, 10.0),)}),
    TipoDia("accidente", "Accidente", "Entre las 10:00 y las 10:30 llegan unas 18 urgencias de golpe.",
            "Fuera", mundo={"urgencias_extra": ((120, 150, 36.0),)}),
    TipoDia("ventanilla", "Ventanilla caída", "De 8:00 a 10:30 el sistema de la ventanilla anda lento: cada atención "
            "dura más del doble.", "Fuera", mundo={"ventanilla_lenta": (0, 150, 2.2)}),
    TipoDia("reemplazos", "Reemplazos sin experiencia", "Dos funcionarias nuevas que el modelo nunca vio, un 50 % más "
            "lentas.", "Fuera", reemplazos=(1.6, 1.5)),
    TipoDia("lluvia", "Temporal de lluvia", "Falta uno de cada cuatro pacientes y los que vienen llegan 12 min más tarde.",
            "Fuera", mundo={"asistencia_delta": -0.25, "adelanto_delta": 12.0}),
    TipoDia("temprano", "Todos llegan muy temprano", "Los pacientes llegan 25 min antes de lo habitual.",
            "Fuera", mundo={"adelanto_delta": -25.0}),
    TipoDia("extremo", "Extremo impensable", "50 % más citas, un brote de 12 urgencias por hora de 9:00 a 13:00, la "
            "ventanilla lenta toda la mañana y falta una funcionaria.", "Fuera", escala_agenda=1.5,
            mundo={"urgencias_extra": ((60, 300, 12.0),), "ventanilla_lenta": (0, 240, 1.8)}, puestos_turno=(6, 5)),
]
TIPO = {t.clave: t for t in TIPOS_DIA}

NIVELES_ESTRES = (1.0, 1.25, 1.5, 1.75, 2.0, 2.5)


def tipo_estres(f: float) -> TipoDia:
    """Demanda multiplicada por f: citas y urgencias."""
    return TipoDia(f"estres_{f:g}", f"Demanda x{f:g}".replace(".", ","), f"Citas y urgencias multiplicadas por {f:g}.",
                   "Dentro" if f == 1.0 else "Fuera", escala_agenda=f,
                   mundo={"urgencias_por_hora": Mundo().urgencias_por_hora * f})


# ------------------------------------------------------------------ armar el día
def armar_dia(tipo: TipoDia, j: int) -> tuple[pd.DataFrame, Servicio, Mundo, int, int]:
    """Agenda, turno, hospital virtual y semilla del día j de un tipo. El día j de cada tipo parte de
    la misma semilla: los tipos que no cambian la agenda comparten la agenda."""
    m = tipo.hacer_mundo()
    fecha = pd.bdate_range(start=INICIO_PRUEBA, periods=DIAS_POR_TIPO)[j % DIAS_POR_TIPO]
    rng = np.random.default_rng(5000 + j)
    agenda = generar_agenda(fecha, m, rng)
    turno = servicio_del_dia(rng, Mundo())
    tope = PUESTOS_MAX
    if tipo.puestos_turno:
        turno = dataclasses.replace(turno, puestos_manana=tipo.puestos_turno[0], puestos_tarde=tipo.puestos_turno[1])
        tope = max(tipo.puestos_turno)
    if tipo.reemplazos:
        f = list(turno.funcionarias)
        for i in range(len(tipo.reemplazos)):
            f[i] = f"TENS-R{i + 1}"
        turno = dataclasses.replace(turno, funcionarias=tuple(f))
    return agenda, turno, m, 7000 + j, tope


def vivir(agenda: pd.DataFrame, servicio: Servicio, m: Mundo, semilla: int) -> DiaVirtual:
    """El día en el hospital virtual. Con la misma semilla llegan los mismos pacientes con los mismos
    tiempos; solo cambia lo que hace el personal. Lo ocurrido antes de un cambio de dotación no cambia."""
    return realizar_dia(agenda, servicio, m, np.random.default_rng(semilla))


def con_plan(servicio: Servicio, puestos: list[int], ventanillas: list[int]) -> Servicio:
    return dataclasses.replace(servicio, plan_puestos=tuple(int(x) for x in puestos),
                               plan_ventanillas=tuple(int(x) for x in ventanillas))


def estado_visible(registro: pd.DataFrame, t: float, agenda: pd.DataFrame, modelo: Modelo) -> Estado:
    """Lo que la herramienta ve a las t: quien no ha pasado por ventanilla solo tiene su número, su
    llegada y si es urgencia; el modelo supone lo más probable (como en el panel)."""
    r = estado_hasta(registro, t).registro.copy()
    sin = r["confirmacion"].isna()
    r.loc[sin, ["id_agenda", "hora_agendada"]] = np.nan
    for c in ["grupo", "tipo", "programa"]:
        r[c] = r[c].astype(object)
        r.loc[sin, c] = None
    return Estado(t0=float(t), registro=suponer_sin_confirmar(r, agenda, modelo, t))


# ------------------------------------------------------------------ detector
@dataclass
class Referencia:
    """Cuántos agendados y urgencias espera el modelo haber visto a cada hora (antes del día)."""
    agendados: list
    urgencias: list

    def rango(self, cual: str, t: float, ventana: float = 60, bajo: float = 0.5,
              alto: float = 99.5) -> tuple[float, float]:
        """Rango de llegadas en la última hora que el modelo considera posible (99 de cada 100 días)."""
        n = [np.searchsorted(x, t, side="right") - np.searchsorted(x, t - ventana, side="right")
             for x in getattr(self, cual)]
        return tuple(np.percentile(n, [bajo, alto]))


def referencia(modelo: Modelo, agenda: pd.DataFrame, servicio: Servicio, replicas: int = 300,
               semilla: int = 11) -> Referencia:
    rng = np.random.default_rng(semilla)
    ag, ur = [], []
    for _ in range(replicas):
        pac, _, _, _ = muestrear_dia(modelo, agenda, servicio, rng)
        ag.append(np.sort(pac.llegada[~pac.urgencia]))
        ur.append(np.sort(pac.llegada[pac.urgencia]))
    return Referencia(ag, ur)


def razon_por_funcionaria(registro: pd.DataFrame, t: float, modelo: Modelo, minimo: int = 5) -> dict:
    """Cuánto más se demora cada funcionaria de lo que el modelo aprendió, con sus tomas del día hasta t
    (media geométrica de duración real / esperada). Solo funcionarias con al menos `minimo` tomas."""
    md = modelo.despacho
    r = registro[registro["fin1"] <= t]
    out = {}
    for f_, g in r.groupby("func1"):
        if len(g) >= minimo:
            esperado = np.array([md.box[x][0] * md.velocidad.get(f_, 1.0) for x in g["tipo"]])
            out[f_] = float(np.exp(np.mean(np.log((g["fin1"] - g["llamado1"]).to_numpy(float) / esperado))))
    return out


def modelo_del_dia(modelo: Modelo, registro: pd.DataFrame, t: float, correcciones: frozenset) -> Modelo:
    """Correcciones de la Tabla de límites del informe, aplicadas cuando el detector ya avisó:
    - "funcionaria": la funcionaria que se demora 30 % más de lo aprendido pasa a su velocidad de hoy;
    - "anticipacion": la anticipación de los agendados se corre en lo que hoy llegan antes o después
      de lo aprendido (con los que ya confirmaron en ventanilla, al menos 10, si el corrimiento supera 5 min);
    - "anticipacion_antes": lo mismo, pero solo cuando hoy llegan antes de lo aprendido."""
    if not correcciones:
        return modelo
    m = copy.deepcopy(modelo)
    if "funcionaria" in correcciones:
        for f_, razon in razon_por_funcionaria(registro, t, modelo).items():
            if razon > 1.3:
                m.despacho.velocidad[f_] = modelo.despacho.velocidad.get(f_, 1.0) * razon
    if "anticipacion" in correcciones or "anticipacion_antes" in correcciones:
        r = registro[(registro["confirmacion"] <= t) & ~registro["urgencia"].astype(bool)]
        if len(r) >= 10:
            ml = modelo.llegadas
            aprendido = np.array([ml.adelanto_media[(g, x)] for g, x in zip(r["grupo"], r["tipo"])], float)
            corrimiento = float(np.mean(r["llegada"].to_numpy(float) - r["hora_agendada"].to_numpy(float) - aprendido))
            # "anticipacion_antes": solo cuando hoy llegan antes de lo aprendido (la llegada masiva anticipada)
            if abs(corrimiento) > 5 and ("anticipacion" in correcciones or corrimiento < 0):
                m.llegadas.adelanto_media = {k: v + corrimiento for k, v in ml.adelanto_media.items()}
    return m


def detectar(registro: pd.DataFrame, t: float, ref: Referencia, modelo: Modelo,
             anunciado: pd.DataFrame | None = None, por_funcionaria: bool = False) -> list[tuple[str, str]]:
    """Señales de que el día se sale de lo aprendido. Devuelve (sentido, motivo); sentido es
    'sobrecarga' (habrá más trabajo del que se planificó) o 'holgura' (habrá menos)."""
    md = modelo.despacho
    r = registro[registro["llegada"] <= t]
    out = []
    hora = r[r["llegada"] > t - 60]
    n_ag = int((~hora["urgencia"].astype(bool)).sum())
    lo, hi = ref.rango("agendados", t)
    if n_ag > hi + 3:
        out.append(("sobrecarga", f"En la última hora llegaron {n_ag} pacientes con hora y el modelo esperaba a lo más {hi:.0f}"))
    elif n_ag < lo - 3:
        out.append(("holgura", f"En la última hora llegaron {n_ag} pacientes con hora y el modelo esperaba al menos {lo:.0f}"))
    n_ur = int(hora["urgencia"].astype(bool).sum())
    _, hi_u = ref.rango("urgencias", t)
    if n_ur > hi_u + 2:
        out.append(("sobrecarga", f"En la última hora llegaron {n_ur} urgencias y el modelo esperaba a lo más {hi_u:.0f}"))
    # duraciones de la última hora frente a lo aprendido
    hecho = r[(r["fin1"] <= t) & (r["fin1"] > t - 60)]
    if len(hecho) >= 6:
        esperado = np.array([md.box[x][0] * md.velocidad.get(f, 1.0) for x, f in zip(hecho["tipo"], hecho["func1"])])
        razon = float(np.median((hecho["fin1"] - hecho["llamado1"]).to_numpy(float) / esperado))
        if razon > 1.3:
            out.append(("sobrecarga", f"Las tomas de la última hora duran {100 * (razon - 1):.0f} % más de lo aprendido"))
    if por_funcionaria:
        for f_, razon in razon_por_funcionaria(r, t, modelo).items():
            if razon > 1.3:
                out.append(("sobrecarga", f"{f_} se demora {100 * (razon - 1):.0f} % más de lo aprendido"))
    vent = r[(r["confirmacion"] <= t) & (r["confirmacion"] > t - 60)]
    if len(vent) >= 6:
        razon = float(np.median((vent["confirmacion"] - vent["llamado_v"]).to_numpy(float)) / md.ventanilla[0])
        if razon > 1.5:
            out.append(("sobrecarga", f"La ventanilla de la última hora se demora {100 * (razon - 1):.0f} % más de lo aprendido"))
    # ¿se está cumpliendo la hora que se les dijo?
    if anunciado is not None and len(anunciado):
        a = anunciado.merge(r[["id_visita", "llamado1"]], on="id_visita")
        a = a[(a["llamado1"] <= t) & (a["llamado1"] > t - CADA_DETECTOR)]
        if len(a) >= 4:
            atraso = float(np.median(a["llamado1"] - a["mediana"]))
            if atraso > 15:
                out.append(("sobrecarga", f"A los últimos pacientes los llamaron {atraso:.0f} min más tarde de lo anunciado"))
            elif atraso < -15:
                out.append(("holgura", f"A los últimos pacientes los llamaron {-atraso:.0f} min antes de lo anunciado"))
    return out


# ------------------------------------------------------------------ un día con la herramienta
def con_herramienta(modelo: Modelo, agenda: pd.DataFrame, turno: Servicio, m: Mundo, semilla: int,
                    tope: int, modo_defecto: bool = True, correcciones: frozenset = frozenset()):
    if "prioridad" in correcciones:
        turno = dataclasses.replace(turno, prioriza_avisos=True)
    if "ayuno" in correcciones:
        turno = dataclasses.replace(turno, prioriza_avisos=True, solo_ayuno=True)
    base = modelo
    sala = modelo.ocupacion.umbral
    pre = dotacion_necesaria(modelo, agenda, turno, replicas=8, semilla=1, tope_puestos=tope, sala_max=sala)
    serv = con_plan(turno, pre.puestos, pre.ventanillas)
    dia = vivir(agenda, serv, m, semilla)
    ref = referencia(modelo, agenda, serv)
    anunciado: list[dict] = []
    primera, motivos, holgura_desde = None, [], None
    en_defecto, tranquilos, minutos_defecto = False, 0, 0
    dudoso = False      # el detector ya vio algo raro hoy: no se ofrece salir de la sala
    cambios = 0

    def replanificar(t, est):
        nonlocal serv, dia, cambios
        dot = dotacion_necesaria(modelo, agenda, serv, est, replicas=6, semilla=t, horizonte=4,
                                 tope_puestos=tope, sala_max=sala)
        if dot.puestos != serv.puestos_por_franja() or dot.ventanillas != serv.ventanillas_por_franja():
            serv = con_plan(serv, dot.puestos, dot.ventanillas)
            dia = vivir(agenda, serv, m, semilla)
            cambios += 1

    for t in range(0, JORNADA_MIN, PASO):
        if dudoso and t > 0:
            modelo = modelo_del_dia(base, estado_hasta(dia.registro, t).registro, t, correcciones - {"prioridad", "ayuno"})
        est = estado_visible(dia.registro, t, agenda, modelo) if t > 0 else None
        if t > 0 and t % CADA_DETECTOR == 0:
            senales = detectar(dia.registro, t, ref, modelo, pd.DataFrame(anunciado) if anunciado else None,
                               por_funcionaria="funcionaria" in correcciones)
            sobre = [x for s_, x in senales if s_ == "sobrecarga"]
            if senales and (modo_defecto or correcciones):
                dudoso = True
            if sobre and primera is None:
                primera, motivos = t, sobre
            if holgura_desde is None and any(s_ == "holgura" for s_, _ in senales):
                holgura_desde = t
                if primera is None:
                    motivos = [x for s_, x in senales if s_ == "holgura"]
            if modo_defecto and sobre and not en_defecto:
                # "prepárense para lo peor": todo el personal disponible desde ahora
                en_defecto, tranquilos = True, 0
                k0 = t // DURACION_FRANJA
                pp = list(serv.puestos_por_franja()); vv = list(serv.ventanillas_por_franja())
                pp[k0:] = [tope] * (N_FRANJAS - k0); vv[k0:] = [VENTANILLAS_MAX] * (N_FRANJAS - k0)
                serv = con_plan(serv, pp, vv)
                dia = vivir(agenda, serv, m, semilla)
                est = estado_visible(dia.registro, t, agenda, modelo)
            elif en_defecto:
                tranquilos = 0 if sobre else tranquilos + 1
                if tranquilos >= 2:          # una hora sin señales: vuelve a planificar con el modelo
                    en_defecto = False
                    replanificar(t, est)
                    est = estado_visible(dia.registro, t, agenda, modelo)
        if t > 0 and t % CADA_PLAN == 0 and not en_defecto:
            replanificar(t, est)
            est = estado_visible(dia.registro, t, agenda, modelo)
        minutos_defecto += PASO if en_defecto else 0
        pr = pronosticar(modelo, agenda, serv, REPLICAS, semilla=t, estado=est)
        pp = pr.por_paciente.set_index("id")
        espera_urg = float(np.nanmedian(pr.sondas["urgencia"])) if len(pr.sondas.get("urgencia", [])) else 10.0
        r = dia.registro
        conf = r["confirmacion"].to_numpy(float)
        ahora = (conf > t) & (conf <= t + PASO) if t > 0 else (conf <= PASO)
        for x in r[ahora].itertuples(index=False):
            if x.llegada <= t and t > 0:
                clave = f"v{int(x.id_visita)}"
            elif not x.urgencia:
                clave = f"a{int(x.id_agenda)}"
            else:
                clave = None
            if clave is not None and clave in pp.index and not np.isnan(pp.at[clave, "llamado"]):
                med, p10, p90 = (float(pp.at[clave, c]) for c in ("llamado", "llamado_p10", "llamado_p90"))
            else:
                med = x.llegada + espera_urg
                p10, p90 = med - 5, med + 15
            med, p10, p90 = max(med, x.confirmacion), max(p10, x.confirmacion), max(p90, x.confirmacion)
            dice = p90 if en_defecto else med
            sale = vuelve = np.nan
            if not en_defecto and not dudoso and p10 - VUELVE_ANTES - x.confirmacion >= SALE_SI_FALTAN:
                sale, vuelve = x.confirmacion + 1, p10 - VUELVE_ANTES
            anunciado.append({"id_visita": int(x.id_visita), "mediana": med, "p10": p10, "p90": p90,
                              "anunciado": dice, "sale": sale, "vuelve": vuelve})
    extra = {"detecto": primera is not None, "hora_deteccion": primera, "holgura": holgura_desde,
             "motivos": " | ".join(motivos), "cambios_plan": cambios, "minutos_modo_defecto": minutos_defecto,
             "plan_previo_puestos": list(pre.puestos), "plan_previo_ventanillas": list(pre.ventanillas)}
    return dia, serv, pd.DataFrame(anunciado), extra


# ------------------------------------------------------------------ medir
def _p90(x) -> float:
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    return float(np.percentile(x, 90)) if len(x) else np.nan


def personas(dia: DiaVirtual, anunciado: pd.DataFrame | None) -> tuple[np.ndarray, pd.DataFrame]:
    """Personas de verdad en la sala, minuto a minuto, descontando a quien salió y aún no vuelve."""
    r = dia.registro.copy()
    r["acomp"] = dia.acompanantes
    if anunciado is not None and len(anunciado):
        r = r.merge(anunciado[["id_visita", "sale", "vuelve", "anunciado", "mediana"]], on="id_visita", how="left")
    else:
        r["sale"] = r["vuelve"] = r["anunciado"] = r["mediana"] = np.nan
    lleg, ll1, f1, ll2 = (r[c].to_numpy(float) for c in ("llegada", "llamado1", "fin1", "llamado2"))
    salida = np.where(np.isnan(r["fin2"].to_numpy(float)), f1, r["fin2"].to_numpy(float))
    sale = r["sale"].to_numpy(float)
    fin_aus = np.fmin(r["vuelve"].to_numpy(float), ll1)
    fin_aus = np.where(np.isnan(sale), np.nan, np.fmax(fin_aus, sale))
    ac = r["acomp"].to_numpy(float)
    esperan = _presentes(lleg, ll1) + _presentes(f1, ll2) - _presentes(sale, fin_aus)
    acomp = _presentes(lleg, salida, ac) - _presentes(sale, fin_aus, ac)
    r["fin_aus"] = fin_aus
    return esperan + acomp, r


def medir(dia: DiaVirtual, servicio: Servicio, anunciado: pd.DataFrame | None, umbral: float) -> tuple[dict, pd.DataFrame, np.ndarray]:
    pers, r = personas(dia, anunciado)
    urg = r["urgencia"].astype(bool).to_numpy()
    cita = r["hora_agendada"].to_numpy(float)
    lleg, llv, conf, ll1 = (r[c].to_numpy(float) for c in ("llegada", "llamado_v", "confirmacion", "llamado1"))
    if anunciado is None or not len(anunciado):
        r["anunciado"] = np.where(urg, np.nan, cita)     # sin la herramienta solo se sabe la hora de la cita
        r["mediana"] = r["anunciado"]
    dice = r["anunciado"].to_numpy(float)
    desde = np.where(urg | np.isnan(cita), conf, np.fmax(conf, cita))
    ausente = np.nan_to_num(r["fin_aus"].to_numpy(float) - r["sale"].to_numpy(float))
    en_sala = (ll1 - lleg) - ausente
    ag = ~urg
    err = np.abs(ll1 - dice)[ag]
    jornada = pers[:JORNADA_MIN]
    pp, vv = servicio.puestos_por_franja(), servicio.ventanillas_por_franja()
    perdidos = (r["vuelve"].to_numpy(float) > ll1) & ~np.isnan(r["sale"].to_numpy(float))
    fila = {
        "Pacientes": len(r), "Urgencias": int(urg.sum()),
        "Espera hasta la ventanilla P90 (min)": _p90(llv - lleg),
        "Espera por el puesto P90 (min)": _p90(ll1 - desde),
        "Minutos esperando en la sala (prom.)": float(np.nanmean(en_sala)),
        "Minutos esperando en la sala P90": _p90(en_sala),
        "Esperan más de 30 min en la sala (%)": 100 * float(np.nanmean(en_sala > LARGA)),
        "Error de la hora anunciada (min)": float(np.nanmean(err)),
        "Hora anunciada a ±10 min (%)": 100 * float(np.nanmean(err <= 10)),
        "Atraso típico frente a lo anunciado (min)": float(np.nanmedian((ll1 - dice)[ag])),
        "Llegan antes de su hora (min)": float(np.nanmean((cita - lleg)[ag])),
        "Personas en el peor momento": float(jornada.max()),
        "Minutos con la sala llena": int((jornada > SILLAS).sum()),
        "Minutos con la sala colapsada": int((jornada > umbral).sum()),
        "Salieron y volvieron": int((~np.isnan(r["sale"].to_numpy(float))).sum()),
        "No alcanzaron a volver": int(perdidos.sum()),
        "Horas de personal": float(sum(pp) + sum(vv)) * DURACION_FRANJA / 60,
        "Último paciente sale": float(np.nanmax(np.where(np.isnan(r["fin2"]), r["fin1"], r["fin2"]))),
    }
    # Grupos que el problema pone primero: quien viene en ayuno (el examen se invalida si espera demasiado)
    # y los inmunodeprimidos de Oncología y Trasplante (no conviene que esperen con la sala llena).
    ayuno = r["tipo"].isin(AYUNO).to_numpy()
    fila["Ayuno: esperan más de 30 min (%)"] = 100 * float(np.nanmean(en_sala[ayuno] > LARGA)) if ayuno.any() else np.nan
    fila["Ayuno: espera en la sala P90 (min)"] = _p90(en_sala[ayuno])
    inmuno = r["programa"].isin(INMUNODEPRIMIDOS).to_numpy()
    llena = pers > SILLAS
    sale_i, fin_i = r["sale"].to_numpy(float), r["fin_aus"].to_numpy(float)
    minutos_llena = []
    for i in np.flatnonzero(inmuno & ~np.isnan(ll1)):
        a, b = int(lleg[i]), min(int(ll1[i]), len(llena))
        m_ = llena[a:b].copy()
        if not np.isnan(sale_i[i]):                      # salió de la sala y volvió: ese rato no cuenta
            m_[max(0, int(sale_i[i]) - a):max(0, int(fin_i[i]) - a)] = False
        minutos_llena.append(int(m_.sum()))
    fila["Inmunodeprimidos: minutos con la sala llena (prom.)"] = float(np.mean(minutos_llena)) if minutos_llena else 0.0
    if anunciado is not None and len(anunciado):
        fila["Error del pronóstico (min)"] = float(np.nanmean(np.abs(ll1 - r["mediana"].to_numpy(float))[ag]))
    pac = pd.DataFrame({"id_visita": r["id_visita"], "urgencia": urg, "cita": cita, "llegada": lleg,
                        "confirmacion": conf, "anunciado": dice, "llamado": ll1, "en_sala": en_sala})
    return fila, pac, pers


# ------------------------------------------------------------------ un día completo
def probar_dia(args) -> dict:
    tipo, j, modelo, brazos = args
    agenda, turno, m, semilla, tope = armar_dia(tipo, j)
    filas, pacientes, series, planes = [], [], [], []

    def guardar(brazo, dia, serv, anunciado, extra=None):
        fila, pac, pers = medir(dia, serv, anunciado, m.umbral_colapso)
        fila.update({"tipo": tipo.clave, "dia": j, "brazo": brazo})
        if extra:
            fila.update({k: v for k, v in extra.items() if not k.startswith("plan_previo")})
        filas.append(fila)
        pacientes.append(pac.assign(tipo=tipo.clave, dia=j, brazo=brazo))
        if j == 0:
            series.append(pd.DataFrame({"tipo": tipo.clave, "brazo": brazo, "minuto": np.arange(HORIZONTE_MIN),
                                        "personas": pers}))
            planes.append(pd.DataFrame({"tipo": tipo.clave, "brazo": brazo, "franja": np.arange(N_FRANJAS),
                                        "puestos": serv.puestos_por_franja(), "ventanillas": serv.ventanillas_por_franja()}))

    dia = vivir(agenda, turno, m, semilla)
    guardar(BRAZOS[0], dia, turno, None)
    # ¿cuánto se equivoca el pronóstico hecho antes de abrir, solo con la agenda y el turno?
    pr0 = pronosticar(modelo, agenda, turno, 40, semilla=3)
    real = personas(dia, None)[0][:JORNADA_MIN]
    filas[0]["Error del plan antes de abrir (personas)"] = float(np.abs(pr0.banda["p50"][:JORNADA_MIN] - real).mean())
    filas[0]["Pacientes previstos antes de abrir"] = float(np.median(pr0.total_pacientes))
    dia, serv, anun, extra = con_herramienta(modelo, agenda, turno, m, semilla, tope, modo_defecto=True)
    guardar(BRAZOS[1], dia, serv, anun, extra)
    if len(brazos) > 2:
        dia, serv, anun, extra = con_herramienta(modelo, agenda, turno, m, semilla, tope, modo_defecto=False)
        guardar(BRAZOS[2], dia, serv, anun, extra)
    return {"dias": pd.DataFrame(filas), "pacientes": pd.concat(pacientes, ignore_index=True),
            "series": pd.concat(series, ignore_index=True) if series else pd.DataFrame(),
            "planes": pd.concat(planes, ignore_index=True) if planes else pd.DataFrame()}


def modelo_de_prueba(semilla: int = 2026) -> Modelo:
    """El mismo modelo calibrado de la validación: 30 días de registro de otro hospital virtual."""
    from . import db
    historia = list(pd.bdate_range(end=db.FIN_HISTORIA, periods=db.DIAS_HISTORIA))
    return entrenar(generar_mundo(historia, semilla + 1)[:30])


def correr_todo(trabajadores: int | None = None, dias_por_tipo: int = DIAS_POR_TIPO, dias_estres: int = DIAS_ESTRES,
                tipos: list[TipoDia] | None = None, niveles=NIVELES_ESTRES) -> dict[str, pd.DataFrame]:
    modelo = modelo_de_prueba()
    tipos = TIPOS_DIA if tipos is None else tipos
    tareas = [(t, j, modelo, BRAZOS) for t in tipos for j in range(dias_por_tipo)]
    tareas += [(tipo_estres(f), j, modelo, BRAZOS[:2]) for f in niveles for j in range(dias_estres)]
    trabajadores = trabajadores or max(1, min(len(tareas), (os.cpu_count() or 2) - 2))
    if trabajadores == 1:
        res = [probar_dia(x) for x in tareas]
    else:
        with ProcessPoolExecutor(trabajadores) as ex:
            res = list(ex.map(probar_dia, tareas))
    junta = {k: pd.concat([r[k] for r in res if len(r[k])], ignore_index=True) for k in ("dias", "pacientes", "series", "planes")}
    estres = junta["dias"]["tipo"].str.startswith("estres_")
    catalogo = pd.DataFrame([{"tipo": t.clave, "nombre": t.nombre, "descripcion": t.descripcion,
                              "entrenamiento": t.entrenamiento} for t in tipos + [tipo_estres(f) for f in niveles]])
    return {"rigor_dias": junta["dias"][~estres].reset_index(drop=True),
            "rigor_estres": junta["dias"][estres].reset_index(drop=True),
            "rigor_pacientes": junta["pacientes"][~junta["pacientes"]["tipo"].str.startswith("estres_")],
            "rigor_series": junta["series"], "rigor_planes": junta["planes"], "rigor_catalogo": catalogo}


# ------------------------------------------------------------------ resúmenes para el panel
METRICAS = [  # (columna, mejor si es más bajo)
    ("Espera hasta la ventanilla P90 (min)", True),
    ("Espera por el puesto P90 (min)", True),
    ("Minutos esperando en la sala (prom.)", True),
    ("Esperan más de 30 min en la sala (%)", True),
    ("Error de la hora anunciada (min)", True),
    ("Hora anunciada a ±10 min (%)", False),
    ("Personas en el peor momento", True),
    ("Minutos con la sala colapsada", True),
    ("Horas de personal", True),
]


def comparar(dias: pd.DataFrame, tipo: str | None = None, con: str = BRAZOS[1]) -> pd.DataFrame:
    """Promedio sin y con la herramienta, y en cuántos días la herramienta empeoró la medida."""
    d = dias if tipo is None else dias[dias["tipo"] == tipo]
    sin = d[d["brazo"] == BRAZOS[0]].set_index(["tipo", "dia"])
    cc = d[d["brazo"] == con].set_index(["tipo", "dia"]).reindex(sin.index)
    filas = []
    for col, bajo in METRICAS:
        a, b = sin[col].to_numpy(float), cc[col].to_numpy(float)
        peor = (b > a + 0.5) if bajo else (b < a - 0.5)
        cambio = (b.mean() - a.mean()) / a.mean() * 100 if a.mean() else np.nan
        filas.append({"Medida": col, "Sin la herramienta": a.mean(), "Con la herramienta": b.mean(),
                      "Cambio (%)": cambio, "Días en que empeora": int(peor.sum()), "Días": len(a),
                      "Mejor si": "baja" if bajo else "sube"})
    return pd.DataFrame(filas)


def clasificar_tipos(dias: pd.DataFrame) -> pd.DataFrame:
    """Los tres tipos de día del profesor: el modelo se comporta como se espera, predice a medias o
    completamente fuera de lugar. Se mide con el pronóstico hecho antes de abrir (personas en la sala
    minuto a minuto, solo con la agenda y el turno) frente al de un día común. El pronóstico durante el
    día se informa aparte: se corrige solo con lo registrado."""
    con = dias[dias["brazo"] == BRAZOS[1]]
    sin = dias[dias["brazo"] == BRAZOS[0]].set_index(["tipo", "dia"])
    col = "Error del plan antes de abrir (personas)"
    base = sin.loc["normal", col].mean()
    base_hora = con.loc[con["tipo"] == "normal", "Error del pronóstico (min)"].mean()
    filas = []
    for clave, g in con.groupby("tipo", sort=False):
        s = sin.loc[clave]
        e = s[col].mean()
        razon = e / base
        clase = "Como lo espera" if razon <= 1.5 else ("A medias" if razon <= 3 else "Fuera de lugar")
        filas.append({"tipo": clave, "Error antes de abrir (personas)": e, "Veces el error de un día común": razon,
                      "Cómo se comporta el modelo": clase,
                      "Error del pronóstico (min)": g["Error del pronóstico (min)"].mean(),
                      "Veces el error de hora de un día común": g["Error del pronóstico (min)"].mean() / base_hora,
                      "Detectó el imprevisto (%)": 100 * g["detecto"].mean(),
                      "Hora típica del aviso": g["hora_deteccion"].median(),
                      "Avisó holgura (%)": 100 * g["holgura"].notna().mean(),
                      "Espera por el puesto P90 sin": s["Espera por el puesto P90 (min)"].mean(),
                      "Espera por el puesto P90 con": g["Espera por el puesto P90 (min)"].mean(),
                      "Sala colapsada sin (min)": s["Minutos con la sala colapsada"].mean(),
                      "Sala colapsada con (min)": g["Minutos con la sala colapsada"].mean(),
                      "Error de la hora sin (min)": s["Error de la hora anunciada (min)"].mean(),
                      "Error de la hora con (min)": g["Error de la hora anunciada (min)"].mean(),
                      "Horas de personal sin": s["Horas de personal"].mean(),
                      "Horas de personal con": g["Horas de personal"].mean()})
    return pd.DataFrame(filas)


def preparar_rigor() -> None:
    from . import db
    t = time.time()
    tablas = correr_todo()
    with db.closing(db.conectar()) as con:
        for nombre, df in tablas.items():
            df.to_sql(nombre, con, index=False, if_exists="replace")
        con.commit()
    print(f"pruebas de rigor listas ({time.time() - t:.0f} s)")


if __name__ == "__main__":
    preparar_rigor()
