"""Pacientes virtuales: generan la agenda, el registro y la retroalimentación del personal.

No hay datos reales del laboratorio, así que se fabrica un hospital virtual con valores
"verdaderos" (config.Mundo) que el modelo desconoce. Lo único que el modelo puede usar para
calibrarse es lo que tendría el hospital real, sin preguntarle nada al paciente:

- la agenda (hora, grupo etario y tipo de examen de cada cita) y el turno del día;
- el registro del panel de recepción: quién llega y a qué viene (examen, edad, programa), el
  llamado a ventanilla, la confirmación, el llamado al puesto y el término de cada toma.
  Recepción anota los acompañantes solo cuando alcanza a verlos; nunca se le pregunta al
  paciente;
- un toque por hora del personal en una pantalla: sala "normal", "llena" (todas las sillas
  ocupadas) o "colapsada" (gente de pie, la sala no da abasto);
- opcionalmente, un par de conteos rápidos al día, o la lectura de un sensor de ocupación.

Los acompañantes verdaderos de cada paciente y el estado de la sala minuto a minuto (que el
simulador observa por su cuenta) se guardan aparte, como "verdad", y solo se usan para
verificar y validar.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import (GRUPOS, HORA_LIMITE_TIPO, NIVELES, PROGRAMAS, SILLAS, TIPOS, ULTIMA_HORA_AGENDA, Mundo,
                     INMUNODEPRIMIDOS, Servicio)
from .des import Pacientes, Recorrido, personas_en_sala, simular

ESCALA_DIA = {0: 1.06, 1: 1.00, 2: 1.00, 3: 0.96, 4: 0.88}   # lunes más cargado, viernes menos


def lognormal(rng: np.random.Generator, media: float, desv: float, n: int) -> np.ndarray:
    s2 = np.log(1 + (desv / media) ** 2)
    return rng.lognormal(np.log(media) - s2 / 2, np.sqrt(s2), n)


def generar_agenda(fecha: pd.Timestamp, m: Mundo, rng: np.random.Generator) -> pd.DataFrame:
    escala = ESCALA_DIA[fecha.weekday()] * rng.normal(1, 0.05)
    filas = []
    for h, base in enumerate(m.agenda_por_hora):
        n = int(round(base * escala))
        for j in range(n):
            hora = h * 60 + j * 60 / n
            if hora > ULTIMA_HORA_AGENDA:
                continue
            grupo = GRUPOS[rng.choice(3, p=m.mezcla_grupos)]
            tipo = TIPOS[rng.choice(3, p=m.mezcla_tipos)]
            if hora > HORA_LIMITE_TIPO[tipo]:
                tipo = "Sangre"
            programa = PROGRAMAS[rng.choice(3, p=m.mezcla_programas)]
            filas.append({"hora_agendada": round(hora, 1), "grupo": grupo, "tipo": tipo, "programa": programa})
    df = pd.DataFrame(filas)
    df.insert(0, "id_agenda", np.arange(1, len(df) + 1))
    df.insert(0, "fecha", fecha.strftime("%Y-%m-%d"))
    return df


@dataclass
class DiaVirtual:
    fecha: str
    servicio: Servicio
    agenda: pd.DataFrame
    registro: pd.DataFrame       # lo que ve el hospital
    acompanantes: np.ndarray     # verdad, por visita (en el orden del registro)
    personas: np.ndarray         # verdad, personas en la sala por minuto
    conteos: pd.DataFrame
    marcas: pd.DataFrame
    verdad: pd.DataFrame | None = None   # tiempos verdaderos de cada visita (para la demostración en vivo)
    estado: dict | None = None           # estado verdadero minuto a minuto que observó el simulador


def nivel_de(personas: np.ndarray, m: Mundo, rng: np.random.Generator) -> np.ndarray:
    """Cómo juzga el personal la sala: 'llena' si no quedan sillas, 'colapsada' sobre su umbral."""
    percibido = personas + rng.normal(0, m.ruido_marca, len(personas))
    return np.where(percibido > m.umbral_colapso, NIVELES[2],
                    np.where(percibido >= SILLAS, NIVELES[1], NIVELES[0]))


def realizar_dia(agenda: pd.DataFrame, servicio: Servicio, m: Mundo,
                 rng: np.random.Generator) -> DiaVirtual:
    fecha = agenda["fecha"].iloc[0]
    p_llega = agenda["grupo"].map(m.asistencia).to_numpy() + agenda["tipo"].map(m.asistencia_tipo).to_numpy()
    p_llega = p_llega + m.asistencia_delta
    vienen = agenda[rng.random(len(agenda)) < p_llega].reset_index(drop=True)
    med = vienen["grupo"].map(lambda g: m.adelanto[g][0]).to_numpy() + vienen["tipo"].map(m.adelanto_tipo).to_numpy()
    med = med + m.adelanto_delta
    sd = vienen["grupo"].map(lambda g: m.adelanto[g][1]).to_numpy()
    llegada = np.clip(vienen["hora_agendada"].to_numpy() + rng.normal(med, sd), 0, None)

    n_urg = rng.poisson(m.urgencias_por_hora * ULTIMA_HORA_AGENDA / 60)
    urg = pd.DataFrame({
        "id_agenda": np.nan, "hora_agendada": np.nan,
        "grupo": [GRUPOS[i] for i in rng.choice(3, n_urg, p=(0.05, 0.5, 0.45))],
        "programa": [PROGRAMAS[i] for i in rng.choice(3, n_urg, p=m.mezcla_programas_urgencia)],
        "tipo": "Sangre"})
    llegada = np.concatenate([llegada, rng.uniform(0, ULTIMA_HORA_AGENDA, n_urg)])
    for desde, hasta, por_hora in m.urgencias_extra:
        # un brote o un accidente: urgencias de más en un tramo del día
        n_x = rng.poisson(por_hora * (hasta - desde) / 60)
        urg = pd.concat([urg, pd.DataFrame({
            "id_agenda": np.nan, "hora_agendada": np.nan,
            "grupo": [GRUPOS[i] for i in rng.choice(3, n_x, p=(0.15, 0.6, 0.25))],
            "programa": [PROGRAMAS[i] for i in rng.choice(3, n_x, p=m.mezcla_programas_urgencia)],
            "tipo": "Sangre"})], ignore_index=True)
        llegada = np.concatenate([llegada, rng.uniform(desde, hasta, n_x)])
    vis = pd.concat([vienen[["id_agenda", "hora_agendada", "grupo", "tipo", "programa"]], urg], ignore_index=True)
    vis["urgencia"] = vis["id_agenda"].isna()

    n = len(vis)
    box1 = np.empty(n); box2 = np.zeros(n)
    for t in TIPOS:
        sel = (vis["tipo"] == t).to_numpy()
        box1[sel] = lognormal(rng, *m.box[t], sel.sum())
        if t == "Curva de glucosa":
            box2[sel] = lognormal(rng, *m.box[t], sel.sum())
    curva = (vis["tipo"] == "Curva de glucosa").to_numpy()
    t_vent = lognormal(rng, *m.ventanilla, n)
    if m.ventanilla_lenta:
        desde, hasta, factor = m.ventanilla_lenta
        t_vent = np.where((llegada >= desde) & (llegada < hasta), t_vent * factor, t_vent)
    pac = Pacientes(hora_cita=vis["hora_agendada"].to_numpy(float),
                    llegada=llegada, curva=curva, urgencia=vis["urgencia"].to_numpy(),
                    ventanilla=t_vent, box1=box1, box2=box2)
    if servicio.prioriza_avisos:
        agendado = ~vis["urgencia"].to_numpy()
        pac.prioritario = vis["programa"].isin(INMUNODEPRIMIDOS).to_numpy() & agendado & (not servicio.solo_ayuno)
        ayuno = vis["tipo"].isin(["Sangre en ayuno", "Curva de glucosa"]).to_numpy() & agendado
        desde = np.fmax(llegada, vis["hora_agendada"].to_numpy(float))
        pac.limite_espera = np.where(ayuno, desde + servicio.limite_ayuno, np.nan)
    factores = [m.velocidad_func[tm] for tm in servicio.funcionarias]
    medias = np.array([m.acompanantes[(g, t)] for g, t in zip(vis["grupo"], vis["tipo"])])
    acomp = rng.poisson(medias)
    # El simulador guarda el estado verdadero minuto a minuto, por un camino distinto al del
    # registro: así se verifica que los indicadores se calculen bien (etapa 5).
    rec = simular(pac, servicio.puestos_por_franja(), servicio.ventanillas_por_franja(), factores,
                  monitor=True, acompanantes=acomp)
    personas = rec.estado["personas"]

    registro = armar_registro(fecha, vis, pac, rec, servicio)
    # Recepción anota los acompañantes solo a veces; nunca se le pregunta al paciente.
    anota = rng.random(len(registro)) < m.prob_anota_acompanantes
    orden = registro["id_visita"].to_numpy() - 1
    registro["acompanantes"] = np.where(anota, acomp[orden], np.nan)
    verdad = pd.DataFrame({"fecha": fecha, "id_visita": registro["id_visita"].to_numpy(),
                           "t_ventanilla": pac.ventanilla[orden], "box1": box1[orden], "box2": box2[orden],
                           "acomp": acomp[orden], "anota": anota})

    # La pantalla le pide un toque al personal cada media hora en la mañana y dos en la tarde.
    t_m = np.r_[np.arange(15, 270, 30) + rng.integers(-5, 6, 9), np.sort(rng.choice(np.arange(270, 480), 2, replace=False))]
    marcas = pd.DataFrame({"fecha": fecha, "minuto": t_m, "estado": nivel_de(personas[t_m], m, rng)})
    t_c = np.sort(rng.choice(np.arange(5, 420), m.conteos_por_dia, replace=False))
    conteos = pd.DataFrame({"fecha": fecha, "minuto": t_c,
                            "personas": np.maximum(0, np.round(personas[t_c] + rng.normal(0, 1, len(t_c))))})
    return DiaVirtual(fecha, servicio, agenda, registro, acomp[orden], personas, conteos, marcas, verdad, rec.estado)


def quien_atendio(puesto: np.ndarray, servicio: Servicio) -> np.ndarray:
    tm = np.array(servicio.funcionarias, dtype=object)
    p = np.asarray(puesto, float)
    return np.where(np.isnan(p), None, tm[np.nan_to_num(p, nan=1).astype(int) - 1])


def armar_registro(fecha: str, vis: pd.DataFrame, pac: Pacientes, rec: Recorrido,
                   servicio: Servicio) -> pd.DataFrame:
    reg = pd.DataFrame({
        "fecha": fecha, "id_visita": np.arange(1, len(vis) + 1),
        "id_agenda": vis["id_agenda"].to_numpy(), "hora_agendada": vis["hora_agendada"].to_numpy(),
        "grupo": vis["grupo"].to_numpy(), "tipo": vis["tipo"].to_numpy(),
        "programa": vis["programa"].to_numpy(), "urgencia": vis["urgencia"].to_numpy(),
        "llegada": pac.llegada, "llamado_v": rec.llamado_v, "confirmacion": rec.confirmacion,
        "llamado1": rec.llamado1, "fin1": rec.fin1, "llamado2": rec.llamado2, "fin2": rec.fin2,
        "puesto1": rec.puesto1, "puesto2": rec.puesto2,
        "func1": quien_atendio(rec.puesto1, servicio), "func2": quien_atendio(rec.puesto2, servicio)})
    return reg.sort_values("llegada", kind="stable").reset_index(drop=True)


def servicio_del_dia(rng: np.random.Generator, m: Mundo) -> Servicio:
    """Turno del día: qué funcionarias están y en qué puesto. A veces falta uno en la mañana."""
    turno = tuple(str(x) for x in rng.choice(list(m.velocidad_func), 7, replace=False))
    if rng.random() < m.prob_falta_personal:
        return Servicio(puestos_manana=6, funcionarias=turno)
    return Servicio(funcionarias=turno)


def generar_mundo(fechas: list[pd.Timestamp], semilla: int = 2026, m: Mundo | None = None) -> list[DiaVirtual]:
    m = m or Mundo()
    rng = np.random.default_rng(semilla)
    dias = []
    for f in fechas:
        agenda = generar_agenda(f, m, rng)
        dias.append(realizar_dia(agenda, servicio_del_dia(rng, m), m, rng))
    return dias
