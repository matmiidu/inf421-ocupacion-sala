"""Pacientes virtuales: generan la agenda, el registro y la retroalimentación del personal.

En la prueba de concepto no hay datos reales del hospital, así que se fabrica un hospital
virtual con valores "verdaderos" (config.Mundo) que el modelo desconoce. Todo lo que el
modelo puede usar para aprender es lo que tendría el hospital real:

- la agenda (hora, grupo etario y tipo de examen de cada cita);
- el registro de eventos, que sale de sistemas que ya existen (tótem de número de atención,
  admisión en ventanilla y sistema de llamado al box). Nadie le pregunta nada al paciente;
- los conteos rápidos de personas en la sala que hace el personal unas pocas veces al día;
- las marcas de "sala normal" o "sala colapsada" que hace el personal con un botón.

Los acompañantes de cada paciente y las personas en la sala minuto a minuto se guardan
aparte, como "verdad", y solo se usan para validar.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import (GRUPOS, HORA_LIMITE_TIPO, TIPOS, ULTIMA_HORA_AGENDA, Mundo, Servicio)
from .des import MINUTOS, Pacientes, Recorrido, personas_en_sala, simular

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
            filas.append({"hora_agendada": round(hora, 1), "grupo": grupo, "tipo": tipo})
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
    acompanantes: np.ndarray     # verdad, por visita
    personas: np.ndarray         # verdad, personas en la sala por minuto
    conteos: pd.DataFrame
    marcas: pd.DataFrame


def realizar_dia(agenda: pd.DataFrame, servicio: Servicio, m: Mundo,
                 rng: np.random.Generator) -> DiaVirtual:
    fecha = agenda["fecha"].iloc[0]
    asiste = rng.random(len(agenda)) < agenda["grupo"].map(m.asistencia).to_numpy()
    vienen = agenda[asiste].reset_index(drop=True)
    med = vienen["grupo"].map(lambda g: m.adelanto[g][0]).to_numpy()
    sd = vienen["grupo"].map(lambda g: m.adelanto[g][1]).to_numpy()
    llegada = np.clip(vienen["hora_agendada"].to_numpy() + rng.normal(med, sd), 0, None)

    n_urg = rng.poisson(m.urgencias_por_hora * ULTIMA_HORA_AGENDA / 60)
    urg = pd.DataFrame({
        "id_agenda": np.nan, "hora_agendada": np.nan,
        "grupo": [GRUPOS[i] for i in rng.choice(3, n_urg, p=(0.05, 0.5, 0.45))],
        "tipo": "Sangre"})
    llegada = np.concatenate([llegada, rng.uniform(0, ULTIMA_HORA_AGENDA, n_urg)])
    vis = pd.concat([vienen[["id_agenda", "hora_agendada", "grupo", "tipo"]], urg], ignore_index=True)
    vis["urgencia"] = vis["id_agenda"].isna()

    n = len(vis)
    box1 = np.empty(n); box2 = np.full(n, np.nan)
    for t in TIPOS:
        sel = (vis["tipo"] == t).to_numpy()
        box1[sel] = lognormal(rng, *m.box[t], sel.sum())
        if t == "Curva de glucosa":
            box2[sel] = lognormal(rng, *m.box[t], sel.sum())
    curva = (vis["tipo"] == "Curva de glucosa").to_numpy()
    vm = servicio.ventanilla_media
    pac = Pacientes(llegada=llegada, curva=curva, urgencia=vis["urgencia"].to_numpy(),
                    ventanilla=rng.triangular(0.5 * vm, vm, 1.8 * vm, n),
                    box1=box1, box2=np.nan_to_num(box2))
    rec = simular(pac, servicio.puestos_por_franja(), servicio.n_ventanillas)
    medias = np.array([m.acompanantes[(g, t)] for g, t in zip(vis["grupo"], vis["tipo"])])
    acomp = np.minimum(rng.poisson(medias), 3)
    personas = personas_en_sala(pac, rec, acomp)

    registro = armar_registro(fecha, vis, pac, rec)

    # Conteos rápidos del personal: seis al día, con error de una persona más o menos.
    t_c = np.sort(rng.choice(np.arange(5, 420), 6, replace=False))
    conteos = pd.DataFrame({"fecha": fecha, "minuto": t_c,
                            "personas": np.maximum(0, np.round(personas[t_c] + rng.normal(0, 1, 6)))})
    # Marcas de estado: el personal aprieta "normal" o "colapsada" unas seis veces al día.
    t_m = np.sort(rng.choice(np.arange(0, 480), 6, replace=False))
    percibido = personas[t_m] + rng.normal(0, m.ruido_colapso, 6)
    marcas = pd.DataFrame({"fecha": fecha, "minuto": t_m,
                           "estado": np.where(percibido > m.umbral_colapso, "colapsada", "normal")})
    return DiaVirtual(fecha, servicio, agenda, registro, acomp, personas, conteos, marcas)


def armar_registro(fecha: str, vis: pd.DataFrame, pac: Pacientes, rec: Recorrido) -> pd.DataFrame:
    reg = pd.DataFrame({
        "fecha": fecha, "id_visita": np.arange(1, len(vis) + 1),
        "id_agenda": vis["id_agenda"].to_numpy(), "hora_agendada": vis["hora_agendada"].to_numpy(),
        "grupo": vis["grupo"].to_numpy(), "tipo": vis["tipo"].to_numpy(),
        "urgencia": vis["urgencia"].to_numpy(),
        "llegada": pac.llegada, "confirmacion": rec.confirmacion,
        "llamado1": rec.llamado1, "fin1": rec.fin1, "llamado2": rec.llamado2, "fin2": rec.fin2,
        "puesto1": rec.puesto1, "puesto2": rec.puesto2})
    return reg.sort_values("llegada").reset_index(drop=True)


def servicio_del_dia(rng: np.random.Generator, m: Mundo) -> Servicio:
    if rng.random() < m.prob_falta_personal:
        return Servicio(puestos_manana=6)
    return Servicio()


def generar_mundo(fechas: list[pd.Timestamp], semilla: int = 2026, m: Mundo | None = None) -> list[DiaVirtual]:
    m = m or Mundo()
    rng = np.random.default_rng(semilla)
    dias = []
    for f in fechas:
        agenda = generar_agenda(f, m, rng)
        dias.append(realizar_dia(agenda, servicio_del_dia(rng, m), m, rng))
    return dias


def personas_verdad_df(dias: list[DiaVirtual]) -> pd.DataFrame:
    return pd.concat([pd.DataFrame({"fecha": d.fecha, "minuto": MINUTOS.astype(int), "personas": d.personas})
                      for d in dias], ignore_index=True)
