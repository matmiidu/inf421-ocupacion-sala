"""Reacción anticipada: proponer qué citas correr para que la sala no colapse.

Es la parte que el profesor describió como "me puede correr un poquito la hora porque
estamos colapsados". Se busca la franja con mayor probabilidad de colapso, se toman citas
que alimentan esa franja y se mueven a la franja más holgada que el examen permita (los
exámenes en ayuno y la curva de glucosa no pueden pasar a la tarde). Se repite hasta que
ninguna franja quede con colapso probable o no queden movimientos posibles.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DURACION_FRANJA, HORA_LIMITE_TIPO, N_FRANJAS, Servicio, a_hora
from .pronostico import Estado, Pronostico, pronosticar
from .submodelos import Modelo

POR_PASO = 3
MAX_PASOS = 15
OBJETIVO = 0.5


def _franja(h: pd.Series) -> np.ndarray:
    return np.clip((h // DURACION_FRANJA).astype(int), 0, N_FRANJAS - 1).to_numpy()


def recomendar(modelo: Modelo, agenda: pd.DataFrame, servicio: Servicio, estado: Estado | None = None,
               replicas: int = 60) -> tuple[pd.DataFrame, Pronostico, Pronostico]:
    ag = agenda.copy()
    t0 = estado.t0 if estado else 0.0
    llegados = set(estado.registro["id_agenda"].dropna().astype(int)) if estado is not None and len(estado.registro) else set()
    cupo = np.array(servicio.puestos_por_franja()) * DURACION_FRANJA / 7.5   # citas que caben por franja
    antes = pronosticar(modelo, ag, servicio, replicas, semilla=3, estado=estado)
    actual = antes
    movidas: list[dict] = []
    ya_movidas: set[int] = set()
    for _ in range(MAX_PASOS):
        prob = actual.tabla["Prob. de colapso"].to_numpy()
        calientes = np.where(prob >= OBJETIVO)[0]
        if not len(calientes):
            break
        k = int(calientes[np.argmax(prob[calientes])])
        fr = _franja(ag["hora_agendada"])
        # Alimentan la franja k las citas de esa franja y de la siguiente (llegan antes de su hora).
        movibles = ag[np.isin(fr, [k, k + 1]) & ~ag["id_agenda"].isin(llegados | ya_movidas)
                      & (ag["hora_agendada"] >= t0 + 30)]
        if movibles.empty:
            break
        # Primero las citas que más personas meten a la sala (las que traen más acompañantes).
        peso = modelo.ocupacion.medias(movibles["grupo"].to_numpy(), movibles["tipo"].to_numpy())
        movibles = movibles.assign(_peso=peso).sort_values("_peso", ascending=False)
        holgura = actual.tabla["Personas máx. (mediana)"].to_numpy()
        conteo = np.bincount(fr, minlength=N_FRANJAS).astype(float)
        hechos = 0
        for _, cita in movibles.iterrows():
            limite = HORA_LIMITE_TIPO[cita["tipo"]]
            # La franja holgada más cercana: correr la cita lo menos posible.
            destinos = [j for j in range(k + 2, N_FRANJAS)
                        if j * DURACION_FRANJA <= limite and prob[j] < 0.2
                        and holgura[j] < modelo.ocupacion.umbral - 4 and conteo[j] + 1 <= cupo[j]]
            if not destinos:
                continue
            j = destinos[0]
            nueva = min(j * DURACION_FRANJA + (conteo[j] * 1.7) % DURACION_FRANJA, limite)
            movidas.append({"id_agenda": int(cita["id_agenda"]), "Grupo": cita["grupo"], "Tipo": cita["tipo"],
                            "Hora original": a_hora(cita["hora_agendada"]), "Hora propuesta": a_hora(nueva)})
            ag.loc[ag["id_agenda"] == cita["id_agenda"], "hora_agendada"] = round(nueva, 1)
            ya_movidas.add(int(cita["id_agenda"]))
            conteo[j] += 1; conteo[k] -= 1
            hechos += 1
            if hechos >= POR_PASO:
                break
        if hechos == 0:
            break
        actual = pronosticar(modelo, ag, servicio, replicas, semilla=3, estado=estado)
    return pd.DataFrame(movidas), antes, actual
