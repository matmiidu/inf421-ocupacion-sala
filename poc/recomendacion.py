"""Reacción anticipada: qué hacer para que la sala no colapse y las esperas no se disparen.

El profesor lo planteó así: "me puede correr un poquito la hora porque estamos colapsados".
Además, el informe 2 apunta a decidir la dotación con datos y no solo con experiencia. Por
eso se comparan varias acciones con el mismo modelo:

- dejar todo como está;
- abrir una ventanilla más;
- habilitar un puesto más en la mañana o en la tarde (hasta los 7 que tiene la sala);
- correr algunas citas a la franja holgada más cercana, con un tope de llamados que el
  personal alcance a hacer. Los exámenes en ayuno no pasan de las 10:30 ni la curva de
  glucosa de las 9:30.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from .config import DURACION_FRANJA, HORA_LIMITE_TIPO, N_FRANJAS, PUESTOS_MAX, Servicio, a_hora
from .pronostico import Estado, Pronostico, pronosticar
from .submodelos import Modelo

MAX_CITAS = 10
OBJETIVO = 0.5


def _franja(h: pd.Series) -> np.ndarray:
    return np.clip((h // DURACION_FRANJA).astype(int), 0, N_FRANJAS - 1).to_numpy()


def correr_citas(modelo: Modelo, agenda: pd.DataFrame, servicio: Servicio, estado: Estado | None = None,
                 replicas: int = 60, max_citas: int = MAX_CITAS) -> tuple[pd.DataFrame, pd.DataFrame, Pronostico]:
    ag = agenda.copy()
    t0 = estado.t0 if estado else 0.0
    llegados = set(estado.registro["id_agenda"].dropna().astype(int)) if estado is not None and len(estado.registro) else set()
    cupo = np.array(servicio.puestos_por_franja()) * DURACION_FRANJA / 7.5   # citas que caben por franja
    actual = pronosticar(modelo, ag, servicio, replicas, semilla=3, estado=estado)
    movidas: list[dict] = []
    ya: set[int] = set()
    while len(movidas) < max_citas:
        prob = actual.tabla["Prob. de colapso"].to_numpy()
        calientes = np.where(prob >= OBJETIVO)[0]
        if not len(calientes):
            break
        k = int(calientes[np.argmax(prob[calientes])])
        fr = _franja(ag["hora_agendada"])
        # Alimentan la franja k las citas de esa franja y de la siguiente (llegan antes de su hora).
        movibles = ag[np.isin(fr, [k, k + 1]) & ~ag["id_agenda"].isin(llegados | ya)
                      & (ag["hora_agendada"] >= t0 + 30)]
        if movibles.empty:
            break
        peso = modelo.ocupacion.medias(movibles["grupo"].to_numpy(), movibles["tipo"].to_numpy())
        movibles = movibles.assign(_peso=peso).sort_values("_peso", ascending=False)
        holgura = actual.tabla["Personas máx. (mediana)"].to_numpy()
        conteo = np.bincount(fr, minlength=N_FRANJAS).astype(float)
        hechos = 0
        for _, cita in movibles.iterrows():
            limite = HORA_LIMITE_TIPO[cita["tipo"]]
            destinos = [j for j in range(k + 2, N_FRANJAS)
                        if j * DURACION_FRANJA <= limite and prob[j] < 0.2
                        and holgura[j] < modelo.ocupacion.umbral - 4 and conteo[j] + 1 <= cupo[j]]
            if not destinos:
                continue
            j = destinos[0]           # la franja holgada más cercana: correr la cita lo menos posible
            nueva = min(j * DURACION_FRANJA + (conteo[j] * 1.7) % DURACION_FRANJA, limite)
            movidas.append({"id_agenda": int(cita["id_agenda"]), "Grupo": cita["grupo"], "Examen": cita["tipo"],
                            "Hora original": a_hora(cita["hora_agendada"]), "Hora propuesta": a_hora(nueva)})
            ag.loc[ag["id_agenda"] == cita["id_agenda"], "hora_agendada"] = round(nueva, 1)
            ya.add(int(cita["id_agenda"]))
            conteo[j] += 1; conteo[k] -= 1
            hechos += 1
            if hechos >= 3 or len(movidas) >= max_citas:
                break
        if hechos == 0:
            break
        actual = pronosticar(modelo, ag, servicio, replicas, semilla=3, estado=estado)
    return pd.DataFrame(movidas, columns=["id_agenda", "Grupo", "Examen", "Hora original", "Hora propuesta"]), ag, actual


def _resumen(nombre: str, pr: Pronostico, desde: int = 0) -> dict:
    t = pr.tabla.iloc[desde:]
    return {"Acción": nombre,
            "Franjas con colapso probable": int((t["Estado"] == "Colapso probable").sum()),
            "Franjas en riesgo": int((t["Estado"] == "Riesgo").sum()),
            "Personas en el peor momento (mediana)": float(t["Personas máx. (mediana)"].max()),
            "Peor espera P90 (min)": float(np.nanmax(t["Espera total P90 (min)"])),
            "Uso de puestos en el peak (%)": float(t["Uso de puestos (%)"].max())}


def evaluar_acciones(modelo: Modelo, agenda: pd.DataFrame, servicio: Servicio, estado: Estado | None = None,
                     replicas: int = 80, max_citas: int = MAX_CITAS):
    """Compara las acciones posibles con el mismo modelo y las mismas réplicas."""
    desde = int((estado.t0 if estado else 0) // DURACION_FRANJA)
    filas, detalle = [], {}
    base = pronosticar(modelo, agenda, servicio, replicas, semilla=3, estado=estado)
    filas.append(_resumen("Dejar todo como está", base, desde)); detalle["Dejar todo como está"] = base
    opciones = [("Abrir una ventanilla más", dataclasses.replace(servicio, n_ventanillas=servicio.n_ventanillas + 1))]
    if servicio.puestos_manana < PUESTOS_MAX:
        opciones.append(("Un puesto más hasta las 10:00",
                         dataclasses.replace(servicio, puestos_manana=servicio.puestos_manana + 1)))
    if servicio.puestos_tarde < PUESTOS_MAX:
        opciones.append(("Un puesto más desde las 10:00",
                         dataclasses.replace(servicio, puestos_tarde=servicio.puestos_tarde + 1)))
    for nombre, s in opciones:
        pr = pronosticar(modelo, agenda, s, replicas, semilla=3, estado=estado)
        filas.append(_resumen(nombre, pr, desde)); detalle[nombre] = pr
    movidas, _, pr = correr_citas(modelo, agenda, servicio, estado, replicas, max_citas)
    nombre = f"Correr {len(movidas)} citas" if len(movidas) else "Correr citas (no hay a quién)"
    filas.append(_resumen(nombre, pr, desde)); detalle["citas"] = pr
    return pd.DataFrame(filas), movidas, detalle
