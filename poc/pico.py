"""Pico de la sala y anticipación del aviso de colapso, en los mismos 10 días no vistos de la validación.

La hipótesis dice que el modelo predice la ocupación con la anticipación suficiente para ajustar la
dotación antes de que la sala colapse. Aquí se mide eso directamente:
- Pico del día, pronosticado antes de abrir: error en cuántas personas habrá en la peor franja y en a
  qué hora ocurrirá, frente al modelo con solo supuestos y al promedio de los días anteriores.
- Anticipación: para cada franja en que la sala colapsó de verdad, desde qué momento el pronóstico ya
  daba una probabilidad de colapso de 50 % o más para esa franja (y, aparte,
  de 20 % o más, el nivel de riesgo del panel) (se pronostica antes de abrir y cada
  30 minutos con lo registrado hasta ese momento).

Uso:  python -m poc.pico   (guarda las tablas validacion_pico y validacion_anticipacion en datos/poc.db)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import db
from .config import DURACION_FRANJA, JORNADA_MIN, N_FRANJAS, Mundo
from .des import por_franja
from .mundo import generar_mundo
from .preparar import DIAS_PRUEBA, _guardar
from .pronostico import pronosticar
from .submodelos import Modelo
from .validacion import entrenar, estado_hasta

MOMENTOS = [0.0] + [30.0 * k for k in range(1, N_FRANJAS)]


def calcular(semilla: int = 2026, replicas: int = 50, umbral_aviso: float = 0.5) -> tuple[pd.DataFrame, pd.DataFrame]:
    historia = list(pd.bdate_range(end=db.FIN_HISTORIA, periods=db.DIAS_HISTORIA))
    dias = generar_mundo(historia, semilla + 1)
    entreno, prueba = dias[:-DIAS_PRUEBA], dias[-DIAS_PRUEBA:]
    umbral = Mundo().umbral_colapso
    modelos = {"Solo supuestos": Modelo.solo_prior(), "Calibrado": entrenar(entreno)}
    promedio = np.mean([d.personas[:JORNADA_MIN] for d in entreno], axis=0)
    prom_f = por_franja(promedio)

    picos, avisos = [], []
    for d in prueba:
        real_f = por_franja(d.personas)
        k_real = int(np.argmax(real_f))
        colapsa = np.flatnonzero(real_f > umbral)
        fila = {"fecha": d.fecha, "Modelo": "Sin modelo: días anteriores",
                "Error en la altura del pico (personas)": abs(prom_f.max() - real_f.max()),
                "Error en la hora del pico (min)": DURACION_FRANJA * abs(int(np.argmax(prom_f)) - k_real)}
        picos.append(fila)
        for k in colapsa:  # la referencia solo puede avisar antes de abrir
            avisos.append({"fecha": d.fecha, "Modelo": "Sin modelo: días anteriores", "franja": int(k),
                           "Anticipación (min)": DURACION_FRANJA * k if prom_f[k] > umbral else np.nan})
        for nombre, mod in modelos.items():
            prob = {}
            for t0 in MOMENTOS:
                if t0 > 0 and not any(DURACION_FRANJA * k > t0 for k in colapsa):
                    break
                est = estado_hasta(d.registro, t0) if t0 > 0 else None
                pr = pronosticar(mod, d.agenda, d.servicio, replicas, semilla=7, estado=est)
                prob[t0] = pr.tabla["Prob. de colapso"].to_numpy()
                if t0 == 0:
                    p50_f = pr.tabla["Personas máx. (mediana)"].to_numpy()
                    picos.append({"fecha": d.fecha, "Modelo": nombre,
                                  "Error en la altura del pico (personas)": abs(p50_f.max() - real_f.max()),
                                  "Error en la hora del pico (min)": DURACION_FRANJA * abs(int(np.argmax(p50_f)) - k_real)})
            for k in colapsa:
                inicio = DURACION_FRANJA * k
                primero = next((t0 for t0 in MOMENTOS if t0 <= inicio and t0 in prob and prob[t0][k] >= umbral_aviso), None)
                avisos.append({"fecha": d.fecha, "Modelo": nombre, "franja": int(k),
                               "Anticipación (min)": np.nan if primero is None else inicio - primero})
    return pd.DataFrame(picos), pd.DataFrame(avisos)


def resumir(picos: pd.DataFrame, avisos: pd.DataFrame) -> pd.DataFrame:
    filas = []
    for nombre in ["Solo supuestos", "Calibrado", "Sin modelo: días anteriores"]:
        p = picos[picos["Modelo"] == nombre]
        a = avisos[avisos["Modelo"] == nombre]["Anticipación (min)"]
        filas.append({"Modelo": nombre,
                      "Error en la altura del pico (personas)": p["Error en la altura del pico (personas)"].mean(),
                      "Error en la hora del pico (min)": p["Error en la hora del pico (min)"].mean(),
                      "Franjas colapsadas": int(len(a)),
                      "Avisadas antes de ocurrir": int(a.notna().sum()),
                      "Avisadas con 30 min o más": int((a >= 30).sum()),
                      "Anticipación mediana (min)": float(a.median()) if a.notna().any() else np.nan})
    return pd.DataFrame(filas)


if __name__ == "__main__":
    picos, avisos = calcular()
    res = resumir(picos, avisos)
    # Segundo nivel del panel: "riesgo" desde 20 % de probabilidad de colapso (colapso probable desde 50 %).
    _, avisos_riesgo = calcular(umbral_aviso=0.2)
    riesgo = resumir(picos, avisos_riesgo).assign(Aviso="Riesgo (20 % o más)")
    res = pd.concat([res.assign(Aviso="Colapso probable (50 % o más)"), riesgo], ignore_index=True)
    _guardar({"validacion_pico": res, "validacion_anticipacion": avisos})
    pd.set_option("display.width", 200)
    print(res.round(2).to_string(index=False))
    print(avisos.to_string(index=False))
