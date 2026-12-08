"""Verificación y validación (etapa 5 del marco metodológico, OE5).

1. Verificación contra el estado verdadero: lo que calcula el módulo de indicadores desde el
   registro se compara con lo que el simulador observó minuto a minuto por su cuenta.
   Concuerda si el error relativo no pasa del 5 % (o el absoluto es despreciable). Meta: 95 %.
2. Condiciones extremas y calidad de datos: sin llegadas el uso es cero; con demanda muy
   superior a la capacidad los puestos quedan llenos y la fila crece; el registro detecta
   horas faltantes o fuera de orden.
3. Validez aparente: el escenario base reproduce lo que el personal observa (espera
   promedio cercana a 8 minutos, peak de 8:00 a 10:00, congestión en la sala de espera).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .config import DURACION_FRANJA, N_FRANJAS, Servicio
from .des import Pacientes, simular
from .escenarios import REPLICAS, Escenario, _registro, generar_dia
from .indicadores import indicadores_franja, uso_desde_ocupados
from .registro import revisar

TOL_REL = 0.05


def concuerda(calculado: np.ndarray, verdadero: np.ndarray, tol_abs: float) -> np.ndarray:
    return np.abs(calculado - verdadero) <= np.maximum(TOL_REL * np.abs(verdadero), tol_abs)


def contra_estado_verdadero(t_ventanilla: float, replicas: int = REPLICAS) -> pd.DataFrame:
    """Prueba 1: para cada franja de cada réplica, indicador calculado contra estado verdadero."""
    e = Escenario(t_ventanilla=t_ventanilla)
    serv = e.servicio()
    puestos = np.array(serv.puestos_por_franja(), float)
    filas = []
    for r in range(replicas):
        rng = np.random.default_rng(70_000 + r)
        pac, acomp = generar_dia(e, rng)
        rec = simular(pac, serv.puestos_por_franja(), serv.ventanillas_por_franja(), monitor=True,
                      acompanantes=acomp)
        t = indicadores_franja(_registro(pac, rec), serv, acomp)
        est = rec.estado
        bloque = lambda x: x[: N_FRANJAS * DURACION_FRANJA].reshape(N_FRANJAS, DURACION_FRANJA)
        verdad = {
            "Personas en la sala (prom.)": (bloque(est["personas"]).mean(axis=1), 0.25),
            "Pacientes esperando (prom.)": (bloque(est["fila_ventanilla"] + est["en_ventanilla"]
                                                   + est["esperando_puesto"] + est["entre_tomas"]).mean(axis=1), 0.25),
            # el simulador mira cada minuto; el indicador integra el tiempo exacto de cada punción
            "Uso de puestos": (uso_desde_ocupados(est["en_puesto"], puestos), 0.03),
        }
        for nombre, (v, tol) in verdad.items():
            c = t[nombre].to_numpy(float)
            ok = concuerda(c, v, tol)
            for k in range(N_FRANJAS):
                filas.append({"Réplica": r, "Franja": t["Franja"].iloc[k], "Indicador": nombre,
                              "Calculado": c[k], "Verdadero": v[k], "Concuerda": bool(ok[k])})
    return pd.DataFrame(filas)


def condiciones_extremas() -> pd.DataFrame:
    """Prueba 2: casos límite y reglas de consistencia del registro."""
    serv = Servicio()
    filas = []
    vacio = Pacientes(*(np.zeros(0) for _ in range(6)))
    vacio.curva = vacio.curva.astype(bool); vacio.urgencia = vacio.urgencia.astype(bool)
    rec = simular(vacio, serv.puestos_por_franja(), serv.ventanillas_por_franja())
    t = indicadores_franja(_registro(vacio, rec), serv, np.zeros(0))
    filas.append({"Prueba": "Sin llegadas, el uso de los puestos es cero",
                  "Resultado": f"uso máximo {t['Uso de puestos'].max():.2f}", "Aprobada": bool(t["Uso de puestos"].max() == 0)})

    rng = np.random.default_rng(1)
    n = 600
    llegada = np.sort(rng.uniform(0, 120, n))
    pac = Pacientes(llegada, np.zeros(n, bool), np.zeros(n, bool), np.full(n, 0.5), rng.uniform(5, 10, n), np.zeros(n))
    rec = simular(pac, serv.puestos_por_franja(), [6] * N_FRANJAS, monitor=True, acompanantes=np.zeros(n))
    t = indicadores_franja(_registro(pac, rec), serv, np.zeros(n))
    fila_puesto = rec.estado["esperando_puesto"]
    # desde las 8:30: en los primeros minutos del día los puestos todavía se están llenando
    filas.append({"Prueba": "Con demanda muy superior a la capacidad, los puestos quedan llenos",
                  "Resultado": f"uso de 8:30 a 10:00: {t['Uso de puestos'].iloc[1:4].min():.2f}",
                  "Aprobada": bool(t["Uso de puestos"].iloc[1:4].min() > 0.98)})
    filas.append({"Prueba": "Y la fila crece durante el peak",
                  "Resultado": f"{fila_puesto[30]:.0f} esperando a las 8:30 y {fila_puesto[110]:.0f} a las 9:50",
                  "Aprobada": bool(fila_puesto[110] > fila_puesto[30])})

    malo = pd.DataFrame([
        {"id_visita": 1, "llegada": 10.0, "confirmacion": 5.0, "llamado1": 20.0, "fin1": 28.0, "acompanantes": 1},
        {"id_visita": 2, "llegada": 10.0, "confirmacion": 12.0, "llamado1": 30.0, "fin1": 25.0, "acompanantes": 0},
        {"id_visita": 3, "llegada": 700.0, "confirmacion": np.nan, "llamado1": np.nan, "fin1": np.nan, "acompanantes": 0},
        {"id_visita": 4, "llegada": 10.0, "confirmacion": np.nan, "llamado1": 30.0, "fin1": 36.0, "acompanantes": -1},
        {"id_visita": 5, "llegada": 10.0, "confirmacion": 13.0, "llamado1": 20.0, "fin1": 27.0, "acompanantes": 2},
    ])
    problemas = revisar(malo)
    detectadas = set(problemas["id_visita"])
    filas.append({"Prueba": "El registro detecta horas fuera de orden, faltantes, fuera de la jornada y acompañantes negativos",
                  "Resultado": f"marcó las visitas {sorted(int(x) for x in detectadas)} de 1 a 4 con error y dejó pasar la 5",
                  "Aprobada": detectadas == {1, 2, 3, 4}})
    return pd.DataFrame(filas)


def validez_aparente(t_ventanilla: float, replicas: int = REPLICAS) -> dict:
    """Prueba 3: lo que se le muestra a la jefatura para que diga si se parece a lo que ve."""
    from .escenarios import correr
    e = Escenario(t_ventanilla=t_ventanilla)
    tablas = correr(e, replicas, semilla=60_000)
    prom = pd.concat(tablas).groupby("Franja", sort=False).mean(numeric_only=True)
    pico = prom["Llegadas"].to_numpy().argmax()
    esperas = np.array([t["Espera promedio del día"].iloc[0] for t in tablas])
    ic = float(stats.t.ppf(0.975, len(esperas) - 1) * esperas.std(ddof=1) / np.sqrt(len(esperas)))
    return {"Espera promedio (min)": float(esperas.mean()), "IC 95 % (±min)": ic,
            "Reproduce los 8 minutos declarados": bool(abs(esperas.mean() - 8) <= ic),
            "Peak entre 8:00 y 10:00": bool(pico < 4),
            "Franja con más llegadas": prom.index[pico],
            "Franjas con la sala sobre las 14 sillas (promedio)": int((prom["Personas en la sala (prom.)"] > 14).sum()),
            "Personas en la sala en la peor franja (promedio)": float(prom["Personas en la sala (prom.)"].max())}
