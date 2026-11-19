"""Contraste de la hipótesis: ¿se puede predecir el peak de llenado de la sala?

Se entrena con los días de historia y se pronostica cada día de prueba sin mirarlo. Después
se compara con lo que de verdad pasó en el mundo virtual (las personas en la sala minuto a
minuto, que el modelo nunca vio). Se comparan dos versiones del modelo:

- solo prior: el modelo con los supuestos iniciales, sin reentrenar;
- reentrenado: el modelo ajustado con el registro acumulado.

Y dos momentos: antes de que empiece el día (solo con la agenda) y durante el día
(con lo registrado hasta las 8:30 o las 9:00), mirando la hora siguiente.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DURACION_FRANJA, JORNADA_MIN, Mundo, a_hora
from .des import por_franja
from .mundo import DiaVirtual
from .pronostico import Estado, pronosticar
from .submodelos import Modelo

COLUMNAS_TIEMPO = ["llegada", "confirmacion", "llamado1", "fin1", "llamado2", "fin2"]


def estado_hasta(registro: pd.DataFrame, t0: float) -> Estado:
    """Lo que el registro mostraría a las t0: solo las visitas llegadas y los eventos ya ocurridos."""
    r = registro[registro["llegada"] <= t0].copy()
    for c in COLUMNAS_TIEMPO:
        r.loc[r[c] > t0, c] = np.nan
    for c in ["puesto1", "puesto2"]:
        if c in r:
            r.loc[r["llamado1" if c == "puesto1" else "llamado2"].isna(), c] = np.nan
    return Estado(t0=t0, registro=r)


def evaluar_dia(modelo: Modelo, dia: DiaVirtual, t0: float = 0.0, ventana: float | None = None,
                replicas: int = 150, umbral_real: float | None = None) -> dict:
    umbral_real = Mundo().umbral_colapso if umbral_real is None else umbral_real
    estado = estado_hasta(dia.registro, t0) if t0 > 0 else None
    pr = pronosticar(modelo, dia.agenda, dia.servicio, replicas, semilla=7, estado=estado)
    fin = JORNADA_MIN if ventana is None else min(JORNADA_MIN, t0 + ventana)
    tramo = slice(int(t0), int(fin))
    b = pr.banda
    real = dia.personas
    k0, k1 = int(t0 // DURACION_FRANJA), int(np.ceil(fin / DURACION_FRANJA))
    real_f = por_franja(real)[k0:k1]
    prob_f = pr.tabla["Prob. de colapso"].to_numpy()[k0:k1]
    col_real = real_f > umbral_real
    col_pred = prob_f >= 0.5
    aviso = prob_f >= 0.2          # el panel ya muestra "Riesgo" desde 20 %
    return {
        "fecha": dia.fecha,
        "MAE (personas)": float(np.abs(b["p50"][tramo] - real[tramo]).mean()),
        "Cobertura banda 80%": float(((real[tramo] >= b["p10"][tramo]) & (real[tramo] <= b["p90"][tramo])).mean()),
        "Error del pico (franjas)": abs(int(np.argmax(por_franja(b["p50"])[k0:k1])) - int(np.argmax(real_f))),
        "Franjas colapsadas reales": int(col_real.sum()),
        "Detectadas": int((col_real & col_pred).sum()),
        "Falsas alarmas": int((~col_real & col_pred).sum()),
        "Con aviso de riesgo": int((col_real & aviso).sum()),
        "Avisos sin colapso": int((~col_real & aviso).sum()),
        "Brier": float(np.mean((prob_f - col_real) ** 2)),
    }


def contrastar(historia: list[DiaVirtual], prueba: list[DiaVirtual], replicas: int = 150) -> pd.DataFrame:
    cat = lambda k: pd.concat([getattr(d, k) for d in historia], ignore_index=True)
    modelos = {"Solo prior": Modelo.solo_prior(),
               "Reentrenado": Modelo.ajustar(cat("agenda"), cat("registro"), cat("conteos"), cat("marcas"))}
    momentos = {"Antes del día (todo el día)": (0.0, None),
                "A las 8:30 (hora siguiente)": (30.0, 60.0),
                "A las 9:00 (hora siguiente)": (60.0, 60.0)}
    filas = []
    for nombre, mod in modelos.items():
        for momento, (t0, ventana) in momentos.items():
            for d in prueba:
                fila = evaluar_dia(mod, d, t0, ventana, replicas)
                fila.update({"Modelo": nombre, "Momento": momento})
                filas.append(fila)
    return pd.DataFrame(filas)


def resumir(detalle: pd.DataFrame) -> pd.DataFrame:
    g = detalle.groupby(["Momento", "Modelo"], sort=False)
    out = g.agg(**{"MAE (personas)": ("MAE (personas)", "mean"),
                   "Cobertura banda 80%": ("Cobertura banda 80%", "mean"),
                   "Error del pico (franjas)": ("Error del pico (franjas)", "mean"),
                   "Franjas colapsadas": ("Franjas colapsadas reales", "sum"),
                   "Detectadas": ("Detectadas", "sum"),
                   "Falsas alarmas": ("Falsas alarmas", "sum"),
                   "Con aviso de riesgo": ("Con aviso de riesgo", "sum"),
                   "Avisos sin colapso": ("Avisos sin colapso", "sum"),
                   "Brier": ("Brier", "mean")}).reset_index()
    out["Sensibilidad"] = (out["Detectadas"] / out["Franjas colapsadas"].replace(0, np.nan)).round(2)
    return out.round(3)


def curva_aprendizaje(dias: list[DiaVirtual], prueba: list[DiaVirtual], tamanos=(0, 5, 10, 20, 40)) -> pd.DataFrame:
    """Error de los parámetros aprendidos frente a los verdaderos, según los días de registro."""
    m = Mundo()
    filas = []
    for n in tamanos:
        h = dias[:n]
        if n == 0:
            mod = Modelo.solo_prior()
        else:
            cat = lambda k: pd.concat([getattr(d, k) for d in h], ignore_index=True)
            mod = Modelo.ajustar(cat("agenda"), cat("registro"), cat("conteos"), cat("marcas"))
        acomp = np.mean([abs(mod.ocupacion.acompanantes[c] - v) for c, v in m.acompanantes.items()])
        asis = np.mean([abs(mod.llegadas.asistencia[g] - v) for g, v in m.asistencia.items()])
        box = np.mean([abs(mod.despacho.box[t][0] - v[0]) for t, v in m.box.items()])
        mae = np.mean([evaluar_dia(mod, d, 0.0, None, 80)["MAE (personas)"] for d in prueba])
        filas.append({"Días de registro": n,
                      "Error acompañantes (personas)": round(acomp, 2),
                      "Error asistencia (puntos %)": round(100 * asis, 1),
                      "Error tiempo en puesto (min)": round(box, 2),
                      "Error del umbral de colapso": round(abs(mod.ocupacion.umbral - m.umbral_colapso), 1),
                      "MAE del pronóstico (personas)": round(mae, 2)})
    return pd.DataFrame(filas)


def hora(t: float) -> str:
    return a_hora(t)
