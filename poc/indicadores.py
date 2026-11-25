"""Módulo de indicadores (etapa 3 del marco metodológico, OE3).

Calcula, para cada franja de 30 minutos y solo a partir del registro, los indicadores de la
sección 10.6 del informe 2:

- Uso de los puestos: tiempo total de punción dentro de la franja dividido por el tiempo
  disponible (puestos abiertos por 30 minutos). Cuando se cierra un puesto, la funcionaria
  termina la atención en curso y ese puesto cuenta como abierto mientras tanto.
- Personas en la sala de espera: promedio y máximo de pacientes que esperan (antes o después
  de la ventanilla y entre las tomas de la curva) más sus acompañantes, frente a las 14 sillas,
  y los minutos de la franja sobre ese aforo.
- Espera: promedio y percentil 90 (P90, lo que no supera 9 de cada 10 pacientes).
- Descomposición de la espera: llegada a ventanilla y ventanilla al puesto.

No sabe si el registro viene del hospital virtual o del real: el formato es el mismo.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .config import (CAPACIDAD_OCIOSA, DURACION_FRANJA, N_FRANJAS, SATURACION_PUESTOS, SILLAS, Servicio,
                     etiqueta_franja)
from .des import MINUTOS, _presentes

JORNADA = np.arange(N_FRANJAS * DURACION_FRANJA)


def _col(r: pd.DataFrame, c: str) -> np.ndarray:
    return r[c].to_numpy(float) if c in r else np.full(len(r), np.nan)


def personas_por_minuto(registro: pd.DataFrame, acompanantes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pacientes esperando y personas en la sala (con acompañantes), minuto a minuto."""
    r = registro
    curva = (r["tipo"] == "Curva de glucosa").to_numpy() if len(r) else np.zeros(0, bool)
    llegada, ll1, f1, ll2, f2 = (_col(r, c) for c in ("llegada", "llamado1", "fin1", "llamado2", "fin2"))
    salida = np.where(curva, f2, f1)
    abierto = 1e6   # sigue en la sala al cierre del registro
    ll1_ = np.where(np.isnan(ll1), abierto, ll1)
    ll2_ = np.where(curva & ~np.isnan(f1) & np.isnan(ll2), abierto, ll2)
    salida_ = np.where(np.isnan(salida), abierto, salida)
    esperan = _presentes(llegada, ll1_) + _presentes(f1, ll2_)
    pers = esperan + _presentes(llegada, salida_, np.nan_to_num(np.asarray(acompanantes, float)))
    return esperan, pers


def uso_puestos(registro: pd.DataFrame, puestos: list[int]) -> np.ndarray:
    """Tiempo de punción dentro de cada franja / tiempo de puestos abiertos.

    Cuando se cierra un puesto, la funcionaria termina al paciente que está atendiendo: mientras
    lo atiende, ese puesto cuenta como abierto. Así el uso nunca pasa de 100 %.
    """
    a = np.r_[_col(registro, "llamado1"), _col(registro, "llamado2")]
    b = np.r_[_col(registro, "fin1"), _col(registro, "fin2")]
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok], b[ok]
    m = np.arange(N_FRANJAS * DURACION_FRANJA, dtype=float)
    ocupados = np.clip(np.minimum(b[:, None], m + 1) - np.maximum(a[:, None], m), 0, None).sum(axis=0)
    return uso_desde_ocupados(ocupados, puestos)


def uso_desde_ocupados(ocupados: np.ndarray, puestos: list[int]) -> np.ndarray:
    """Uso por franja a partir de los puestos ocupados en cada minuto (registro o simulador)."""
    ocupados = np.asarray(ocupados, float)[: N_FRANJAS * DURACION_FRANJA].reshape(N_FRANJAS, DURACION_FRANJA)
    plan = np.maximum(np.asarray(puestos, float), 1)[:, None]
    abiertos = np.maximum(plan, ocupados)
    return ocupados.sum(axis=1) / abiertos.sum(axis=1)


def indicadores_franja(registro: pd.DataFrame, servicio: Servicio, acompanantes: np.ndarray,
                       sillas: int = SILLAS, saturacion: float = SATURACION_PUESTOS,
                       ociosa: float = CAPACIDAD_OCIOSA) -> pd.DataFrame:
    """Una fila por franja con los indicadores y su clasificación (etapa 4)."""
    r = registro
    esperan, pers = personas_por_minuto(r, acompanantes)
    bloques_p = pers[JORNADA].reshape(N_FRANJAS, DURACION_FRANJA)
    bloques_e = esperan[JORNADA].reshape(N_FRANJAS, DURACION_FRANJA)
    puestos = servicio.puestos_por_franja()
    uso = uso_puestos(r, puestos)
    llegada = _col(r, "llegada")
    k = np.clip((llegada // DURACION_FRANJA).astype(int), 0, N_FRANJAS - 1) if len(r) else np.zeros(0, int)
    espera = _col(r, "llamado1") - llegada
    antes = _col(r, "confirmacion") - llegada
    despues = _col(r, "llamado1") - _col(r, "confirmacion")
    filas = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for j in range(N_FRANJAS):
            sel = (k == j) & ~np.isnan(espera)
            filas.append({
                "Franja": etiqueta_franja(j), "Llegadas": int((k == j).sum()), "Puestos": puestos[j],
                "Uso de puestos": uso[j],
                "Pacientes esperando (prom.)": bloques_e[j].mean(),
                "Personas en la sala (prom.)": bloques_p[j].mean(), "Personas en la sala (máx.)": bloques_p[j].max(),
                "Minutos sobre las sillas": int((bloques_p[j] > sillas).sum()),
                "Espera promedio": np.nanmean(espera[sel]) if sel.any() else np.nan,
                "Espera P90": np.nanpercentile(espera[sel], 90) if sel.any() else np.nan,
                "Llegada a ventanilla": np.nanmean(antes[sel]) if sel.any() else np.nan,
                "Ventanilla al puesto": np.nanmean(despues[sel]) if sel.any() else np.nan,
            })
    t = pd.DataFrame(filas)
    t["Sala saturada"] = t["Personas en la sala (prom.)"] > sillas
    t["Puestos saturados"] = t["Uso de puestos"] > saturacion
    t["Capacidad ociosa"] = t["Uso de puestos"] < ociosa
    return t


def clasificar(t: pd.DataFrame) -> pd.Series:
    """Texto corto para el personal: qué pasa en cada franja."""
    return pd.Series(np.select(
        [t["Sala saturada"] & t["Puestos saturados"], t["Sala saturada"], t["Puestos saturados"],
         t["Capacidad ociosa"]],
        ["Sala y puestos saturados", "Sala saturada", "Puestos saturados", "Capacidad ociosa"], "Normal"),
        index=t.index)


def resumen_dia(registro: pd.DataFrame) -> dict:
    """Totales del día para la validez aparente: espera promedio, P90 y peak de llegadas."""
    espera = (registro["llamado1"] - registro["llegada"]).to_numpy(float)
    k = np.clip((registro["llegada"] // DURACION_FRANJA).astype(int), 0, N_FRANJAS - 1)
    llegadas = np.bincount(k, minlength=N_FRANJAS)
    return {"Pacientes": len(registro), "Espera promedio": float(np.nanmean(espera)),
            "Espera P90": float(np.nanpercentile(espera, 90)), "Franja con más llegadas": int(np.argmax(llegadas))}


__all__ = ["MINUTOS", "personas_por_minuto", "uso_puestos", "uso_desde_ocupados", "indicadores_franja", "clasificar", "resumen_dia"]
