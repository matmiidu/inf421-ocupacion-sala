"""Crea la base de datos y corre una vez lo que el panel muestra precalculado.

- Escenarios (etapa 4): calibración del escenario base, diseño factorial de 81 escenarios con
  30 réplicas, barrido de la tasa de llegada para contrastar la hipótesis y sensibilidad.
- Verificación y validación (etapa 5): las cinco pruebas del marco metodológico.
- Modelo que aprende (sugerencia del profesor): validación por submodelo y calibración en el
  tiempo con días que el modelo no vio.
- Pruebas de rigor (profesor, 25-11): sin y con la herramienta, tipos de día, imprevistos y
  prueba de estrés (también se pueden correr solas con  python -m poc.rigor).

Tarda unos minutos.
"""
from __future__ import annotations

import json
import time

import pandas as pd

from . import db, escenarios, rigor, verificacion
from .mundo import generar_mundo
from .validacion import calibracion, contra_referencia, contrastar, por_submodelo, resumir

DIAS_PRUEBA = 10


def _guardar(tablas: dict) -> None:
    with db.closing(db.conectar()) as con:
        for nombre, df in tablas.items():
            df.to_sql(nombre, con, index=False, if_exists="replace")
        con.commit()


def validar_modelo(semilla: int = 2026, replicas: int = 50) -> None:
    """Calibra con 30 días y prueba con otros 10 que el modelo no ve (otro hospital virtual)."""
    historia = list(pd.bdate_range(end=db.FIN_HISTORIA, periods=db.DIAS_HISTORIA))
    dias = generar_mundo(historia, semilla + 1)
    entreno, prueba = dias[:-DIAS_PRUEBA], dias[-DIAS_PRUEBA:]
    detalle = contrastar(entreno, prueba, replicas)
    _guardar({"validacion_detalle": detalle, "validacion_resumen": resumir(detalle),
              "validacion_submodelos": por_submodelo(entreno, prueba),
              "validacion_metricas": contra_referencia(entreno, prueba, replicas),
              "calibracion": calibracion(entreno, prueba[:4])})


def experimentar() -> None:
    tv = escenarios.calibrar_ventanilla()
    barrido = escenarios.barrido_tasa(tv)
    hip = escenarios.contraste_hipotesis(barrido)
    conc = verificacion.contra_estado_verdadero(tv)
    little = verificacion.ley_de_little(tv)
    erl = verificacion.contra_erlang()
    _guardar({
        "esc_factorial": escenarios.factorial(tv),
        "esc_barrido": barrido,
        "esc_sensibilidad": escenarios.sensibilidad(tv),
        "ver_concordancia": conc,
        "ver_little": little,
        "ver_extremos": verificacion.condiciones_extremas(),
        "ver_resumen": pd.DataFrame([{"clave": k, "valor": json.dumps(v, ensure_ascii=False, default=float)} for k, v in {
            "t_ventanilla": tv, "hipotesis": hip, "erlang": erl,
            "validez": verificacion.validez_aparente(tv),
            "concordancia": float(conc["Concuerda"].mean()),
            "little_max": float(little["Diferencia relativa"].max()),
        }.items()]),
    })


def leer_resumen() -> dict:
    t = db.leer("ver_resumen")
    return {k: json.loads(v) for k, v in zip(t["clave"], t["valor"])}


def preparar() -> None:
    t = time.time()
    db.crear()
    print(f"base creada ({time.time() - t:.0f} s)")
    experimentar()
    print(f"escenarios y verificación listos ({time.time() - t:.0f} s)")
    validar_modelo()
    print(f"validación del modelo lista ({time.time() - t:.0f} s)")
    rigor.preparar_rigor()


if __name__ == "__main__":
    preparar()
    print("Base en", db.RUTA)
