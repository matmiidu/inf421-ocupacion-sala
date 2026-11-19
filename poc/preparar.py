"""Crea la base de datos y corre la validación una vez (tarda uno o dos minutos)."""
from __future__ import annotations

import pandas as pd

from . import db
from .mundo import generar_mundo
from .validacion import contrastar, curva_aprendizaje, resumir

DIAS_PRUEBA = 10


def validar(semilla: int = 2026, replicas: int = 100) -> None:
    """Entrena con los primeros 30 días de historia y prueba con los últimos 10, sin mirarlos."""
    historia = list(pd.bdate_range(end=db.FIN_HISTORIA, periods=db.DIAS_HISTORIA))
    dias = generar_mundo(historia, semilla + 1)       # otra semilla: días distintos a los de la base
    entreno, prueba = dias[:-DIAS_PRUEBA], dias[-DIAS_PRUEBA:]
    detalle = contrastar(entreno, prueba, replicas)
    with db.closing(db.conectar()) as con:
        detalle.to_sql("validacion_detalle", con, index=False, if_exists="replace")
        resumir(detalle).to_sql("validacion_resumen", con, index=False, if_exists="replace")
        curva_aprendizaje(entreno, prueba[:5], tamanos=(0, 3, 5, 10, 20, 30)).to_sql(
            "curva_aprendizaje", con, index=False, if_exists="replace")
        con.commit()


def preparar() -> None:
    db.crear()
    validar()


if __name__ == "__main__":
    preparar()
    print("Base creada en", db.RUTA)
