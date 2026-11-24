"""Crea la base de datos y corre la validación una vez (tarda unos tres minutos)."""
from __future__ import annotations

import pandas as pd

from . import db
from .mundo import generar_mundo
from .validacion import calibracion, contrastar, por_submodelo, resumir

DIAS_PRUEBA = 10


def validar(semilla: int = 2026, replicas: int = 100) -> None:
    """Calibra con los primeros 30 días y prueba con los últimos 10, que el modelo no ve.

    Usa otro hospital virtual (otra semilla) que el de la base, para no validar con los
    mismos días con que se entrena el panel.
    """
    historia = list(pd.bdate_range(end=db.FIN_HISTORIA, periods=db.DIAS_HISTORIA))
    dias = generar_mundo(historia, semilla + 1)
    entreno, prueba = dias[:-DIAS_PRUEBA], dias[-DIAS_PRUEBA:]
    detalle = contrastar(entreno, prueba, replicas)
    sub = por_submodelo(entreno, prueba)
    cal = calibracion(entreno, prueba[:4])
    with db.closing(db.conectar()) as con:
        detalle.to_sql("validacion_detalle", con, index=False, if_exists="replace")
        resumir(detalle).to_sql("validacion_resumen", con, index=False, if_exists="replace")
        sub.to_sql("validacion_submodelos", con, index=False, if_exists="replace")
        cal.to_sql("calibracion", con, index=False, if_exists="replace")
        con.commit()


def preparar() -> None:
    db.crear()
    validar()


if __name__ == "__main__":
    preparar()
    print("Base creada en", db.RUTA)
