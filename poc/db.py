"""Base de datos SQLite de la prueba de concepto.

Tablas que tendría el hospital:
  agenda, servicio, registro, conteos, marcas, dias
Tablas del mundo virtual (solo para la demostración y la validación, el modelo no las lee):
  verdad_registro (lo que va a pasar en los días futuros), verdad_personas, verdad_acompanantes
"""
from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Servicio
from .mundo import generar_mundo

RUTA = Path(__file__).resolve().parent.parent / "datos" / "poc.db"
FIN_HISTORIA = "2026-11-20"
DIAS_HISTORIA = 40
DIAS_FUTUROS = 5


def conectar(ruta: Path = RUTA) -> sqlite3.Connection:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(ruta)


def crear(ruta: Path = RUTA, semilla: int = 2026) -> None:
    historia = list(pd.bdate_range(end=FIN_HISTORIA, periods=DIAS_HISTORIA))
    futuro = list(pd.bdate_range(start=pd.Timestamp(FIN_HISTORIA) + pd.Timedelta(days=1), periods=DIAS_FUTUROS))
    dias = generar_mundo(historia + futuro, semilla)
    n_h = len(historia)
    if ruta.exists():
        ruta.unlink()
    with closing(conectar(ruta)) as con:
        pd.DataFrame({"fecha": [d.fecha for d in dias],
                      "conjunto": ["historia"] * n_h + ["futuro"] * (len(dias) - n_h),
                      "cerrado": [1] * n_h + [0] * (len(dias) - n_h)}).to_sql("dias", con, index=False)
        pd.DataFrame([{"fecha": d.fecha, "puestos_manana": d.servicio.puestos_manana,
                       "puestos_tarde": d.servicio.puestos_tarde, "n_ventanillas": d.servicio.n_ventanillas,
                       "tecnologos": ",".join(d.servicio.tecnologos)} for d in dias]
                     ).to_sql("servicio", con, index=False)
        pd.concat([d.agenda for d in dias]).to_sql("agenda", con, index=False)
        hist, fut = dias[:n_h], dias[n_h:]
        pd.concat([d.registro.assign(fuente="historial") for d in hist]).to_sql("registro", con, index=False)
        pd.concat([d.conteos.assign(fuente="historial") for d in hist]).to_sql("conteos", con, index=False)
        pd.concat([d.marcas.assign(fuente="historial") for d in hist]).to_sql("marcas", con, index=False)
        pd.concat([d.registro for d in fut]).to_sql("verdad_registro", con, index=False)
        pd.concat([d.conteos for d in fut]).to_sql("verdad_conteos", con, index=False)
        pd.concat([d.marcas for d in fut]).to_sql("verdad_marcas", con, index=False)
        pd.concat([pd.DataFrame({"fecha": d.fecha, "minuto": np.arange(len(d.personas)), "personas": d.personas})
                   for d in dias]).to_sql("verdad_personas", con, index=False)
        con.commit()


def asegurar(ruta: Path = RUTA) -> None:
    if not ruta.exists():
        crear(ruta)


def leer(tabla: str, fecha: str | None = None, ruta: Path = RUTA) -> pd.DataFrame:
    with closing(conectar(ruta)) as con:
        if fecha is None:
            return pd.read_sql(f"SELECT * FROM {tabla}", con)
        return pd.read_sql(f"SELECT * FROM {tabla} WHERE fecha = ?", con, params=(fecha,))


def ejecutar(sql: str, params: tuple = (), ruta: Path = RUTA) -> None:
    with closing(conectar(ruta)) as con:
        con.execute(sql, params)
        con.commit()


def escribir(df: pd.DataFrame, tabla: str, ruta: Path = RUTA) -> None:
    with closing(conectar(ruta)) as con:
        df.to_sql(tabla, con, index=False, if_exists="append")
        con.commit()


def servicio(fecha: str, ruta: Path = RUTA) -> Servicio:
    s = leer("servicio", fecha, ruta).iloc[0]
    return Servicio(puestos_manana=int(s["puestos_manana"]), puestos_tarde=int(s["puestos_tarde"]),
                    n_ventanillas=int(s["n_ventanillas"]), tecnologos=tuple(s["tecnologos"].split(",")))


def datos_entrenamiento(n_historia: int | None = None, ruta: Path = RUTA) -> dict:
    """Solo los días cerrados: un día a medias haría creer que faltaron los que aún no llegan.

    n_historia limita cuántos días de historia se usan (para mostrar la calibración en el tiempo);
    los días de la demostración que se hayan cerrado se suman siempre.
    """
    dias = leer("dias", ruta=ruta).query("cerrado == 1")
    hist = dias[dias["conjunto"] == "historia"]["fecha"].sort_values()
    if n_historia is not None:
        hist = hist.iloc[:n_historia]
    usar = set(hist) | set(dias[dias["conjunto"] == "futuro"]["fecha"])
    out = {}
    for t in ["agenda", "registro", "conteos", "marcas"]:
        df = leer(t, ruta=ruta)
        out[t] = df[df["fecha"].isin(usar)].reset_index(drop=True)
    out["registro"]["urgencia"] = out["registro"]["urgencia"].astype(bool)
    return out


def borrar_dia_vivo(fecha: str, ruta: Path = RUTA) -> None:
    with closing(conectar(ruta)) as con:
        for t in ["registro", "conteos", "marcas"]:
            con.execute(f"DELETE FROM {t} WHERE fecha = ?", (fecha,))
        con.execute("UPDATE dias SET cerrado = 0 WHERE fecha = ?", (fecha,))
        con.commit()
