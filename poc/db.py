"""Base de datos SQLite de la prueba de concepto.

Tablas que tendría el hospital:
  agenda, servicio, registro, conteos, marcas, dias
Tablas del mundo virtual (solo para la demostración y la validación, el modelo no las lee):
  verdad_pacientes (quién llegará en los días de la demostración y sus tiempos verdaderos),
  verdad_original (copia para reiniciar el día), verdad_personas (personas en la sala)
"""
from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import replace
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
                       "funcionarias": ",".join(d.servicio.funcionarias)} for d in dias]
                     ).to_sql("servicio", con, index=False)
        pd.concat([d.agenda for d in dias]).to_sql("agenda", con, index=False)
        hist, fut = dias[:n_h], dias[n_h:]
        pd.concat([d.registro.assign(fuente="historial") for d in hist]).to_sql("registro", con, index=False)
        pd.concat([d.conteos.assign(fuente="historial") for d in hist]).to_sql("conteos", con, index=False)
        pd.concat([d.marcas.assign(fuente="historial") for d in hist]).to_sql("marcas", con, index=False)
        # Días de la demostración: quién va a llegar y sus tiempos verdaderos. El panel los hace
        # avanzar con la dotación que tenga el día, así que responden a lo que haga el personal.
        verdad = pd.concat([d.registro[["fecha", "id_visita", "id_agenda", "hora_agendada", "grupo", "tipo", "programa",
                                        "urgencia", "llegada"]].merge(d.verdad, on=["fecha", "id_visita"]) for d in fut])
        verdad.to_sql("verdad_pacientes", con, index=False)
        verdad.to_sql("verdad_original", con, index=False)
        pd.concat([pd.DataFrame({"fecha": d.fecha, "minuto": np.arange(len(d.personas)), "personas": d.personas})
                   for d in dias]).to_sql("verdad_personas", con, index=False)
        con.commit()


def asegurar(ruta: Path = RUTA) -> None:
    if not ruta.exists():
        crear(ruta)
    with closing(conectar(ruta)) as con:
        # excluido = 1: la jefatura decidió que el día no cuente para lo que aprende el modelo
        if "excluido" not in [c[1] for c in con.execute("PRAGMA table_info(dias)")]:
            con.execute("ALTER TABLE dias ADD COLUMN excluido INTEGER DEFAULT 0")
            con.commit()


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
    """El turno del día y, si la jefatura cambió la dotación durante el día, su plan por franja."""
    s = leer("servicio", fecha, ruta).iloc[0]
    base = Servicio(puestos_manana=int(s["puestos_manana"]), puestos_tarde=int(s["puestos_tarde"]),
                    n_ventanillas=int(s["n_ventanillas"]), funcionarias=tuple(s["funcionarias"].split(",")))
    plan = leer_plan(fecha, ruta)
    if plan is None:
        return base
    return replace(base, plan_puestos=tuple(plan["puestos"]), plan_ventanillas=tuple(plan["ventanillas"]))


def leer_plan(fecha: str, ruta: Path = RUTA) -> pd.DataFrame | None:
    with closing(conectar(ruta)) as con:
        con.execute("CREATE TABLE IF NOT EXISTS plan_dia (fecha TEXT, franja INTEGER, puestos INTEGER, ventanillas INTEGER)")
        plan = pd.read_sql("SELECT * FROM plan_dia WHERE fecha = ? ORDER BY franja", con, params=(fecha,))
    return plan if len(plan) else None


def guardar_plan(fecha: str, puestos: list[int], ventanillas: list[int], ruta: Path = RUTA) -> None:
    """La jefatura cambia la dotación (por ejemplo, al aplicar una recomendación del panel)."""
    with closing(conectar(ruta)) as con:
        con.execute("CREATE TABLE IF NOT EXISTS plan_dia (fecha TEXT, franja INTEGER, puestos INTEGER, ventanillas INTEGER)")
        con.execute("DELETE FROM plan_dia WHERE fecha = ?", (fecha,))
        con.executemany("INSERT INTO plan_dia VALUES (?, ?, ?, ?)",
                        [(fecha, k, int(p), int(v)) for k, (p, v) in enumerate(zip(puestos, ventanillas))])
        con.commit()


def datos_entrenamiento(n_historia: int | None = None, ruta: Path = RUTA) -> dict:
    """Solo los días cerrados: un día a medias haría creer que faltaron los que aún no llegan.

    n_historia limita cuántos días de historia se usan (para mostrar la calibración en el tiempo);
    los días de la demostración y los días reales (pestaña Ventanilla) que se hayan cerrado se
    suman siempre.
    """
    dias = dias_que_cuentan(ruta)
    hist = dias[dias["conjunto"] == "historia"]["fecha"].sort_values()
    if n_historia is not None:
        hist = hist.iloc[:n_historia]
    usar = set(hist) | set(dias[dias["conjunto"].isin(["futuro", "real"])]["fecha"])
    out = {}
    for t in ["agenda", "registro", "conteos", "marcas"]:
        df = leer(t, ruta=ruta)
        out[t] = df[df["fecha"].isin(usar)].reset_index(drop=True)
    out["registro"]["urgencia"] = out["registro"]["urgencia"].astype(bool)
    return out


def dias_que_cuentan(ruta: Path = RUTA) -> pd.DataFrame:
    """Días cerrados que la jefatura no sacó del aprendizaje en el historial."""
    dias = leer("dias", ruta=ruta)
    excluido = dias["excluido"].fillna(0) if "excluido" in dias else 0
    return dias[(dias["cerrado"] == 1) & (excluido == 0)]


def marcar_excluido(fecha: str, excluido: bool, ruta: Path = RUTA) -> None:
    ejecutar("UPDATE dias SET excluido = ? WHERE fecha = ?", (int(excluido), fecha), ruta)


def historial(ruta: Path = RUTA) -> pd.DataFrame:
    """Un renglón por día: citas cargadas, pacientes registrados y si cuenta para el modelo."""
    with closing(conectar(ruta)) as con:
        return pd.read_sql("""
            SELECT d.fecha, d.conjunto, d.cerrado, COALESCE(d.excluido, 0) AS excluido,
                   (SELECT COUNT(*) FROM agenda a WHERE a.fecha = d.fecha) AS citas,
                   (SELECT COUNT(*) FROM registro r WHERE r.fecha = d.fecha) AS pacientes,
                   (SELECT COUNT(*) FROM registro r WHERE r.fecha = d.fecha AND r.urgencia = 1) AS urgencias
            FROM dias d ORDER BY d.fecha DESC""", con)


def borrar_dia_vivo(fecha: str, ruta: Path = RUTA) -> None:
    with closing(conectar(ruta)) as con:
        con.execute("CREATE TABLE IF NOT EXISTS plan_dia (fecha TEXT, franja INTEGER, puestos INTEGER, ventanillas INTEGER)")
        for t in ["registro", "conteos", "marcas", "plan_dia"]:
            con.execute(f"DELETE FROM {t} WHERE fecha = ?", (fecha,))
        con.execute("UPDATE dias SET cerrado = 0 WHERE fecha = ?", (fecha,))
        con.commit()
