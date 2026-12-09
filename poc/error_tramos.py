"""Error del pronóstico frente a no tener modelo, separado por tramo del día y por tipo de día.

Es la misma comparación de la tabla "Error del pronóstico frente a no tener modelo" (validacion_metricas),
con las mismas referencias sin modelo, pero:
- En la hora peak: la sala se llena de 8:00 a 10:30 (antes de las 10:30 colapsó en 28 de los 40 días
  de registro). Se separa el error de ese tramo del error del resto del día, porque las horas
  tranquilas de la tarde, con la sala casi vacía, bajan el error promedio de todo el día.
- En las pruebas de rigor: cada tipo de día (agenda recargada, brote, accidente, demanda doble...) se
  pronostica con el mismo modelo calibrado, que nunca vio esos días, y se compara con lo que se sabría sin
  modelo. Así se ve si en un día muy cargado el modelo sigue siendo mejor que no tener modelo.

Uso:  python -m poc.error_tramos   (guarda validacion_peak y rigor_error_ref en datos/poc.db)
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import db
from .config import JORNADA_MIN
from .mundo import DiaVirtual, generar_mundo
from .pronostico import pronosticar
from .rigor import DIAS_ESTRES, DIAS_POR_TIPO, NIVELES_ESTRES, TIPOS_DIA, armar_dia, tipo_estres, vivir
from .submodelos import Modelo
from .validacion import entrenar, estado_hasta, metricas_error

PEAK = (0, 150)                        # 8:00 a 10:30, en minutos desde las 8:00
LLAMADO_PEAK = [60.0]                  # 9:00, como en la tabla del informe (llamados de 9:00 a 10:30)
LLAMADO_FUERA = [180.0, 300.0, 390.0]  # 11:00, 13:00 y 14:30 (llamados de los 90 minutos siguientes)
VENTANA = 90.0
CITA = "Sin modelo: hora de la cita"
PROMEDIO = "Sin modelo: días anteriores"
LLAMADO = "Hora de llamado (min)"
SALA = "Personas en la sala"


def errores_llamado(modelos: dict, d: DiaVirtual, t0: float, replicas: int = 100) -> dict:
    """Pronóstico a las t0 de la hora de llamado de quienes llaman entre t0 y t0 + 90 min.
    Referencia sin modelo: la hora de la cita (a una urgencia, la hora en que llegó)."""
    est = estado_hasta(d.registro, t0)
    r = d.registro.copy()
    r["id"] = np.where(r["llegada"] <= t0, "v" + r["id_visita"].astype(int).astype(str),
                       "a" + r["id_agenda"].fillna(-1).astype(int).astype(str))
    r = r[["id", "llamado1", "id_agenda", "llegada"]].rename(columns={"id_agenda": "cita_real", "llegada": "llegada_real"})
    citas = d.agenda.set_index("id_agenda")["hora_agendada"]
    out = {}
    for nombre, mod in modelos.items():
        pr = pronosticar(mod, d.agenda, d.servicio, replicas, semilla=5, estado=est)
        m = pr.por_paciente.merge(r, on="id")
        m = m[(m["llamado1"] >= t0) & (m["llamado1"] < t0 + VENTANA)]
        out[nombre] = (m["llamado"] - m["llamado1"]).to_numpy(float)
        if CITA not in out:
            hora = m["cita_real"].map(citas).fillna(m["llegada_real"])
            out[CITA] = (hora - m["llamado1"]).to_numpy(float)
    return out


def errores_sala(modelos: dict, d: DiaVirtual, promedio: np.ndarray, replicas: int = 50) -> dict:
    """Personas en la sala pronosticadas antes de abrir, minuto a minuto (error de cada minuto).
    Referencia sin modelo: el promedio de los días anteriores a esa misma hora."""
    real = d.personas[:JORNADA_MIN]
    out = {n: pronosticar(m, d.agenda, d.servicio, replicas, semilla=7).banda["p50"][:JORNADA_MIN] - real
           for n, m in modelos.items()}
    out[PROMEDIO] = promedio - real
    return out


def _filas(pronostico: str, errores: dict, **extra) -> list[dict]:
    return [{**extra, "Pronóstico": pronostico, "Modelo": k, **metricas_error(np.concatenate(v))}
            for k, v in errores.items()]


# ------------------------------------------------------------------ hora peak
def en_hora_peak(entreno: list[DiaVirtual], prueba: list[DiaVirtual]) -> pd.DataFrame:
    modelos = {"Solo supuestos": Modelo.solo_prior(), "Calibrado": entrenar(entreno)}
    promedio = np.mean([d.personas[:JORNADA_MIN] for d in entreno], axis=0)
    claves = [*modelos, CITA]
    ll = {"peak": {k: [] for k in claves}, "fuera": {k: [] for k in claves}}
    sala = {"peak": {k: [] for k in [*modelos, PROMEDIO]}, "fuera": {k: [] for k in [*modelos, PROMEDIO]}}
    for d in prueba:
        for tramo, momentos in (("peak", LLAMADO_PEAK), ("fuera", LLAMADO_FUERA)):
            for t0 in momentos:
                for k, v in errores_llamado(modelos, d, t0).items():
                    ll[tramo][k].append(v)
        for k, v in errores_sala(modelos, d, promedio).items():
            sala["peak"][k].append(v[PEAK[0]:PEAK[1]])
            sala["fuera"][k].append(v[PEAK[1]:])
    filas = []
    filas += _filas(LLAMADO, ll["peak"], Tramo="Hora peak: llamados de 9:00 a 10:30, pronosticados a las 9:00")
    filas += _filas(LLAMADO, ll["fuera"], Tramo="Resto del día: llamados de 11:00 a 16:00, pronosticados 90 min antes")
    filas += _filas(SALA, sala["peak"], Tramo="Hora peak: de 8:00 a 10:30, pronosticada antes de abrir")
    filas += _filas(SALA, sala["fuera"], Tramo="Resto del día: de 10:30 a 16:30, pronosticada antes de abrir")
    return pd.DataFrame(filas)


# ------------------------------------------------------------------ pruebas de rigor
def _un_dia_rigor(args) -> list[dict]:
    tipo, j, modelo, promedio = args
    agenda, turno, m, semilla, _ = armar_dia(tipo, j)
    d = vivir(agenda, turno, m, semilla)          # el día sin la herramienta: el turno de siempre
    mods = {"Calibrado": modelo}
    filas = []
    for k, v in errores_llamado(mods, d, LLAMADO_PEAK[0]).items():
        filas.append({"tipo": tipo.clave, "dia": j, "Pronóstico": LLAMADO, "Modelo": k, "errores": v})
    for k, v in errores_sala(mods, d, promedio).items():
        filas.append({"tipo": tipo.clave, "dia": j, "Pronóstico": SALA, "Modelo": k, "errores": v})
    return filas


def en_rigor(entreno: list[DiaVirtual], trabajadores: int | None = None) -> pd.DataFrame:
    modelo = entrenar(entreno)
    promedio = np.mean([d.personas[:JORNADA_MIN] for d in entreno], axis=0)
    tareas = [(t, j, modelo, promedio) for t in TIPOS_DIA for j in range(DIAS_POR_TIPO)]
    tareas += [(tipo_estres(f), j, modelo, promedio) for f in NIVELES_ESTRES for j in range(DIAS_ESTRES)]
    trabajadores = trabajadores or max(1, min(len(tareas), (os.cpu_count() or 2) - 2))
    with ProcessPoolExecutor(trabajadores) as ex:
        res = [f for x in ex.map(_un_dia_rigor, tareas) for f in x]
    t = pd.DataFrame(res)
    filas = []
    for (tipo, pron, mod), g in t.groupby(["tipo", "Pronóstico", "Modelo"], sort=False):
        filas.append({"tipo": tipo, "Pronóstico": pron, "Modelo": mod, "Días": len(g),
                      **metricas_error(np.concatenate(g["errores"].tolist()))})
    return pd.DataFrame(filas)


def calcular(semilla: int = 2026) -> dict[str, pd.DataFrame]:
    """Los mismos 30 días de calibración y 10 de prueba de la validación del informe."""
    from .preparar import DIAS_PRUEBA
    historia = list(pd.bdate_range(end=db.FIN_HISTORIA, periods=db.DIAS_HISTORIA))
    dias = generar_mundo(historia, semilla + 1)
    entreno, prueba = dias[:-DIAS_PRUEBA], dias[-DIAS_PRUEBA:]
    return {"validacion_peak": en_hora_peak(entreno, prueba), "rigor_error_ref": en_rigor(entreno)}


if __name__ == "__main__":
    t = time.time()
    tablas = calcular()
    with db.closing(db.conectar()) as con:
        for nombre, df in tablas.items():
            df.to_sql(nombre, con, index=False, if_exists="replace")
        con.commit()
    print(f"error por tramo y por tipo de día listo ({time.time() - t:.0f} s)")
