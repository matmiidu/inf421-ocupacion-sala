"""Prueba de las correcciones que el informe propone para los límites de la prueba de concepto.

1. Rango de la hora de llamado y de las atenciones algo estrecho: se busca, con días reservados que
   no se usan para entrenar ni para la validación, el factor que ensancha el rango hasta que acierte
   el 80 % de las veces, y se comprueba en los 10 días no vistos de la validación.
2. En los mismos 60 días de las pruebas de rigor, la herramienta con cada corrección por separado:
   - "funcionaria": el detector revisa a cada funcionaria y el modelo pasa a su velocidad de hoy;
   - "anticipacion": cuando el detector avisa, la anticipación del día se recalcula con quienes ya
     confirmaron en ventanilla;
   - "prioridad": el personal sigue los avisos y llama primero a los inmunodeprimidos cuando la sala
     está llena y a quien viene en ayuno cuando lleva más de 25 min desde su hora;
   - "ayuno": lo mismo, pero solo con quien viene en ayuno.

Uso:  python -m poc.correcciones   (guarda correccion_rango y rigor_correcciones en datos/poc.db)
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import db
from .mundo import generar_mundo
from .preparar import DIAS_PRUEBA, _guardar
from .pronostico import pronosticar
from .rigor import BRAZOS, TIPOS_DIA, DIAS_POR_TIPO, armar_dia, con_herramienta, medir, modelo_de_prueba
from .validacion import entrenar, estado_hasta

FACTORES = np.round(np.arange(1.0, 2.51, 0.1), 2)
RESERVADOS = 8          # días del final del entrenamiento que se apartan para calibrar el ancho
CORRECCIONES = ["funcionaria", "anticipacion", "anticipacion_antes", "prioridad", "ayuno"]


# ------------------------------------------------------------------ 1. ancho del rango
def _muestras(mod, dias, t0: float = 60.0, replicas: int = 100) -> tuple[pd.DataFrame, list]:
    """Hora de llamado pronosticada (mediana, p10, p90) y real, y atenciones simuladas y reales."""
    llamados, atenciones = [], []
    for d in dias:
        est = estado_hasta(d.registro, t0)
        pr = pronosticar(mod, d.agenda, d.servicio, replicas, semilla=5, estado=est)
        r = d.registro.copy()
        r["id"] = np.where(r["llegada"] <= t0, "v" + r["id_visita"].astype(int).astype(str),
                           "a" + r["id_agenda"].fillna(-1).astype(int).astype(str))
        m = pr.por_paciente.merge(r[["id", "llamado1"]], on="id")
        llamados.append(m[(m["llamado1"] >= t0) & (m["llamado1"] < t0 + 90)][["llamado", "llamado_p10", "llamado_p90", "llamado1"]])
        ini = np.concatenate([r["llamado1"], r["llamado2"]]); ini = ini[~np.isnan(ini)]
        for w in (30, 60):
            atenciones.append((np.asarray(pr.atenciones(t0, t0 + w), float), int(((ini >= t0) & (ini < t0 + w)).sum())))
    return pd.concat(llamados, ignore_index=True), atenciones


def _cobertura(llamados: pd.DataFrame, atenciones: list, f: float) -> tuple[float, float, float, float]:
    med = llamados["llamado"]
    lo = med - f * (med - llamados["llamado_p10"]); hi = med + f * (llamados["llamado_p90"] - med)
    cob_ll = float(((llamados["llamado1"] >= lo) & (llamados["llamado1"] <= hi)).mean())
    ancho_ll = float((hi - lo).mean())
    cob_at, ancho_at = [], []
    for a, real in atenciones:
        m, p10, p90 = np.median(a), np.percentile(a, 10), np.percentile(a, 90)
        lo, hi = m - f * (m - p10), m + f * (p90 - m)
        cob_at.append(lo <= real <= hi); ancho_at.append(hi - lo)
    return cob_ll, ancho_ll, float(np.mean(cob_at)), float(np.mean(ancho_at))


def calibrar_rango(semilla: int = 2026) -> pd.DataFrame:
    historia = list(pd.bdate_range(end=db.FIN_HISTORIA, periods=db.DIAS_HISTORIA))
    dias = generar_mundo(historia, semilla + 1)
    entreno, prueba = dias[:-DIAS_PRUEBA], dias[-DIAS_PRUEBA:]
    # el factor se elige con días que no entran ni al entrenamiento de ese modelo ni a la validación
    ll_r, at_r = _muestras(entrenar(entreno[:-RESERVADOS]), entreno[-RESERVADOS:])
    elegido = {}
    for cual, i in (("Hora de llamado", 0), ("Atenciones de la próxima hora", 2)):
        elegido[cual] = next((f for f in FACTORES if _cobertura(ll_r, at_r, f)[i] >= 0.80), FACTORES[-1])
    # y se comprueba con el modelo de siempre (30 días) en los 10 días no vistos
    ll_p, at_p = _muestras(entrenar(entreno), prueba)
    filas = []
    for cual, i in (("Hora de llamado", 0), ("Atenciones de la próxima hora", 2)):
        f = float(elegido[cual])
        c1, a1 = _cobertura(ll_p, at_p, 1.0)[i:i + 2]
        c2, a2 = _cobertura(ll_p, at_p, f)[i:i + 2]
        filas.append({"Pronóstico": cual, "Factor elegido con los días reservados": f,
                      "Cobertura en días reservados": _cobertura(ll_r, at_r, f)[i],
                      "Cobertura antes": c1, "Cobertura después": c2, "Ancho antes": a1, "Ancho después": a2})
    return pd.DataFrame(filas)


# ------------------------------------------------------------------ 2. correcciones en el rigor
def _probar(args) -> pd.DataFrame:
    tipo, j, modelo, cual = args
    agenda, turno, m, semilla, tope = armar_dia(tipo, j)
    corr = frozenset() if cual == "ninguna" else frozenset({cual})
    dia, serv, anun, extra = con_herramienta(modelo, agenda, turno, m, semilla, tope, modo_defecto=True,
                                             correcciones=corr)
    fila, _, _ = medir(dia, serv, anun, m.umbral_colapso)
    fila.update({"tipo": tipo.clave, "dia": j, "correccion": cual, "detecto": extra["detecto"],
                 "hora_deteccion": extra["hora_deteccion"], "motivos": extra["motivos"]})
    return pd.DataFrame([fila])


def correr_correcciones(trabajadores: int | None = None) -> pd.DataFrame:
    modelo = modelo_de_prueba()
    tareas = [(t, j, modelo, c) for c in ["ninguna", *CORRECCIONES] for t in TIPOS_DIA for j in range(DIAS_POR_TIPO)]
    trabajadores = trabajadores or max(1, (os.cpu_count() or 2) - 2)
    with ProcessPoolExecutor(trabajadores) as ex:
        res = list(ex.map(_probar, tareas))
    return pd.concat(res, ignore_index=True)


def agregar(cual: str) -> None:
    """Corre una corrección más y la suma a la tabla guardada, sin repetir las otras."""
    modelo = modelo_de_prueba()
    tareas = [(t, j, modelo, cual) for t in TIPOS_DIA for j in range(DIAS_POR_TIPO)]
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 2)) as ex:
        nuevo = pd.concat(list(ex.map(_probar, tareas)), ignore_index=True)
    viejo = db.leer("rigor_correcciones")
    _guardar({"rigor_correcciones": pd.concat([viejo[viejo["correccion"] != cual], nuevo], ignore_index=True)})


if __name__ == "__main__":
    t = time.time()
    rango = calibrar_rango()
    pd.set_option("display.width", 220)
    print(rango.round(3).to_string(index=False), f"\n({time.time() - t:.0f} s)")
    _guardar({"correccion_rango": rango})
    corr = correr_correcciones()
    _guardar({"rigor_correcciones": corr})
    print(f"correcciones listas ({time.time() - t:.0f} s)")
