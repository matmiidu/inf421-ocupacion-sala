"""Cuántas personas necesita el flujo en cada franja: recepción y funcionarias en los puestos.

Es la respuesta a la causa "dotación de personal ajustada sin respaldo de datos" del
informe 2 y a la idea del profesor de que el hospital reaccione antes de que la sala colapse.

Para cada franja se busca la menor cantidad de personas con la que 9 de cada 10 pacientes que
llegan en esa franja esperan menos que la meta:

- recepción: hasta que lo llaman a la ventanilla (meta por defecto: 8 minutos);
- puestos: desde que confirma en ventanilla (o desde la hora de su cita, si llegó antes) hasta
  que lo llaman al puesto (meta: 7 minutos).

Las franjas se deciden en orden: lo que se decide para las 9:00 cambia la fila que hereda la
franja de las 9:30. Cada candidato se prueba con las mismas réplicas del día (los mismos
pacientes virtuales), para que la comparación sea justa y rápida.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import (DURACION_FRANJA, ESPERA_VENTANILLA_ACEPTABLE, N_FRANJAS, PUESTOS_MAX, Servicio,
                     etiqueta_franja)
from .des import personas_en_sala, simular
from .pronostico import Estado, _filtrar, completar, muestrear_dia
from .submodelos import Modelo

VENTANILLAS_MAX = 3
ESPERA_PUESTO_ACEPTABLE = 7


@dataclass
class Dotacion:
    tabla: pd.DataFrame           # una fila por franja
    puestos: list[int]            # plan recomendado (17 valores)
    ventanillas: list[int]
    desde: int                    # primera franja evaluada
    sala_max: float | None = None  # límite de personas en la sala que se pidió cumplir (umbral de colapso)


def _p90(x: np.ndarray) -> float:
    x = x[~np.isnan(x)]
    return float(np.percentile(x, 90)) if len(x) else 0.0


def dotacion_necesaria(modelo: Modelo, agenda: pd.DataFrame, servicio: Servicio, estado: Estado | None = None,
                       espera_ventanilla: float = ESPERA_VENTANILLA_ACEPTABLE,
                       espera_puesto: float = ESPERA_PUESTO_ACEPTABLE,
                       replicas: int = 16, semilla: int = 0, horizonte: int | None = None,
                       tope_puestos: int = PUESTOS_MAX, sala_max: float | None = None) -> Dotacion:
    """horizonte: cuántas franjas mirar desde ahora (None = hasta el final del día).
    tope_puestos: cuántas funcionarias hay en el turno para los puestos (no se recomienda más).
    sala_max: si se da, los puestos también deben lograr que en 9 de cada 10 réplicas la sala no
    pase de esas personas (pacientes y acompañantes). Sin esto, la recomendación puede ahorrar
    personal a costa de llenar la sala: lo descubrió la prueba de rigor."""
    rng = np.random.default_rng(semilla)
    t0 = estado.t0 if estado else 0.0
    k0 = min(int(t0 // DURACION_FRANJA), N_FRANJAS - 1)
    k1 = N_FRANJAS if horizonte is None else min(N_FRANJAS, k0 + horizonte)
    factores = modelo.despacho.factores(servicio)
    dias = []
    for _ in range(replicas):
        pac, acomp, conocidos, _ = muestrear_dia(modelo, agenda, servicio, rng, estado)
        dias.append((pac, conocidos, acomp))
    puestos = list(servicio.puestos_por_franja())
    ventanillas = list(servicio.ventanillas_por_franja())
    actual_p, actual_v = list(puestos), list(ventanillas)

    def correr(k: int, plan_p: list[int], plan_v: list[int]):
        """Esperas de los que llegan en la franja k, juntando todas las réplicas."""
        ev, ep, sala, lleg = [], [], [], 0
        a, b = k * DURACION_FRANJA, (k + 1) * DURACION_FRANJA
        for pac, conocidos, acomp in dias:
            # Los que llegan después de la franja siguiente no cambian la espera de esta franja.
            sel = pac.llegada < b + DURACION_FRANJA
            p = _filtrar(pac, sel)
            rec = simular(p, plan_p, plan_v, factores)
            rec = completar(rec, {c: v[sel] for c, v in conocidos.items()})
            aqui = (p.llegada >= max(a, t0)) & (p.llegada < b)
            lleg += int(aqui.sum())
            ev.append(rec.llamado_v[aqui] - p.llegada[aqui])
            # quien llegó antes de su hora espera su turno por regla, no por falta de personal:
            # su espera en el puesto se cuenta desde su hora
            desde = rec.confirmacion[aqui]
            if p.hora_cita is not None:
                c = p.hora_cita[aqui]
                desde = np.where(np.isnan(c) | p.urgencia[aqui], desde, np.fmax(desde, c))
            ep.append(rec.llamado1[aqui] - desde)
            if sala_max is not None:
                sala.append(personas_en_sala(p, rec, acomp[sel])[int(max(a, t0)):b].max(initial=0.0))
        p90_sala = float(np.percentile(sala, 90)) if sala else 0.0
        return _p90(np.concatenate(ev)), _p90(np.concatenate(ep)), lleg / len(dias), p90_sala

    def minimo(k: int, que: str, tope: int, meta: float) -> tuple[int, tuple]:
        """Menor cantidad que cumple la meta en la franja k (búsqueda binaria, se asume monótona)."""
        lo, hi = 1, tope
        cache = {}

        def prueba(n: int):
            if n not in cache:
                pp, vv = list(puestos), list(ventanillas)
                if que == "v":
                    vv[k:] = [n] * (N_FRANJAS - k)
                else:
                    pp[k:] = [n] * (N_FRANJAS - k)
                cache[n] = correr(k, pp, vv)
            return cache[n]

        indice = 0 if que == "v" else 1

        def cumple(n: int) -> bool:
            x = prueba(n)
            return x[indice] <= meta and (que == "v" or sala_max is None or x[3] <= sala_max)

        if not cumple(hi):
            return hi, prueba(hi)
        while lo < hi:
            mid = (lo + hi) // 2
            if cumple(mid):
                hi = mid
            else:
                lo = mid + 1
        return lo, prueba(lo)

    minimos = {}
    for k in range(k0, k1):
        nv, _ = minimo(k, "v", VENTANILLAS_MAX, espera_ventanilla)
        ventanillas[k:] = [nv] * (N_FRANJAS - k)
        npu, _ = minimo(k, "p", min(tope_puestos, PUESTOS_MAX), espera_puesto)
        puestos[k:] = [npu] * (N_FRANJAS - k)
        minimos[k] = (nv, npu)

    # Nadie cambia de puesto cada media hora: se pide lo que necesita esta franja o la siguiente
    # (así la persona ya está cuando sube la demanda) y no se baja por una sola franja.
    for k in range(k0, k1):
        sig = minimos.get(k + 1, minimos[k])
        ventanillas[k] = max(minimos[k][0], sig[0])
        puestos[k] = max(minimos[k][1], sig[1])
    for k in range(k0 + 1, k1 - 1):
        for plan in (puestos, ventanillas):
            if plan[k] < plan[k - 1] and plan[k + 1] >= plan[k - 1]:
                plan[k] = plan[k - 1]
    if k1 < N_FRANJAS:
        puestos[k1:] = actual_p[k1:]
        ventanillas[k1:] = actual_v[k1:]

    filas = []
    for k in range(k0, k1):
        con_actual = correr(k, actual_p, actual_v)
        ev, ep, lleg, sala_rec = correr(k, puestos, ventanillas)
        filas.append({
            "k": k, "Franja": etiqueta_franja(k), "Llegarán (aprox.)": lleg,
            "Recepción planificada": actual_v[k], "Recepción necesaria": ventanillas[k],
            "Puestos planificados": actual_p[k], "Puestos necesarios": puestos[k],
            "Espera ventanilla con lo planificado (P90)": con_actual[0],
            "Espera puesto con lo planificado (P90)": con_actual[1],
            "Espera ventanilla con lo recomendado (P90)": ev,
            "Espera puesto con lo recomendado (P90)": ep,
            "Alcanza la meta": ev <= espera_ventanilla + 0.5 and ep <= espera_puesto + 0.5,
            # personas en el momento más lleno de la franja que no se superan en 9 de cada 10 réplicas
            "Sala P90 con lo planificado": con_actual[3] if sala_max is not None else np.nan,
            "Sala P90 con lo recomendado": sala_rec if sala_max is not None else np.nan,
        })
    return Dotacion(pd.DataFrame(filas), puestos, ventanillas, k0, sala_max)
