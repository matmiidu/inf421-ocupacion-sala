"""Modelo general: junta los tres submodelos y pronostica el día por Monte Carlo.

Para cada réplica se sortea qué pacientes agendados llegan y a qué hora (submodelo 1),
cuánto se demora cada uno en el puesto (submodelo 2) y cuántos acompañantes trae (submodelo 3).
Esa réplica pasa por la cañería (des.py) y da las personas en la sala minuto a minuto. Con
cientos de réplicas sale la banda de lo esperable y la probabilidad de colapso de cada franja.

El pronóstico puede hacerse antes de que empiece el día (solo con la agenda) o durante el día,
condicionado a lo que ya se registró hasta el minuto t0.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import (DURACION_FRANJA, ESPERA_CURVA_MIN, GRUPOS, HORIZONTE_MIN, N_FRANJAS, TIPOS, Servicio,
                     etiqueta_franja)
from .des import Pacientes, Recorrido, pacientes_en_sala, personas_en_sala, simular
from .submodelos import Modelo


@dataclass
class Estado:
    """Lo registrado en el día hasta el minuto t0 (una fila por visita, formato del registro)."""
    t0: float
    registro: pd.DataFrame


CAMPOS = ["llamado1", "fin1", "llamado2", "fin2"]


def _fijos(fijos: pd.DataFrame, t0: float, md, rng: np.random.Generator):
    """Traduce lo registrado hasta t0 en la condición inicial del motor de colas."""
    n = len(fijos)
    curva = (fijos["tipo"] == "Curva de glucosa").to_numpy()
    ll1, f1, ll2, f2 = (fijos[c].to_numpy(float) for c in CAMPOS)
    conf = fijos["confirmacion"].to_numpy(float)
    tipos = fijos["tipo"].to_numpy()
    box1 = md.duraciones(tipos, rng); box2 = np.where(curva, md.duraciones(tipos, rng), 0)
    entrada = np.full(n, float(t0)); etapa = np.zeros(n, int); orden = fijos["llegada"].to_numpy(float).copy()

    hecho = np.where(curva, ~np.isnan(f2), ~np.isnan(f1))
    en_box2 = curva & ~np.isnan(ll2) & np.isnan(f2)
    espera2 = curva & ~np.isnan(f1) & np.isnan(ll2)
    en_box1 = ~np.isnan(ll1) & np.isnan(f1)
    espera_box = ~np.isnan(conf) & np.isnan(ll1)

    etapa[espera_box] = 1; orden[espera_box] = conf[espera_box]
    etapa[espera2] = 2; entrada[espera2] = np.maximum(f1[espera2] + ESPERA_CURVA_MIN, t0)
    orden[espera2] = entrada[espera2]
    etapa[en_box1] = 3; orden[en_box1] = ll1[en_box1]
    box1[en_box1] = np.maximum(box1[en_box1] - (t0 - ll1[en_box1]), 0.3)    # lo que le queda
    etapa[en_box2] = 4; orden[en_box2] = ll2[en_box2]
    box2[en_box2] = np.maximum(box2[en_box2] - (t0 - ll2[en_box2]), 0.3)
    entrada[hecho] = np.nan
    conocidos = {"llamado1": ll1, "fin1": f1, "llamado2": ll2, "fin2": f2}
    return entrada, etapa, orden, box1, box2, conocidos


def muestrear_dia(modelo: Modelo, agenda: pd.DataFrame, servicio: Servicio,
                  rng: np.random.Generator, estado: Estado | None = None):
    """Una réplica del día. Devuelve los pacientes para el motor, sus acompañantes y los tiempos
    ya conocidos (que reemplazan a los simulados)."""
    ml, md, mo = modelo.llegadas, modelo.despacho, modelo.ocupacion
    t0 = estado.t0 if estado else 0.0
    ag = agenda
    fijos = pd.DataFrame(columns=["grupo", "tipo", "urgencia", "llegada", "confirmacion"] + CAMPOS)
    if estado is not None and len(estado.registro):
        fijos = estado.registro[estado.registro["llegada"] <= t0]
        ya = set(fijos["id_agenda"].dropna().astype(int))
        ag = agenda[~agenda["id_agenda"].isin(ya)]

    grupos = ag["grupo"].to_numpy(); tipos = ag["tipo"].to_numpy()
    hora = ag["hora_agendada"].to_numpy(float)
    p = np.array([ml.asistencia[g] for g in grupos])
    llegada = np.empty(len(hora))
    if t0 <= 0:
        for g in GRUPOS:
            sel = grupos == g
            llegada[sel] = hora[sel] + ml.adelanto(g, sel.sum(), rng)
    else:
        # Quien no ha llegado a las t0: o llega después (con la parte de su distribución de
        # llegada posterior a t0) o no viene. La probabilidad de que venga se corrige por eso.
        pozo = {g: ml.adelanto(g, 1500, rng) for g in GRUPOS}
        for i in range(len(hora)):
            muestra = pozo[grupos[i]]
            cond = muestra[hora[i] + muestra >= t0]
            f = len(cond) / len(muestra)
            p[i] = p[i] * f / (p[i] * f + 1 - p[i]) if f > 0 else 0.0
            llegada[i] = hora[i] + (rng.choice(cond) if len(cond) else 0.0)
    asiste = rng.random(len(hora)) < p
    grupos, tipos, llegada = grupos[asiste], tipos[asiste], np.clip(llegada[asiste], max(t0, 0), None)

    ug, ul = [], []
    for k in range(N_FRANJAS):
        a, b = max(k * DURACION_FRANJA, t0), (k + 1) * DURACION_FRANJA
        if b <= a:
            continue
        n = rng.poisson(ml.urgencias_franja[k] * (b - a) / DURACION_FRANJA)
        ul += list(rng.uniform(a, b, n))
        ug += list(rng.choice(GRUPOS, n, p=[ml.mezcla_urgencias[g] for g in GRUPOS]))
    n_nuevos = len(llegada) + len(ug)
    t_nuevos = np.concatenate([tipos, np.array(["Sangre"] * len(ug), dtype=object)])
    l_nuevos = np.concatenate([llegada, np.array(ul, float)])
    c_nuevos = t_nuevos == "Curva de glucosa"

    ent_f, eta_f, ord_f, b1_f, b2_f, con_f = _fijos(fijos, t0, md, rng)
    grupos_all = np.concatenate([fijos["grupo"].to_numpy(), grupos, np.array(ug, dtype=object)])
    tipos_all = np.concatenate([fijos["tipo"].to_numpy(), t_nuevos])
    curva = tipos_all == "Curva de glucosa"
    vm = servicio.ventanilla_media
    n = len(tipos_all)
    pac = Pacientes(
        llegada=np.concatenate([fijos["llegada"].to_numpy(float), l_nuevos]),
        curva=curva,
        urgencia=np.concatenate([fijos["urgencia"].to_numpy(bool), np.zeros(len(llegada), bool),
                                 np.ones(len(ug), bool)]),
        ventanilla=rng.triangular(0.5 * vm, vm, 1.8 * vm, n),
        box1=np.concatenate([b1_f, md.duraciones(t_nuevos, rng)]),
        box2=np.concatenate([b2_f, np.where(c_nuevos, md.duraciones(t_nuevos, rng), 0)]),
        entrada=np.concatenate([ent_f, l_nuevos]),
        etapa=np.concatenate([eta_f, np.zeros(n_nuevos, int)]),
        orden=np.concatenate([ord_f, l_nuevos]))
    conocidos = {c: np.concatenate([con_f[c], np.full(n_nuevos, np.nan)]) for c in CAMPOS}
    acomp = rng.poisson(mo.medias(grupos_all, tipos_all))
    return pac, acomp, conocidos


def completar(rec: Recorrido, conocidos: dict) -> Recorrido:
    for c in CAMPOS:
        k = conocidos[c]
        setattr(rec, c, np.where(np.isnan(k), getattr(rec, c), k))
    return rec


@dataclass
class Pronostico:
    personas: np.ndarray        # réplicas x minutos
    pacientes: np.ndarray       # réplicas x minutos (solo pacientes esperando)
    esperas: np.ndarray         # réplicas x franjas: espera media hasta el puesto de quienes llegan
    llegadas: np.ndarray        # réplicas x franjas
    tabla: pd.DataFrame
    umbral: float
    t0: float

    @property
    def banda(self) -> dict:
        q = np.percentile(self.personas, [10, 50, 90], axis=0)
        return {"p10": q[0], "p50": q[1], "p90": q[2]}

    @property
    def franja_pico(self) -> int:
        return int(self.tabla["Personas máx. (mediana)"].to_numpy().argmax())


def pronosticar(modelo: Modelo, agenda: pd.DataFrame, servicio: Servicio, replicas: int = 200,
                semilla: int = 0, estado: Estado | None = None) -> Pronostico:
    rng = np.random.default_rng(semilla)
    puestos = servicio.puestos_por_franja()
    P = np.empty((replicas, HORIZONTE_MIN)); Q = np.empty((replicas, HORIZONTE_MIN))
    E = np.full((replicas, N_FRANJAS), np.nan); L = np.zeros((replicas, N_FRANJAS))
    for r in range(replicas):
        pac, acomp, conocidos = muestrear_dia(modelo, agenda, servicio, rng, estado)
        rec = completar(simular(pac, puestos, servicio.n_ventanillas), conocidos)
        P[r] = personas_en_sala(pac, rec, acomp)
        Q[r] = pacientes_en_sala(pac, rec)
        k = np.clip((pac.llegada // DURACION_FRANJA).astype(int), 0, N_FRANJAS - 1)
        espera = rec.llamado1 - pac.llegada
        for j in range(N_FRANJAS):
            sel = k == j
            L[r, j] = sel.sum()
            if sel.any():
                E[r, j] = espera[sel].mean()

    bloques = P[:, : N_FRANJAS * DURACION_FRANJA].reshape(replicas, N_FRANJAS, DURACION_FRANJA).max(axis=2)
    u = modelo.ocupacion.umbral
    prob = (bloques > u).mean(axis=0)
    k_ag = np.clip((agenda["hora_agendada"] // DURACION_FRANJA).astype(int), 0, N_FRANJAS - 1)
    agendados = np.bincount(k_ag, minlength=N_FRANJAS)
    mezcla = agenda["tipo"].value_counts(normalize=True).to_dict() if len(agenda) else {t: 1 / 3 for t in TIPOS}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # franjas sin llegadas en ninguna réplica
        espera_media = np.nanmean(E, axis=0)
    tabla = pd.DataFrame({
        "Franja": [etiqueta_franja(k) for k in range(N_FRANJAS)],
        "Agendados": agendados,
        "Llegadas esperadas": L.mean(axis=0).round(1),
        "Puestos": puestos,
        "Capacidad de despacho (pac/h)": modelo.despacho.capacidad_hora(puestos, mezcla).round(0),
        "Espera esperada (min)": np.round(espera_media, 1),
        "Personas máx. (mediana)": np.median(bloques, axis=0).round(0),
        "Personas máx. (P90)": np.percentile(bloques, 90, axis=0).round(0),
        "Prob. de colapso": prob.round(2),
    })
    tabla["Estado"] = np.select([prob >= 0.5, prob >= 0.2], ["Colapso probable", "Riesgo"], "Normal")
    return Pronostico(P, Q, E, L, tabla, u, estado.t0 if estado else 0.0)
