"""Simulador de escenarios y experimentación (etapas 2 y 4 del marco metodológico, OE2 y OE4).

Escenario base (Tabla 4 del marco metodológico):
- 7 puestos hasta las 10:00 y 5 después; punción uniforme entre 5 y 10 minutos; 14 sillas.
- Llegadas agendadas: Poisson no homogéneo por franja, con peak de 8:00 a 10:00.
- Urgencias de Oncología y Trasplante: flujo de Poisson independiente.
- Recepción en 2 ventanillas, con un tiempo que se calibra hasta reproducir la espera
  promedio declarada de 8 minutos.
- Acompañantes entre 0 y 2 por paciente; ocupan silla mientras el paciente está en el servicio.

Diseño factorial completo (Tabla 5): acompañantes (0; 0,5; 1), punción (5; 5 a 10; 10 min),
agendados por hora en el peak (40, 52, 65) y urgencias (0, 10, 20 % de la demanda): 81
escenarios con 30 réplicas cada uno, con semillas registradas.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy import stats

from .config import DURACION_FRANJA, N_FRANJAS, SILLAS, ULTIMA_HORA_AGENDA, Servicio
from .des import Pacientes, simular
from .indicadores import indicadores_franja

REPLICAS = 30
# Perfil de llegadas por hora respecto del peak (8:00 a 10:00 = 1). Declarado: el peak es de
# 8:00 a 10:00; la forma de la tarde es un supuesto.
PERFIL_HORA = (1.0, 1.0, 0.6, 0.45, 0.3, 0.25, 0.25, 0.2)
NIVELES = {
    "acompanantes": (0.0, 0.5, 1.0),
    "puncion": ("5 min", "5 a 10 min", "10 min"),
    "tasa_peak": (40, 52, 65),
    "urgencias": (0.0, 0.10, 0.20),
}
NOMBRES = {"acompanantes": "Acompañantes por paciente", "puncion": "Duración de la punción",
           "tasa_peak": "Agendados por hora en el peak", "urgencias": "Urgencias (% de la demanda)"}


@dataclass(frozen=True)
class Escenario:
    acompanantes: float = 0.5
    puncion: str = "5 a 10 min"
    tasa_peak: float = 52
    urgencias: float = 0.10
    puestos_manana: int = 7
    puestos_tarde: int = 5
    ventanillas: int = 2
    t_ventanilla: float = 2.4          # se reemplaza por el valor calibrado
    acompanante_todo_el_tiempo: bool = True   # el acompañante espera también mientras el paciente está en el puesto

    def servicio(self) -> Servicio:
        return Servicio(puestos_manana=self.puestos_manana, puestos_tarde=self.puestos_tarde,
                        n_ventanillas=self.ventanillas)


def tasa_por_franja(tasa_peak: float) -> np.ndarray:
    """Pacientes agendados por minuto en cada franja."""
    por_hora = np.resize(np.repeat(PERFIL_HORA, 2), N_FRANJAS) * tasa_peak / 60
    abiertas = np.arange(N_FRANJAS) * DURACION_FRANJA < ULTIMA_HORA_AGENDA
    return np.where(abiertas, por_hora, 0.0)


def generar_dia(e: Escenario, rng: np.random.Generator) -> tuple[Pacientes, np.ndarray]:
    """Un día de pacientes del escenario: llegadas, tiempos y acompañantes."""
    tasa = tasa_por_franja(e.tasa_peak)
    llegadas = []
    for k, lam in enumerate(tasa):
        n = rng.poisson(lam * DURACION_FRANJA)
        llegadas.append(rng.uniform(k * DURACION_FRANJA, (k + 1) * DURACION_FRANJA, n))
    agendados = np.concatenate(llegadas)
    total_ag = len(agendados)
    # Las urgencias son una fracción de la demanda total: urg / (1 - urg) por cada agendado.
    media_urg = tasa.sum() * DURACION_FRANJA * e.urgencias / (1 - e.urgencias) if e.urgencias < 1 else 0
    n_urg = rng.poisson(media_urg)
    urg = rng.uniform(0, ULTIMA_HORA_AGENDA, n_urg)
    llegada = np.concatenate([agendados, urg])
    n = len(llegada)
    if e.puncion == "5 min":
        box = np.full(n, 5.0)
    elif e.puncion == "10 min":
        box = np.full(n, 10.0)
    else:
        box = rng.uniform(5, 10, n)
    s2 = np.log(1 + 0.35 ** 2)
    vent = rng.lognormal(np.log(e.t_ventanilla) - s2 / 2, np.sqrt(s2), n)
    acomp = rng.binomial(2, e.acompanantes / 2, n).astype(float)     # entre 0 y 2
    pac = Pacientes(llegada=llegada, curva=np.zeros(n, bool),
                    urgencia=np.r_[np.zeros(total_ag, bool), np.ones(n_urg, bool)],
                    ventanilla=vent, box1=box, box2=np.zeros(n))
    return pac, acomp


def _registro(pac: Pacientes, rec) -> pd.DataFrame:
    return pd.DataFrame({"tipo": "Sangre", "llegada": pac.llegada, "llamado_v": rec.llamado_v,
                         "confirmacion": rec.confirmacion, "llamado1": rec.llamado1, "fin1": rec.fin1,
                         "llamado2": rec.llamado2, "fin2": rec.fin2})


def correr(e: Escenario, replicas: int = REPLICAS, semilla: int = 0) -> list[pd.DataFrame]:
    """Indicadores por franja de cada réplica (semilla de la réplica r = semilla + r)."""
    out = []
    serv = e.servicio()
    for r in range(replicas):
        rng = np.random.default_rng(semilla + r)
        pac, acomp = generar_dia(e, rng)
        rec = simular(pac, serv.puestos_por_franja(), serv.ventanillas_por_franja())
        reg = _registro(pac, rec)
        if not e.acompanante_todo_el_tiempo:
            # sensibilidad: el acompañante solo ocupa silla mientras el paciente espera
            reg_esp = reg.assign(fin1=reg["llamado1"])
            t = indicadores_franja(reg_esp, serv, acomp)
            t2 = indicadores_franja(reg, serv, np.zeros(len(reg)))
            t["Uso de puestos"] = t2["Uso de puestos"]
            t["Puestos saturados"] = t2["Puestos saturados"]; t["Capacidad ociosa"] = t2["Capacidad ociosa"]
        else:
            t = indicadores_franja(reg, serv, acomp)
        t["Espera promedio del día"] = float(np.nanmean(reg["llamado1"] - reg["llegada"]))
        out.append(t.assign(replica=r))
    return out


def _ic95(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan
    return float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def resumir(e: Escenario, tablas: list[pd.DataFrame]) -> dict:
    """Resultado del escenario: promedio de las réplicas por franja y su clasificación."""
    todo = pd.concat(tablas)
    prom = todo.groupby("Franja", sort=False)[["Uso de puestos", "Personas en la sala (prom.)",
                                                "Personas en la sala (máx.)", "Minutos sobre las sillas",
                                                "Espera P90", "Espera promedio"]].mean()
    pico_sala = int(prom["Personas en la sala (prom.)"].to_numpy().argmax())
    p90_rep = [t["Espera P90"].max() for t in tablas]
    return {
        **{NOMBRES[k]: getattr(e, k) for k in NOMBRES},
        "Espera promedio (min)": float(np.mean([t["Espera promedio del día"].iloc[0] for t in tablas])),
        "Espera P90 en la peor franja (min)": float(np.mean(p90_rep)),
        "IC 95 % del P90 (±min)": _ic95(np.array(p90_rep)),
        "Personas en la sala, peor franja (prom.)": float(prom["Personas en la sala (prom.)"].max()),
        "Franja con más personas": prom.index[pico_sala],
        "Minutos sobre las 14 sillas": float(prom["Minutos sobre las sillas"].sum()),
        "Uso de puestos, peor franja": float(prom["Uso de puestos"].max()),
        "Sala saturada": bool((prom["Personas en la sala (prom.)"] > SILLAS).any()),
        "Puestos saturados": bool((prom["Uso de puestos"] > 0.85).any()),
        "Franjas con capacidad ociosa": int((prom["Uso de puestos"] < 0.50).sum()),
    }


def calibrar_ventanilla(meta: float = 8.0, replicas: int = 100, semilla: int = 1000) -> float:
    """Tiempo de recepción con que el escenario base reproduce la espera promedio declarada."""
    lo, hi = 1.0, 3.2
    for _ in range(14):
        mid = (lo + hi) / 2
        e = Escenario(t_ventanilla=mid)
        esp = np.mean([t["Espera promedio del día"].iloc[0] for t in correr(e, replicas, semilla)])
        lo, hi = (mid, hi) if esp < meta else (lo, mid)
    return round((lo + hi) / 2, 3)


def factorial(t_ventanilla: float, replicas: int = REPLICAS) -> pd.DataFrame:
    filas = []
    for j, combo in enumerate(itertools.product(*NIVELES.values())):
        e = Escenario(**dict(zip(NIVELES, combo)), t_ventanilla=t_ventanilla)
        filas.append({"Escenario": j + 1, **resumir(e, correr(e, replicas, semilla=10_000 + 100 * j))})
    return pd.DataFrame(filas)


def barrido_tasa(t_ventanilla: float, tasas=range(30, 82, 2), replicas: int = REPLICAS, **cambios) -> pd.DataFrame:
    """Con un acompañante por paciente: a qué tasa se satura la sala y a cuál los puestos."""
    filas = []
    for tasa in tasas:
        e = Escenario(tasa_peak=tasa, acompanantes=1.0, t_ventanilla=t_ventanilla, **cambios)
        filas.append(resumir(e, correr(e, replicas, semilla=50_000 + tasa)))
    return pd.DataFrame(filas)


def contraste_hipotesis(barrido: pd.DataFrame) -> dict:
    """Hipótesis de diagnóstico: la sala se satura a una tasa que los puestos aún procesan."""
    tasa = barrido["Agendados por hora en el peak"]
    sala = tasa[barrido["Sala saturada"]]
    puestos = tasa[barrido["Puestos saturados"]]
    t_sala = float(sala.min()) if len(sala) else np.nan
    t_puestos = float(puestos.min()) if len(puestos) else np.nan
    respaldada = bool(len(sala)) and (np.isnan(t_puestos) or t_sala < t_puestos)
    return {"Tasa a la que se satura la sala": t_sala, "Tasa a la que se saturan los puestos": t_puestos,
            "Estimación con la ley de Little": 52.0, "Hipótesis respaldada": respaldada}


def sensibilidad(t_ventanilla: float, replicas: int = REPLICAS) -> pd.DataFrame:
    """Supuestos no declarados: puestos después de las 10:00, ventanillas y si el acompañante
    ocupa silla todo el tiempo."""
    base = Escenario(t_ventanilla=t_ventanilla)
    filas = []
    casos = [("Puestos desde las 10:00", "puestos_tarde", (3, 4, 5, 6, 7)),
             ("Ventanillas", "ventanillas", (1, 2, 3)),
             ("Acompañante ocupa silla todo el tiempo", "acompanante_todo_el_tiempo", (True, False))]
    for nombre, campo, valores in casos:
        for v in valores:
            e = replace(base, **{campo: v})
            r = resumir(e, correr(e, replicas, semilla=90_000))
            filas.append({"Supuesto": nombre, "Valor": str(v).replace("True", "Sí").replace("False", "No"),
                          **{k: r[k] for k in ("Espera promedio (min)", "Espera P90 en la peor franja (min)",
                                               "Personas en la sala, peor franja (prom.)", "Minutos sobre las 14 sillas",
                                               "Uso de puestos, peor franja")}})
    return pd.DataFrame(filas)
