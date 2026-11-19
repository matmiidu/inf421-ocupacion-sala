"""Los tres submodelos que pidió el profesor, cada uno con entradas y salidas definidas.

1. Llegadas: de los pacientes agendados, cuántos llegan y a qué hora; más las urgencias.
2. Despacho: cuánto se demora cada tipo de examen en el puesto (la velocidad de salida).
3. Ocupación física: cuántas personas ocupa cada paciente en la sala (él más sus acompañantes,
   según grupo etario y tipo de examen) y desde cuántas personas el personal siente la sala
   colapsada.

Todos parten de un prior (config.Prior) y se reentrenan con el registro acumulado. Con pocos
datos pesa más el prior; con muchos datos pesa más lo observado.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from .config import (CATEGORIAS, DURACION_FRANJA, GRUPOS, N_FRANJAS, TIPOS, ULTIMA_HORA_AGENDA,
                     Prior)

PESO_PRIOR_ASISTENCIA = 20     # el prior vale como 20 citas observadas
PESO_PRIOR_URGENCIAS = 3       # como 3 días observados
PESO_PRIOR_ACOMP = 4.0         # regularización hacia el prior en la regresión de acompañantes
MIN_MUESTRAS = 15


# ------------------------------------------------------------------ 1. llegadas
@dataclass
class ModeloLlegadas:
    asistencia: dict = field(default_factory=dict)        # grupo -> probabilidad de llegar
    adelantos: dict = field(default_factory=dict)         # grupo -> muestra de minutos (llegada - hora)
    urgencias_franja: np.ndarray = field(default_factory=lambda: np.zeros(N_FRANJAS))
    mezcla_urgencias: dict = field(default_factory=dict)  # grupo -> proporción
    n_dias: int = 0
    prior: Prior = field(default_factory=Prior)

    ENTRADAS = ["Agenda del día: hora, grupo etario y tipo de examen de cada cita",
                "Historial: qué citas llegaron y a qué hora (tótem de número de atención)",
                "Historial de urgencias por franja"]
    SALIDAS = ["Probabilidad de que llegue cada paciente agendado, según su grupo etario",
               "Distribución de la hora de llegada respecto de la hora agendada",
               "Urgencias esperadas por franja de 30 minutos"]

    @classmethod
    def ajustar(cls, agenda: pd.DataFrame, registro: pd.DataFrame, prior: Prior | None = None):
        prior = prior or Prior()
        m = cls(prior=prior)
        m.n_dias = agenda["fecha"].nunique() if len(agenda) else 0
        con_cita = registro.dropna(subset=["id_agenda"]) if len(registro) else registro
        llegaron = set(zip(con_cita["fecha"], con_cita["id_agenda"].astype(int))) if len(con_cita) else set()
        a0 = prior.asistencia * PESO_PRIOR_ASISTENCIA
        b0 = (1 - prior.asistencia) * PESO_PRIOR_ASISTENCIA
        for g in GRUPOS:
            ag = agenda[agenda["grupo"] == g] if len(agenda) else agenda
            si = sum((f, int(i)) in llegaron for f, i in zip(ag["fecha"], ag["id_agenda"])) if len(ag) else 0
            m.asistencia[g] = (a0 + si) / (a0 + b0 + len(ag))
            # Solo citas desde las 9:00: antes, la llegada temprana queda recortada por la apertura.
            r = registro[(registro["grupo"] == g) & (registro["hora_agendada"] >= 60)] if len(registro) else registro
            m.adelantos[g] = (r["llegada"] - r["hora_agendada"]).to_numpy() if len(r) else np.array([])

        urg = registro[registro["urgencia"].astype(bool)] if len(registro) else registro
        conteo = np.zeros(N_FRANJAS)
        if len(urg):
            k = np.clip((urg["llegada"] // DURACION_FRANJA).astype(int), 0, N_FRANJAS - 1)
            np.add.at(conteo, k.to_numpy(), 1)
        base = prior.urgencias_por_hora * DURACION_FRANJA / 60
        abiertas = np.arange(N_FRANJAS) * DURACION_FRANJA < ULTIMA_HORA_AGENDA
        m.urgencias_franja = np.where(
            abiertas, (conteo + base * PESO_PRIOR_URGENCIAS) / (m.n_dias + PESO_PRIOR_URGENCIAS), 0)
        mezcla = urg["grupo"].value_counts() if len(urg) else pd.Series(dtype=float)
        tot = mezcla.sum() + 3
        m.mezcla_urgencias = {g: (mezcla.get(g, 0) + 1) / tot for g in GRUPOS}
        return m

    def adelanto(self, grupo: str, n: int, rng: np.random.Generator) -> np.ndarray:
        muestra = self.adelantos.get(grupo, np.array([]))
        if len(muestra) >= MIN_MUESTRAS:
            return rng.choice(muestra, n) + rng.normal(0, 1.0, n)   # remuestreo suavizado
        return rng.normal(self.prior.adelanto_media, self.prior.adelanto_desv, n)

    def resumen(self) -> pd.DataFrame:
        filas = []
        for g in GRUPOS:
            mu = self.adelantos[g]
            filas.append({"Grupo": g, "Llegan (%)": round(100 * self.asistencia[g], 1),
                          "Llegan antes de su hora (min, mediana)":
                              round(-float(np.median(mu)), 1) if len(mu) >= MIN_MUESTRAS
                              else -self.prior.adelanto_media,
                          "Citas observadas": len(mu)})
        return pd.DataFrame(filas)


# ------------------------------------------------------------------ 2. despacho
@dataclass
class ModeloDespacho:
    box: dict = field(default_factory=dict)      # tipo -> (media, desviación) en minutos
    n_obs: dict = field(default_factory=dict)
    prior: Prior = field(default_factory=Prior)

    ENTRADAS = ["Historial: hora de llamado y de término de cada toma (sistema de llamado)",
                "Tipo de examen de cada paciente",
                "Dotación del turno: puestos habilitados por franja y ventanillas"]
    SALIDAS = ["Tiempo en el puesto por tipo de examen (media y desviación)",
               "Capacidad de despacho por franja (pacientes por hora)",
               "Espera esperada del próximo paciente"]

    @classmethod
    def ajustar(cls, registro: pd.DataFrame, prior: Prior | None = None):
        prior = prior or Prior()
        m = cls(prior=prior)
        for t in TIPOS:
            r = registro[registro["tipo"] == t] if len(registro) else registro
            d = pd.concat([r["fin1"] - r["llamado1"], r["fin2"] - r["llamado2"]]).dropna() if len(r) else pd.Series(dtype=float)
            d = d[d > 0]
            m.n_obs[t] = len(d)
            if len(d) >= MIN_MUESTRAS:
                m.box[t] = (float(d.mean()), float(d.std()))
            else:
                m.box[t] = (prior.box_media[t], prior.box_desv[t])
        return m

    def duraciones(self, tipos: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        out = np.empty(len(tipos))
        for t in TIPOS:
            sel = tipos == t
            media, desv = self.box[t]
            s2 = np.log(1 + (desv / media) ** 2)
            out[sel] = rng.lognormal(np.log(media) - s2 / 2, np.sqrt(s2), sel.sum())
        return out

    def capacidad_hora(self, puestos: list[int], mezcla: dict) -> np.ndarray:
        """Pacientes por hora que salen de los puestos si nunca les falta trabajo."""
        media = sum(mezcla.get(t, 0) * self.box[t][0] * (2 if t == "Curva de glucosa" else 1) for t in TIPOS)
        return np.array(puestos) * 60 / max(media, 1e-9)

    def resumen(self) -> pd.DataFrame:
        return pd.DataFrame([{"Tipo de examen": t, "Minutos en el puesto (media)": round(self.box[t][0], 2),
                              "Desviación": round(self.box[t][1], 2), "Tomas observadas": self.n_obs[t]}
                             for t in TIPOS])


# ------------------------------------------------------------------ 3. ocupación física
def presentes_por_categoria(registro: pd.DataFrame, minuto: float) -> tuple[float, np.ndarray]:
    """En un minuto dado: pacientes esperando y pacientes en el servicio por categoría.

    Un paciente cuenta como "en el servicio" desde que llega hasta que se va: sus acompañantes
    lo esperan en la sala todo ese tiempo.
    """
    r = registro
    curva = (r["tipo"] == "Curva de glucosa").to_numpy()
    fin1 = r["fin1"].to_numpy(float)
    llamado2 = np.where(curva, r["llamado2"].fillna(np.inf), -np.inf)   # la curva vuelve a esperar
    salida = np.where(curva, r["fin2"].fillna(np.inf), r["fin1"].fillna(np.inf))
    esperando = ((r["llegada"] <= minuto) & (minuto < r["llamado1"].fillna(np.inf))).sum() + \
                ((fin1 <= minuto) & (minuto < llamado2)).sum()
    dentro = (r["llegada"] <= minuto) & (minuto < salida)
    x = np.array([(dentro & (r["grupo"] == g) & (r["tipo"] == t)).sum() for g, t in CATEGORIAS], float)
    return float(esperando), x


@dataclass
class ModeloOcupacion:
    acompanantes: dict = field(default_factory=dict)   # (grupo, tipo) -> acompañantes medios
    umbral: float = 21.0                               # personas desde las que la sala colapsa
    pendiente: float = 1.5
    n_conteos: int = 0
    n_marcas: int = 0
    prior: Prior = field(default_factory=Prior)

    ENTRADAS = ["Pacientes presentes en cada momento, por grupo etario y tipo (del registro)",
                "Conteos rápidos de personas en la sala hechos por el personal",
                "Marcas del personal: sala normal o sala colapsada",
                "Capacidad física: sillas disponibles"]
    SALIDAS = ["Acompañantes medios por grupo etario y tipo de examen",
               "Personas en la sala minuto a minuto",
               "Umbral de colapso y probabilidad de colapso por franja"]

    @classmethod
    def ajustar(cls, registro: pd.DataFrame, conteos: pd.DataFrame, marcas: pd.DataFrame,
                prior: Prior | None = None):
        prior = prior or Prior()
        m = cls(prior=prior, umbral=prior.umbral_colapso)
        # Modelo aditivo: acompañantes = efecto del grupo etario + efecto del tipo de examen.
        # Son 5 parámetros (3 grupos y 2 tipos, "Sangre" es la base) en vez de 9 combinaciones,
        # para que se puedan estimar con pocos conteos.
        D = np.zeros((len(CATEGORIAS), len(GRUPOS) + len(TIPOS) - 1))
        for j, (g, t) in enumerate(CATEGORIAS):
            D[j, GRUPOS.index(g)] = 1
            if TIPOS.index(t) > 0:
                D[j, len(GRUPOS) + TIPOS.index(t) - 1] = 1
        theta0 = np.r_[np.full(len(GRUPOS), prior.acompanantes), np.zeros(len(TIPOS) - 1)]
        filas_x, filas_y = [], []
        por_fecha = dict(tuple(registro.groupby("fecha"))) if len(registro) else {}
        for _, c in conteos.iterrows():
            reg = por_fecha.get(c["fecha"])
            if reg is None:
                continue
            esperando, x = presentes_por_categoria(reg, c["minuto"])
            filas_x.append(x @ D); filas_y.append(c["personas"] - esperando)
        m.n_conteos = len(filas_y)
        if filas_y:
            X = np.vstack(filas_x); y = np.array(filas_y)
            lam = np.sqrt(PESO_PRIOR_ACOMP)
            theta, _ = nnls(np.vstack([X, lam * np.eye(len(theta0))]), np.concatenate([y, lam * theta0]))
        else:
            theta = theta0
        m.acompanantes = {c: float(b) for c, b in zip(CATEGORIAS, D @ theta)}

        # Umbral de colapso: regresión logística de una variable con un prior sobre el umbral.
        xs, ys = [], []
        for _, k in marcas.iterrows():
            reg = por_fecha.get(k["fecha"])
            if reg is None:
                continue
            xs.append(m.estimar_personas(reg, k["minuto"])); ys.append(k["estado"] == "colapsada")
        m.n_marcas = len(xs)
        if xs and any(ys):
            xs = np.array(xs); ys = np.array(ys, float)
            mejor = (np.inf, m.umbral, m.pendiente)
            for u in np.arange(10, 50.01, 0.25):
                for s in (0.75, 1.0, 1.5, 2.0, 3.0, 4.0):
                    pr = np.clip(1 / (1 + np.exp(-(xs - u) / s)), 1e-6, 1 - 1e-6)
                    nll = -(ys * np.log(pr) + (1 - ys) * np.log(1 - pr)).sum() + ((u - prior.umbral_colapso) / 6) ** 2 / 2
                    if nll < mejor[0]:
                        mejor = (nll, u, s)
            m.umbral, m.pendiente = mejor[1], mejor[2]
        return m

    def estimar_personas(self, registro_dia: pd.DataFrame, minuto: float) -> float:
        esperando, x = presentes_por_categoria(registro_dia, minuto)
        return esperando + float(x @ np.array([self.acompanantes[c] for c in CATEGORIAS]))

    def medias(self, grupos: np.ndarray, tipos: np.ndarray) -> np.ndarray:
        return np.array([self.acompanantes[(g, t)] for g, t in zip(grupos, tipos)])

    def prob_colapso(self, personas: np.ndarray | float) -> np.ndarray:
        return 1 / (1 + np.exp(-(np.asarray(personas, float) - self.umbral) / self.pendiente))

    def resumen(self) -> pd.DataFrame:
        tabla = pd.DataFrame([{"Grupo": g, "Tipo": t, "v": round(self.acompanantes[(g, t)], 2)}
                              for g, t in CATEGORIAS])
        return tabla.pivot(index="Grupo", columns="Tipo", values="v").reindex(GRUPOS)[TIPOS]


@dataclass
class Modelo:
    llegadas: ModeloLlegadas
    despacho: ModeloDespacho
    ocupacion: ModeloOcupacion

    @classmethod
    def ajustar(cls, agenda, registro, conteos, marcas, prior: Prior | None = None) -> "Modelo":
        prior = prior or Prior()
        return cls(ModeloLlegadas.ajustar(agenda, registro, prior),
                   ModeloDespacho.ajustar(registro, prior),
                   ModeloOcupacion.ajustar(registro, conteos, marcas, prior))

    @classmethod
    def solo_prior(cls, prior: Prior | None = None) -> "Modelo":
        vacio_a = pd.DataFrame(columns=["fecha", "id_agenda", "hora_agendada", "grupo", "tipo"])
        vacio_r = pd.DataFrame(columns=["fecha", "id_agenda", "hora_agendada", "grupo", "tipo", "urgencia",
                                        "llegada", "confirmacion", "llamado1", "fin1", "llamado2", "fin2"])
        vacio_c = pd.DataFrame(columns=["fecha", "minuto", "personas"])
        vacio_m = pd.DataFrame(columns=["fecha", "minuto", "estado"])
        return cls.ajustar(vacio_a, vacio_r, vacio_c, vacio_m, prior)
