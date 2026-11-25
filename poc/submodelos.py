"""Los tres submodelos que propuso el profesor, cada uno con entradas y salidas definidas.

1. Llegadas: de los pacientes agendados, cuántos llegan y a qué hora, según grupo etario y
   tipo de examen; más las urgencias por franja.
2. Despacho: qué tan rápido se atiende. Minutos en el puesto por tipo de examen, velocidad de
   cada funcionaria del turno y minutos en ventanilla.
3. Ocupación física: cuántas personas ocupa cada paciente en la sala (él más sus acompañantes,
   según grupo y examen) y desde cuántas personas el personal siente la sala colapsada.

No hay datos reales. Cada submodelo parte de un prior (config.Prior) que vale como unos pocos
datos observados, y se calibra solo con el registro que se va acumulando: con pocos días
manda el supuesto, con muchos manda lo observado.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .config import (CATEGORIAS, DURACION_FRANJA, GRUPOS, N_FRANJAS, NIVELES, PESO_PRIOR, SILLAS, TIPOS,
                     ULTIMA_HORA_AGENDA, Prior, Servicio)

MIN_MUESTRAS = 15
CELDAS = [(g, t) for g in GRUPOS for t in TIPOS]


def _encoger(suma: float, n: int, media_prior: float, peso: float) -> float:
    """Media que pondera lo observado con el prior (vale como 'peso' datos)."""
    return (suma + media_prior * peso) / (n + peso)


# ------------------------------------------------------------------ 1. llegadas
@dataclass
class ModeloLlegadas:
    asistencia: dict = field(default_factory=dict)      # (grupo, tipo) -> probabilidad de llegar
    adelanto_media: dict = field(default_factory=dict)  # (grupo, tipo) -> minutos (llegada - cita)
    residuos: dict = field(default_factory=dict)        # grupo -> desvíos observados respecto de su media
    n_citas: dict = field(default_factory=dict)
    urgencias_franja: np.ndarray = field(default_factory=lambda: np.zeros(N_FRANJAS))
    mezcla_urgencias: dict = field(default_factory=dict)
    n_dias: int = 0
    prior: Prior = field(default_factory=Prior)

    ENTRADAS = ["Agenda del día: hora, grupo etario y tipo de examen de cada cita",
                "Historial: qué citas llegaron y a qué hora (número del tótem, unido a la cita al confirmar en ventanilla)",
                "Historial de urgencias por franja"]
    SALIDAS = ["Probabilidad de que llegue cada paciente agendado",
               "Hora estimada de llegada de cada uno (cuántos minutos antes de su cita)",
               "Urgencias esperadas por franja y pacientes totales del día"]

    @classmethod
    def ajustar(cls, agenda: pd.DataFrame, registro: pd.DataFrame, prior: Prior | None = None):
        prior = prior or Prior()
        m = cls(prior=prior)
        m.n_dias = agenda["fecha"].nunique() if len(agenda) else 0
        con_cita = registro.dropna(subset=["id_agenda"]) if len(registro) else registro
        llegaron = set(zip(con_cita["fecha"], con_cita["id_agenda"].astype(int))) if len(con_cita) else set()
        vino = np.array([(f, int(i)) in llegaron for f, i in zip(agenda["fecha"], agenda["id_agenda"])], bool)
        ag = agenda.assign(vino=vino)
        # Solo citas desde las 9:00 para la anticipación: antes, la apertura recorta la llegada.
        r = con_cita[con_cita["hora_agendada"] >= 60] if len(con_cita) else con_cita
        adel = (r["llegada"] - r["hora_agendada"]).astype(float) if len(r) else pd.Series(dtype=float)
        pa, pd_ = PESO_PRIOR["asistencia"], PESO_PRIOR["adelanto"]
        for g in GRUPOS:
            ag_g = ag[ag["grupo"] == g]
            p_g = _encoger(ag_g["vino"].sum(), len(ag_g), prior.asistencia, pa)
            r_g = r[r["grupo"] == g] if len(r) else r
            x_g = adel.loc[r_g.index] if len(r_g) else pd.Series(dtype=float)
            mu_g = _encoger(x_g.sum(), len(x_g), prior.adelanto_media, pd_)
            residuos = []
            for t in TIPOS:
                ag_c = ag_g[ag_g["tipo"] == t]
                m.asistencia[(g, t)] = _encoger(ag_c["vino"].sum(), len(ag_c), p_g, pa)
                x = adel.loc[r_g.index[r_g["tipo"] == t]] if len(r_g) else pd.Series(dtype=float)
                m.adelanto_media[(g, t)] = _encoger(x.sum(), len(x), mu_g, pd_)
                m.n_citas[(g, t)] = len(x)
                if len(x) > 1:
                    residuos.append((x - x.mean()).to_numpy())
            m.residuos[g] = np.concatenate(residuos) if residuos else np.array([])

        urg = registro[registro["urgencia"].astype(bool)] if len(registro) else registro
        conteo = np.zeros(N_FRANJAS)
        if len(urg):
            k = np.clip((urg["llegada"] // DURACION_FRANJA).astype(int), 0, N_FRANJAS - 1)
            np.add.at(conteo, k.to_numpy(), 1)
        base = prior.urgencias_por_hora * DURACION_FRANJA / 60
        pu = PESO_PRIOR["urgencias"]
        abiertas = np.arange(N_FRANJAS) * DURACION_FRANJA < ULTIMA_HORA_AGENDA
        m.urgencias_franja = np.where(abiertas, (conteo + base * pu) / (m.n_dias + pu), 0)
        mezcla = urg["grupo"].value_counts() if len(urg) else pd.Series(dtype=float)
        m.mezcla_urgencias = {g: (mezcla.get(g, 0) + 1) / (mezcla.sum() + 3) for g in GRUPOS}
        return m

    def adelanto(self, grupo: str, tipo: str, n: int, rng: np.random.Generator) -> np.ndarray:
        mu = self.adelanto_media[(grupo, tipo)]
        res = self.residuos.get(grupo, np.array([]))
        if len(res) >= MIN_MUESTRAS:
            return mu + rng.choice(res, n) + rng.normal(0, 1.0, n)
        return rng.normal(mu, self.prior.adelanto_desv, n)

    def resumen(self) -> pd.DataFrame:
        return pd.DataFrame([{"Grupo": g, "Examen": t, "Llegan (%)": 100 * self.asistencia[(g, t)],
                              "Minutos antes de su hora": -self.adelanto_media[(g, t)],
                              "Citas observadas": self.n_citas[(g, t)]} for g, t in CELDAS])


# ------------------------------------------------------------------ 2. despacho
@dataclass
class ModeloDespacho:
    box: dict = field(default_factory=dict)          # tipo -> (media, desviación) para una funcionaria promedio
    velocidad: dict = field(default_factory=dict)    # funcionaria -> factor (1 = promedio, 1,2 = 20% más lento)
    n_tomas_func: dict = field(default_factory=dict)
    ventanilla: tuple = (3.0, 1.0)
    n_obs: dict = field(default_factory=dict)
    n_ventanilla: int = 0
    prior: Prior = field(default_factory=Prior)

    ENTRADAS = ["Hora de llamado y término de cada toma, y quién la hizo (clics del puesto)",
                "Hora en que se llamó el número a ventanilla y hora de confirmación (clics de ventanilla)",
                "Turno del día: puestos habilitados, funcionaria en cada puesto, ventanillas"]
    SALIDAS = ["Minutos en el puesto por tipo de examen y velocidad de cada funcionaria",
               "Minutos en ventanilla",
               "Cuándo se libera cada puesto y cuántos pacientes se alcanzan a atender en un plazo",
               "Espera estimada de cada paciente, agendado o de urgencia"]

    @classmethod
    def ajustar(cls, registro: pd.DataFrame, prior: Prior | None = None):
        prior = prior or Prior()
        m = cls(prior=prior)
        pb = PESO_PRIOR["box"]
        if len(registro):
            tomas = pd.concat([
                pd.DataFrame({"tipo": registro["tipo"], "tm": registro["func1"], "d": registro["fin1"] - registro["llamado1"]}),
                pd.DataFrame({"tipo": registro["tipo"], "tm": registro["func2"], "d": registro["fin2"] - registro["llamado2"]}),
            ]).dropna()
            tomas = tomas[tomas["d"].astype(float) > 0].astype({"d": float})
        else:
            tomas = pd.DataFrame({"tipo": pd.Series(dtype=str), "tm": pd.Series(dtype=str), "d": pd.Series(dtype=float)})
        # log(duración) = log(base del examen) + log(velocidad del funcionaria). Se ajusta alternando,
        # y la velocidad de cada funcionaria se encoge hacia 1 hasta que tenga suficientes tomas.
        f = {tm: 1.0 for tm in tomas["tm"].unique()}
        for _ in range(4):
            ajust = tomas["d"] / tomas["tm"].map(f).astype(float) if len(tomas) else tomas["d"]
            for t in TIPOS:
                x = ajust[tomas["tipo"] == t]
                media = _encoger(x.sum(), len(x), prior.box_media, pb)
                var = _encoger(((x - x.mean()) ** 2).sum() if len(x) > 1 else 0.0, len(x), prior.box_desv ** 2, pb)
                m.box[t] = (float(media), float(np.sqrt(var)))
                m.n_obs[t] = len(x)
            if not len(tomas):
                break
            base = tomas["tipo"].map(lambda t: m.box[t][0]).astype(float)
            lr = np.log(tomas["d"] / base)
            for tm, grupo in lr.groupby(tomas["tm"]):
                f[tm] = float(np.exp(_encoger(grupo.sum(), len(grupo), 0.0, pb)))
            # Solo el producto base x velocidad se puede observar: se fija 1 = promedio del plantel.
            g = float(np.exp(np.mean(np.log(list(f.values())))))
            f = {k: v / g for k, v in f.items()}
        if len(tomas):
            ajust = tomas["d"] / tomas["tm"].map(f).astype(float)
            for t in TIPOS:
                x = ajust[tomas["tipo"] == t]
                m.box[t] = (float(_encoger(x.sum(), len(x), prior.box_media, pb)), m.box[t][1])
        m.velocidad = f
        m.n_tomas_func = tomas["tm"].value_counts().to_dict() if len(tomas) else {}

        v = (registro["confirmacion"] - registro["llamado_v"]).dropna().astype(float) if len(registro) else pd.Series(dtype=float)
        v = v[v > 0]
        pv = PESO_PRIOR["ventanilla"]
        media = _encoger(v.sum(), len(v), prior.ventanilla_media, pv)
        var = _encoger(((v - v.mean()) ** 2).sum() if len(v) > 1 else 0.0, len(v), prior.ventanilla_desv ** 2, pv)
        m.ventanilla = (float(media), float(np.sqrt(var)))
        m.n_ventanilla = len(v)
        return m

    @staticmethod
    def _lognormal(media, desv, n, rng):
        s2 = np.log(1 + (desv / media) ** 2)
        return rng.lognormal(np.log(media) - s2 / 2, np.sqrt(s2), n)

    def duraciones(self, tipos: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Minutos en el puesto para un funcionaria promedio (el motor aplica la velocidad del puesto)."""
        out = np.empty(len(tipos))
        for t in TIPOS:
            sel = tipos == t
            out[sel] = self._lognormal(*self.box[t], sel.sum(), rng)
        return out

    def tiempos_ventanilla(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return self._lognormal(*self.ventanilla, n, rng)

    def factores(self, servicio: Servicio) -> list[float]:
        return [self.velocidad.get(tm, 1.0) for tm in servicio.funcionarias]

    def capacidad_hora(self, servicio: Servicio, mezcla: dict) -> np.ndarray:
        """Pacientes por hora que salen de los puestos si nunca les falta trabajo, por franja."""
        media = sum(mezcla.get(t, 0) * self.box[t][0] * (2 if t == "Curva de glucosa" else 1) for t in TIPOS)
        f = self.factores(servicio)
        return np.array([sum(60 / (media * f[i]) for i in range(n)) for n in servicio.puestos_por_franja()])

    def resumen_examenes(self) -> pd.DataFrame:
        return pd.DataFrame([{"Examen": t, "Minutos en el puesto": self.box[t][0], "Desviación": self.box[t][1],
                              "Tomas observadas": self.n_obs[t]} for t in TIPOS])

    def resumen_funcionarias(self) -> pd.DataFrame:
        filas = [{"Funcionaria": tm, "Velocidad (1 = promedio)": f, "Tomas observadas": self.n_tomas_func.get(tm, 0)}
                 for tm, f in sorted(self.velocidad.items())]
        return pd.DataFrame(filas, columns=["Funcionaria", "Velocidad (1 = promedio)", "Tomas observadas"])


# ------------------------------------------------------------------ 3. ocupación física
def presentes_por_categoria(registro: pd.DataFrame, minuto: float) -> tuple[float, np.ndarray, float]:
    """En un minuto dado: pacientes esperando, pacientes en el servicio por grupo y examen cuyos
    acompañantes no se anotaron, y acompañantes anotados de los que están en el servicio.

    Un paciente cuenta como "en el servicio" desde que llega hasta que se va: sus acompañantes
    lo esperan en la sala todo ese tiempo.
    """
    r = registro
    curva = (r["tipo"] == "Curva de glucosa").to_numpy()
    fin1 = r["fin1"].to_numpy(float)
    llamado2 = np.where(curva, r["llamado2"].astype(float).fillna(np.inf), -np.inf)   # la curva vuelve a esperar
    salida = np.where(curva, r["fin2"].astype(float).fillna(np.inf), r["fin1"].astype(float).fillna(np.inf))
    llegada = r["llegada"].to_numpy(float)
    esperando = ((llegada <= minuto) & (minuto < r["llamado1"].astype(float).fillna(np.inf).to_numpy())).sum() + \
                ((fin1 <= minuto) & (minuto < llamado2)).sum()
    dentro = (llegada <= minuto) & (minuto < salida)
    anotados = r["acompanantes"].to_numpy(float) if "acompanantes" in r else np.full(len(r), np.nan)
    sabe = ~np.isnan(anotados)
    g, t = r["grupo"].to_numpy(), r["tipo"].to_numpy()
    x = np.array([(dentro & ~sabe & (g == gg) & (t == tt)).sum() for gg, tt in CATEGORIAS], float)
    return float(esperando), x, float(anotados[dentro & sabe].sum())


def _diseno() -> np.ndarray:
    """Acompañantes = efecto del grupo etario + efecto del examen (Sangre es la base): 5 parámetros."""
    D = np.zeros((len(CATEGORIAS), len(GRUPOS) + len(TIPOS) - 1))
    for j, (g, t) in enumerate(CATEGORIAS):
        D[j, GRUPOS.index(g)] = 1
        if TIPOS.index(t) > 0:
            D[j, len(GRUPOS) + TIPOS.index(t) - 1] = 1
    return D


PENDIENTE = 1.5          # cuánto se equivoca el personal al juzgar la sala (personas)
DESV_CONTEO = 2.0        # error de un conteo rápido, más la variación de acompañantes


@dataclass
class ModeloOcupacion:
    acompanantes: dict = field(default_factory=dict)   # (grupo, tipo) -> acompañantes medios
    umbral: float = 21.0                               # personas desde las que la sala colapsa
    pendiente: float = PENDIENTE                       # qué tan difusa es la frontera entre estados
    n_conteos: int = 0
    n_marcas: int = 0
    n_anotados: int = 0
    prior: Prior = field(default_factory=Prior)

    ENTRADAS = ["Pacientes presentes en cada momento, por grupo etario y examen (del registro)",
                "Acompañantes que anota recepción cuando los ve (opcional, nunca se le pregunta al paciente)",
                "Toque del personal: sala normal, llena (sin sillas libres) o colapsada",
                "Capacidad física: 14 sillas",
                "Opcional: conteos rápidos o un sensor de ocupación"]
    SALIDAS = ["Acompañantes medios por grupo etario y examen",
               "Personas en la sala minuto a minuto",
               "Umbral de colapso y probabilidad de sala llena o colapsada por franja"]

    @classmethod
    def ajustar(cls, registro: pd.DataFrame, conteos: pd.DataFrame, marcas: pd.DataFrame,
                prior: Prior | None = None):
        """Máxima verosimilitud con prior. La clave es que 'llena' significa 14 sillas ocupadas, un
        número físico conocido: eso fija cuántas personas trae cada paciente. 'Colapsada' fija el umbral."""
        prior = prior or Prior()
        m = cls(prior=prior, umbral=prior.umbral_colapso)
        D = _diseno()
        theta0 = np.r_[[prior.acompanantes_grupo[g] for g in GRUPOS], np.zeros(len(TIPOS) - 1)]
        por_fecha = dict(tuple(registro.groupby("fecha"))) if len(registro) else {}

        def armar(tabla, col):
            E, X, Y = [], [], []
            for f, mi, y in zip(tabla["fecha"], tabla["minuto"], tabla[col]):
                reg = por_fecha.get(f)
                if reg is None:
                    continue
                esp, x, conocidos = presentes_por_categoria(reg, mi)
                E.append(esp + conocidos); X.append(x @ D); Y.append(y)
            return np.array(E, float), (np.vstack(X) if X else np.zeros((0, D.shape[1]))), np.array(Y)

        # Acompañantes anotados por recepción: dato directo (conteo de Poisson por paciente).
        if len(registro) and "acompanantes" in registro:
            an = registro.dropna(subset=["acompanantes"])
            idx = {c: j for j, c in enumerate(CATEGORIAS)}
            Xa = D[[idx[(g, t)] for g, t in zip(an["grupo"], an["tipo"])]] if len(an) else np.zeros((0, D.shape[1]))
            Ya = an["acompanantes"].to_numpy(float)
        else:
            Xa, Ya = np.zeros((0, D.shape[1])), np.zeros(0)
        m.n_anotados = len(Ya)

        Ec, Xc, Yc = armar(conteos, "personas")
        Em, Xm, Ym = armar(marcas, "estado")
        m.n_conteos, m.n_marcas = len(Yc), len(Ym)
        nivel = np.array([NIVELES.index(y) for y in Ym], int)
        Yc = Yc.astype(float)
        tau_a = PESO_PRIOR["acompanantes"]   # desviación del prior de acompañantes
        tau_u = PESO_PRIOR["umbral"]

        def nll(z):
            th, u, s = z[:-2], z[-2], np.exp(z[-1])
            out = ((th - theta0) ** 2).sum() / (2 * tau_a ** 2) + (u - prior.umbral_colapso) ** 2 / (2 * tau_u ** 2)
            out += (z[-1] - np.log(PENDIENTE)) ** 2 / (2 * 0.5 ** 2)
            if len(Yc):
                out += (((Ec + Xc @ th) - Yc) ** 2).sum() / (2 * DESV_CONTEO ** 2)
            if len(Ya):
                mu = np.clip(Xa @ th, 1e-6, None)
                out += (mu - Ya * np.log(mu)).sum()
            if len(Ym):
                x = Em + Xm @ th
                s1 = 1 / (1 + np.exp(-(x - SILLAS) / s))
                s2 = 1 / (1 + np.exp(-(x - u) / s))
                p = np.choose(nivel, [1 - s1, s1 - s2, s2])
                out -= np.log(np.clip(p, 1e-9, 1)).sum()
            return out

        if len(Yc) or len(Ym) or len(Ya):
            res = minimize(nll, np.r_[theta0, prior.umbral_colapso, np.log(PENDIENTE)], method="L-BFGS-B",
                           bounds=[(0, 3)] * len(theta0) + [(SILLAS + 1, 60), (np.log(0.5), np.log(6))])
            theta, m.umbral, m.pendiente = res.x[:-2], float(res.x[-2]), float(np.exp(res.x[-1]))
        else:
            theta = theta0
        m.acompanantes = {c: float(b) for c, b in zip(CATEGORIAS, D @ theta)}
        return m

    def estimar_personas(self, registro_dia: pd.DataFrame, minuto: float) -> float:
        """Pacientes esperando + acompañantes anotados + los que el modelo espera de los demás."""
        esperando, x, conocidos = presentes_por_categoria(registro_dia, minuto)
        return esperando + conocidos + float(x @ np.array([self.acompanantes[c] for c in CATEGORIAS]))

    def medias(self, grupos: np.ndarray, tipos: np.ndarray) -> np.ndarray:
        return np.array([self.acompanantes[(g, t)] for g, t in zip(grupos, tipos)])

    def prob_colapso(self, personas) -> np.ndarray:
        return 1 / (1 + np.exp(-(np.asarray(personas, float) - self.umbral) / self.pendiente))

    def prob_niveles(self, personas) -> np.ndarray:
        x = np.asarray(personas, float)
        s1 = 1 / (1 + np.exp(-(x - SILLAS) / self.pendiente)); s2 = self.prob_colapso(x)
        return np.stack([1 - s1, s1 - s2, s2], axis=-1)

    def resumen(self) -> pd.DataFrame:
        tabla = pd.DataFrame([{"Grupo": g, "Tipo": t, "v": self.acompanantes[(g, t)]} for g, t in CATEGORIAS])
        return tabla.pivot(index="Grupo", columns="Tipo", values="v").reindex(GRUPOS)[TIPOS]


@dataclass
class Modelo:
    llegadas: ModeloLlegadas
    despacho: ModeloDespacho
    ocupacion: ModeloOcupacion
    dias: int = 0

    @classmethod
    def ajustar(cls, agenda, registro, conteos, marcas, prior: Prior | None = None) -> "Modelo":
        prior = prior or Prior()
        return cls(ModeloLlegadas.ajustar(agenda, registro, prior),
                   ModeloDespacho.ajustar(registro, prior),
                   ModeloOcupacion.ajustar(registro, conteos, marcas, prior),
                   agenda["fecha"].nunique() if len(agenda) else 0)

    @classmethod
    def solo_prior(cls, prior: Prior | None = None) -> "Modelo":
        vacio_a = pd.DataFrame({c: pd.Series(dtype=object) for c in ["fecha", "grupo", "tipo"]}
                               ).assign(id_agenda=pd.Series(dtype=float), hora_agendada=pd.Series(dtype=float))
        cols_t = ["id_agenda", "hora_agendada", "llegada", "llamado_v", "confirmacion", "llamado1", "fin1",
                  "llamado2", "fin2"]
        vacio_r = pd.DataFrame({**{c: pd.Series(dtype=object) for c in ["fecha", "grupo", "tipo", "func1", "func2"]},
                                **{c: pd.Series(dtype=float) for c in cols_t}, "urgencia": pd.Series(dtype=bool)})
        vacio_c = pd.DataFrame({"fecha": pd.Series(dtype=object), "minuto": pd.Series(dtype=float),
                                "personas": pd.Series(dtype=float)})
        vacio_m = pd.DataFrame({"fecha": pd.Series(dtype=object), "minuto": pd.Series(dtype=float),
                                "estado": pd.Series(dtype=object)})
        return cls.ajustar(vacio_a, vacio_r, vacio_c, vacio_m, prior)
