"""Comprobación de la hipótesis, submodelo por submodelo y del modelo completo.

El profesor lo dijo así: la comprobación de la hipótesis "va en que puedan efectivamente
modelar cada uno de los elementos del proceso". Por eso se valida cada submodelo por separado
y después el modelo completo, siempre con días que el modelo no vio, contra lo que de verdad
pasó en el hospital virtual. Se compara el modelo que solo tiene los supuestos iniciales con
el modelo calibrado con el registro.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DURACION_FRANJA, JORNADA_MIN, N_FRANJAS, NIVELES, Mundo
from .des import por_franja
from .mundo import DiaVirtual
from .pronostico import Estado, pronosticar
from .submodelos import Modelo

COLUMNAS_TIEMPO = ["llegada", "llamado_v", "confirmacion", "llamado1", "fin1", "llamado2", "fin2"]


def estado_hasta(registro: pd.DataFrame, t0: float) -> Estado:
    """Lo que el registro mostraría a las t0: solo las visitas llegadas y los eventos ya ocurridos."""
    r = registro[registro["llegada"] <= t0].copy()
    for c in COLUMNAS_TIEMPO:
        r.loc[r[c] > t0, c] = np.nan
    for etapa in (1, 2):
        sin = r[f"llamado{etapa}"].isna()
        r.loc[sin, f"puesto{etapa}"] = np.nan
        r.loc[sin, f"func{etapa}"] = None
    return Estado(t0=float(t0), registro=r)


def entrenar(dias: list[DiaVirtual]) -> Modelo:
    if not dias:
        return Modelo.solo_prior()
    cat = lambda k: pd.concat([getattr(d, k) for d in dias], ignore_index=True)
    return Modelo.ajustar(cat("agenda"), cat("registro"), cat("conteos"), cat("marcas"))


# ------------------------------------------------------------------ por submodelo
def validar_llegadas(mod: Modelo, prueba: list[DiaVirtual], replicas: int = 100) -> dict:
    """¿Acierta cuántos pacientes llegan en cada franja y en el día?"""
    err_f, err_d, cob = [], [], []
    for d in prueba:
        pr = pronosticar(mod, d.agenda, d.servicio, replicas, semilla=5)
        real_f = np.bincount(np.clip((d.registro["llegada"] // DURACION_FRANJA).astype(int), 0, N_FRANJAS - 1),
                             minlength=N_FRANJAS)
        err_f.append(np.abs(pr.tabla["Llegadas esperadas"].to_numpy() - real_f).mean())
        p10, p90 = np.percentile(pr.total_pacientes, [10, 90])
        err_d.append(abs(np.median(pr.total_pacientes) - len(d.registro)))
        cob.append(p10 <= len(d.registro) <= p90)
    return {"Error por franja (pacientes)": np.mean(err_f), "Error en el total del día (pacientes)": np.mean(err_d),
            "Total del día dentro del rango": np.mean(cob)}


def validar_despacho(mod: Modelo, prueba: list[DiaVirtual]) -> dict:
    """¿Acierta cuánto dura cada toma (según examen y funcionaria) y cada atención en ventanilla?"""
    md = mod.despacho
    e_box, e_vent = [], []
    for d in prueba:
        r = d.registro
        for etapa in (1, 2):
            dur = (r[f"fin{etapa}"] - r[f"llamado{etapa}"]).to_numpy(float)
            ok = ~np.isnan(dur)
            pred = np.array([md.box[t][0] * md.velocidad.get(tm, 1.0) for t, tm in zip(r["tipo"], r[f"func{etapa}"])])
            e_box.append(np.abs(pred[ok] - dur[ok]))
        v = (r["confirmacion"] - r["llamado_v"]).to_numpy(float)
        e_vent.append(np.abs(md.ventanilla[0] - v[~np.isnan(v)]))
    return {"Error por toma en el puesto (min)": np.mean(np.concatenate(e_box)),
            "Error por atención en ventanilla (min)": np.mean(np.concatenate(e_vent))}


def validar_ocupacion(mod: Modelo, prueba: list[DiaVirtual]) -> dict:
    """¿Acierta el estado de la sala que marca el personal y las personas presentes?"""
    mo = mod.ocupacion
    acierto, brier, err = [], [], []
    for d in prueba:
        for mi, estado in zip(d.marcas["minuto"], d.marcas["estado"]):
            pr = mo.prob_niveles(mo.estimar_personas(d.registro, mi))
            obs = np.eye(3)[NIVELES.index(estado)]
            acierto.append(NIVELES[int(np.argmax(pr))] == estado)
            brier.append(((pr - obs) ** 2).sum())
        for mi in range(15, 300, 15):
            err.append(abs(mo.estimar_personas(d.registro, mi) - d.personas[mi]))
    verdad = Mundo().acompanantes
    return {"Error en acompañantes por paciente": np.mean([abs(mo.acompanantes[c] - v) for c, v in verdad.items()]),
            "Error en personas presentes": np.mean(err),
            "Acierto del estado de la sala": np.mean(acierto), "Brier del estado": np.mean(brier)}


def validar_tiempos(mod: Modelo, prueba: list[DiaVirtual], t0: float = 60.0, replicas: int = 100) -> dict:
    """Lo que más le sirve al personal: a qué hora llaman a cada paciente y cuántos se atienden."""
    err, cob, err_at, cob_at, err_lib = [], [], [], [], []
    for d in prueba:
        est = estado_hasta(d.registro, t0)
        pr = pronosticar(mod, d.agenda, d.servicio, replicas, semilla=5, estado=est)
        r = d.registro.copy()
        r["id"] = np.where(r["llegada"] <= t0, "v" + r["id_visita"].astype(int).astype(str),
                           "a" + r["id_agenda"].fillna(-1).astype(int).astype(str))
        m = pr.por_paciente.merge(r[["id", "llamado1"]], on="id")
        m = m[(m["llamado1"] >= t0) & (m["llamado1"] < t0 + 90)]
        err.append(np.abs(m["llamado"] - m["llamado1"]).to_numpy())
        cob.append(((m["llamado1"] >= m["llamado_p10"]) & (m["llamado1"] <= m["llamado_p90"])).to_numpy())
        ini = np.concatenate([r["llamado1"], r["llamado2"]]); ini = ini[~np.isnan(ini)]
        for w in (30, 60):
            real = ((ini >= t0) & (ini < t0 + w)).sum()
            a = pr.atenciones(t0, t0 + w)
            err_at.append(abs(np.median(a) - real)); cob_at.append(np.percentile(a, 10) <= real <= np.percentile(a, 90))
    err, cob = np.concatenate(err), np.concatenate(cob)
    return {"Error en la hora de llamado (min)": float(np.mean(err)),
            "Hora real dentro del rango": float(np.mean(cob)),
            "Error en atenciones de los próximos 30 y 60 min": float(np.mean(err_at)),
            "Atenciones reales dentro del rango": float(np.mean(cob_at))}


# ------------------------------------------------------------------ modelo completo
def evaluar_dia(modelo: Modelo, dia: DiaVirtual, t0: float = 0.0, ventana: float | None = None,
                replicas: int = 100, umbral_real: float | None = None) -> dict:
    umbral_real = Mundo().umbral_colapso if umbral_real is None else umbral_real
    estado = estado_hasta(dia.registro, t0) if t0 > 0 else None
    pr = pronosticar(modelo, dia.agenda, dia.servicio, replicas, semilla=7, estado=estado)
    fin = JORNADA_MIN if ventana is None else min(JORNADA_MIN, t0 + ventana)
    tramo = slice(int(t0), int(fin))
    b = pr.banda
    real = dia.personas
    k0, k1 = int(t0 // DURACION_FRANJA), int(np.ceil(fin / DURACION_FRANJA))
    real_f = por_franja(real)[k0:k1]
    prob_f = pr.tabla["Prob. de colapso"].to_numpy()[k0:k1]
    col_real = real_f > umbral_real
    return {
        "fecha": dia.fecha,
        "MAE (personas)": float(np.abs(b["p50"][tramo] - real[tramo]).mean()),
        "Cobertura banda 80%": float(((real[tramo] >= b["p10"][tramo]) & (real[tramo] <= b["p90"][tramo])).mean()),
        "Error del pico (franjas)": abs(int(np.argmax(por_franja(b["p50"])[k0:k1])) - int(np.argmax(real_f))),
        "Franjas colapsadas reales": int(col_real.sum()),
        "Detectadas": int((col_real & (prob_f >= 0.5)).sum()),
        "Falsas alarmas": int((~col_real & (prob_f >= 0.5)).sum()),
        "Con aviso de riesgo": int((col_real & (prob_f >= 0.2)).sum()),
        "Avisos sin colapso": int((~col_real & (prob_f >= 0.2)).sum()),
    }


def contrastar(historia: list[DiaVirtual], prueba: list[DiaVirtual], replicas: int = 100) -> pd.DataFrame:
    modelos = {"Solo supuestos": Modelo.solo_prior(), "Calibrado": entrenar(historia)}
    momentos = {"Antes del día (todo el día)": (0.0, None),
                "A las 8:30 (hora siguiente)": (30.0, 60.0),
                "A las 9:00 (hora siguiente)": (60.0, 60.0)}
    filas = []
    for nombre, mod in modelos.items():
        for momento, (t0, ventana) in momentos.items():
            for d in prueba:
                fila = evaluar_dia(mod, d, t0, ventana, replicas)
                fila.update({"Modelo": nombre, "Momento": momento})
                filas.append(fila)
    return pd.DataFrame(filas)


def resumir(detalle: pd.DataFrame) -> pd.DataFrame:
    g = detalle.groupby(["Momento", "Modelo"], sort=False)
    out = g.agg(**{"MAE (personas)": ("MAE (personas)", "mean"),
                   "Cobertura banda 80%": ("Cobertura banda 80%", "mean"),
                   "Error del pico (franjas)": ("Error del pico (franjas)", "mean"),
                   "Franjas colapsadas": ("Franjas colapsadas reales", "sum"),
                   "Detectadas": ("Detectadas", "sum"),
                   "Falsas alarmas": ("Falsas alarmas", "sum"),
                   "Con aviso de riesgo": ("Con aviso de riesgo", "sum"),
                   "Avisos sin colapso": ("Avisos sin colapso", "sum")}).reset_index()
    return out


def por_submodelo(historia: list[DiaVirtual], prueba: list[DiaVirtual]) -> pd.DataFrame:
    filas = []
    for nombre, mod in {"Solo supuestos": Modelo.solo_prior(), "Calibrado": entrenar(historia)}.items():
        for sub, res in [("1. Llegadas", validar_llegadas(mod, prueba)), ("2. Despacho", validar_despacho(mod, prueba)),
                         ("3. Ocupación física", validar_ocupacion(mod, prueba)),
                         ("Tiempos para el personal (a las 9:00)", validar_tiempos(mod, prueba))]:
            for medida, valor in res.items():
                filas.append({"Submodelo": sub, "Medida": medida, "Modelo": nombre, "Valor": float(valor)})
    t = pd.DataFrame(filas)
    return t.pivot_table(index=["Submodelo", "Medida"], columns="Modelo", values="Valor", sort=False).reset_index()


# ------------------------------------------------------------------ MAE, MSE y RMSE frente a una referencia ingenua
def metricas_error(errores) -> dict:
    """Errores = pronosticado - real. MAE se lee en las unidades de la variable; MSE y su raíz (RMSE)
    castigan más los errores grandes; el sesgo dice si el modelo tiende a pasarse (+) o a quedarse corto (-)."""
    e = np.asarray(errores, float)
    e = e[~np.isnan(e)]
    return {"N": int(len(e)), "MAE": float(np.mean(np.abs(e))), "MSE": float(np.mean(e ** 2)),
            "RMSE": float(np.sqrt(np.mean(e ** 2))), "Sesgo": float(np.mean(e))}


def contra_referencia(historia: list[DiaVirtual], prueba: list[DiaVirtual], replicas: int = 50) -> pd.DataFrame:
    """Error del modelo calibrado, del que solo tiene supuestos y de una referencia ingenua (lo que se sabría
    sin modelo), en los días de prueba. Un modelo sirve si le gana a la referencia, no solo si su error es bajo."""
    modelos = {"Solo supuestos": Modelo.solo_prior(), "Calibrado": entrenar(historia)}
    filas = []

    # 1) Hora de llamado al puesto, pronosticada a las 9:00 para quienes llaman entre 9:00 y 10:30.
    #    Referencia: decirle a cada paciente la hora de su cita (a una urgencia, la hora en que llegó).
    t0 = 60.0
    err = {k: [] for k in [*modelos, "Referencia: hora de la cita"]}
    for d in prueba:
        est = estado_hasta(d.registro, t0)
        r = d.registro.copy()
        r["id"] = np.where(r["llegada"] <= t0, "v" + r["id_visita"].astype(int).astype(str),
                           "a" + r["id_agenda"].fillna(-1).astype(int).astype(str))
        r = r[["id", "llamado1", "id_agenda", "llegada"]].rename(columns={"id_agenda": "cita_real", "llegada": "llegada_real"})
        citas = d.agenda.set_index("id_agenda")["hora_agendada"]
        for nombre, mod in modelos.items():
            pr = pronosticar(mod, d.agenda, d.servicio, 100, semilla=5, estado=est)
            m = pr.por_paciente.merge(r, on="id")
            m = m[(m["llamado1"] >= t0) & (m["llamado1"] < t0 + 90)]
            err[nombre].append((m["llamado"] - m["llamado1"]).to_numpy(float))
            if nombre == "Calibrado":
                hora = m["cita_real"].map(citas).fillna(m["llegada_real"])
                err["Referencia: hora de la cita"].append((hora - m["llamado1"]).to_numpy(float))
    for k, v in err.items():
        filas.append({"Pronóstico": "Hora de llamado al puesto (min), a las 9:00", "Modelo": k,
                      **metricas_error(np.concatenate(v))})

    # 2) Personas en la sala, pronosticadas antes de abrir, minuto a minuto.
    #    Referencia: el promedio de los días anteriores a esa misma hora.
    promedio = np.mean([d.personas[:JORNADA_MIN] for d in historia], axis=0)
    err = {k: [] for k in [*modelos, "Referencia: promedio de días anteriores"]}
    for d in prueba:
        real = d.personas[:JORNADA_MIN]
        for nombre, mod in modelos.items():
            pr = pronosticar(mod, d.agenda, d.servicio, replicas, semilla=7)
            err[nombre].append(pr.banda["p50"][:JORNADA_MIN] - real)
        err["Referencia: promedio de días anteriores"].append(promedio - real)
    for k, v in err.items():
        filas.append({"Pronóstico": "Personas en la sala (personas), antes de abrir", "Modelo": k,
                      **metricas_error(np.concatenate(v))})

    # 3) Duración de cada toma en el puesto. Aquí la referencia es el propio supuesto inicial: el punto
    #    medio de los 5 a 10 min declarados.
    err = {k: [] for k in modelos}
    for d in prueba:
        r = d.registro
        for etapa in (1, 2):
            dur = (r[f"fin{etapa}"] - r[f"llamado{etapa}"]).to_numpy(float)
            ok = ~np.isnan(dur)
            for nombre, mod in modelos.items():
                md = mod.despacho
                pred = np.array([md.box[t][0] * md.velocidad.get(tm, 1.0) for t, tm in zip(r["tipo"], r[f"func{etapa}"])])
                err[nombre].append(pred[ok] - dur[ok])
    for k, v in err.items():
        filas.append({"Pronóstico": "Duración de cada toma (min)", "Modelo": k, **metricas_error(np.concatenate(v))})
    return pd.DataFrame(filas)


# ------------------------------------------------------------------ calibración en el tiempo
def calibracion(dias: list[DiaVirtual], prueba: list[DiaVirtual], tamanos=(0, 1, 2, 3, 5, 7, 10, 15, 20, 25, 30)) -> pd.DataFrame:
    """Cómo se acercan los parámetros a la verdad a medida que se acumulan días de registro."""
    m = Mundo()
    g = float(np.exp(np.mean(np.log(list(m.velocidad_func.values())))))
    filas = []
    for n in tamanos:
        mod = entrenar(dias[:n])
        ml, md, mo = mod.llegadas, mod.despacho, mod.ocupacion
        fila = {"Días de registro": n}
        for gr in m.asistencia:
            fila[f"Llegan: {gr}"] = 100 * np.mean([ml.asistencia[(gr, t)] for t in m.asistencia_tipo])
            fila[f"Anticipación: {gr}"] = -np.mean([ml.adelanto_media[(gr, t)] for t in m.adelanto_tipo])
        for t in m.box:
            fila[f"Puesto: {t}"] = md.box[t][0]
        fila["Ventanilla"] = md.ventanilla[0]
        fila["Error velocidad funcionarias"] = np.mean([abs(md.velocidad.get(k, 1.0) - v / g) for k, v in m.velocidad_func.items()])
        fila["Error acompañantes"] = np.mean([abs(mo.acompanantes[c] - v) for c, v in m.acompanantes.items()])
        fila["Umbral de colapso"] = mo.umbral
        fila["Error de personas en la sala"] = np.mean([evaluar_dia(mod, d, 0.0, None, 50)["MAE (personas)"] for d in prueba])
        fila["Error en la hora de llamado (min)"] = validar_tiempos(mod, prueba, replicas=50)["Error en la hora de llamado (min)"]
        filas.append(fila)
    return pd.DataFrame(filas)


def verdad_de_referencia() -> dict:
    """Valores verdaderos del hospital virtual, en las mismas unidades que la calibración."""
    m = Mundo()
    g = float(np.exp(np.mean(np.log(list(m.velocidad_func.values())))))
    ref = {}
    for gr in m.asistencia:
        ref[f"Llegan: {gr}"] = 100 * np.mean([m.asistencia[gr] + v for v in m.asistencia_tipo.values()])
        ref[f"Anticipación: {gr}"] = -np.mean([m.adelanto[gr][0] + v for v in m.adelanto_tipo.values()])
    for t, (media, _) in m.box.items():
        ref[f"Puesto: {t}"] = media * g
    ref["Ventanilla"] = m.ventanilla[0]
    ref["Umbral de colapso"] = m.umbral_colapso
    return ref
