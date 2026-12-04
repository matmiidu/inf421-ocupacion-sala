"""Panel de la sala de toma de muestras (prueba de concepto, INF-421).

Ejecutar con:  streamlit run app.py
"""
from __future__ import annotations

import dataclasses
import html
from datetime import date, datetime
from datetime import time as dtime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from poc import db, rigor, vivo
from poc.avisos import avisos, minutos
from poc.config import (CATEGORIAS, ESPERA_CURVA_MIN, ESPERA_VENTANILLA_ACEPTABLE, FICHA, GRUPOS, HORIZONTE_MIN, INMUNODEPRIMIDOS,
                        JORNADA_MIN, N_FRANJAS, NIVELES, PROGRAMAS, SILLAS, TIPOS, Mundo, Prior, Servicio, a_hora,
                        etiqueta_franja)
from poc.dotacion import ESPERA_PUESTO_ACEPTABLE, dotacion_necesaria
from poc.escenarios import NIVELES as NIVELES_ESC
from poc.escenarios import Escenario, correr, resumir
from poc.indicadores import clasificar, indicadores_franja
from poc.pronostico import Estado, capacidad_maxima, estado_puestos, pronosticar, suponer_sin_confirmar
from poc.recomendacion import correr_citas
from poc.registro import DICCIONARIO, cubre_el_proceso
from poc.submodelos import Modelo, ModeloDespacho, ModeloLlegadas, ModeloOcupacion
from poc.validacion import verdad_de_referencia

st.set_page_config(page_title="Sala de toma de muestras", layout="wide", initial_sidebar_state="expanded")

TINTA, ROJO, GRIS, GRIS_CLARO, ROJO_CLARO = "#111111", "#b3261e", "#6b6b6b", "rgba(17,17,17,0.12)", "#f6e3e1"
ESCALA = [[0, "#f7f6f3"], [0.5, "#d9a5a0"], [1, ROJO]]
DIAS_SEMANA = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]

st.markdown("""
<style>
.block-container {padding-top: 4.2rem; padding-bottom: 3rem; max-width: 1400px;}
h1, h2, h3 {letter-spacing: -0.01em;}
.encabezado {display:flex; align-items:flex-end; gap:28px; flex-wrap:wrap; margin-bottom:6px;}
.encabezado .titulo {font-size:1.9rem; font-weight:800; line-height:1.1;}
.encabezado .sub {color:#6b6b6b; font-size:.95rem;}
.reloj {font-size:2.7rem; font-weight:800; font-variant-numeric:tabular-nums; line-height:1;}
.reloj-et {color:#6b6b6b; font-size:.8rem; text-transform:uppercase; letter-spacing:.06em;}
.kpis {display:grid; grid-template-columns:repeat(auto-fit, minmax(145px, 1fr)); gap:10px; margin:10px 0 18px;}
.kpi {background:#fff; border:1px solid #e6e3de; border-radius:10px; padding:12px 14px;}
.kpi .et {font-size:.76rem; color:#6b6b6b; text-transform:uppercase; letter-spacing:.05em;}
.kpi .v {font-size:1.9rem; font-weight:800; font-variant-numeric:tabular-nums; line-height:1.15;}
.kpi .d {font-size:.84rem; color:#444;}
.kpi.alerta {border-color:#b3261e; background:#fbf1f0;}
.kpi.alerta .v {color:#b3261e;}
.aviso {border-left:5px solid #111; background:#fff; border-radius:8px; padding:11px 14px; margin-bottom:9px;
        border-top:1px solid #ece9e4; border-right:1px solid #ece9e4; border-bottom:1px solid #ece9e4;}
.aviso.ahora {border-left-color:#b3261e; background:#fbf1f0;}
.aviso.bien {border-left-color:#9a9a9a;}
.aviso .n {font-size:.72rem; font-weight:700; letter-spacing:.07em; text-transform:uppercase; color:#6b6b6b;}
.aviso.ahora .n {color:#b3261e;}
.aviso .t {font-weight:700; font-size:1.02rem; margin:2px 0 3px;}
.aviso .d {font-size:.9rem; color:#333;}
.ticket {border:2px solid #111; border-radius:10px; padding:12px 16px; background:#fff; margin-top:10px;}
.ticket .num {font-size:1.5rem; font-weight:800;}
.ticket table {width:100%; margin-top:6px; font-size:.95rem;}
.ticket td {padding:2px 0;}
.ticket td.h {text-align:right; font-weight:700; font-variant-numeric:tabular-nums;}
.ticket .decir {margin-top:8px; padding-top:8px; border-top:1px dashed #bbb; font-size:.92rem;}
.puesto {font-size:.92rem; line-height:1.35;}
.puesto .p {font-weight:800; font-size:1.05rem;}
.puesto .estado-libre {color:#111; font-weight:700;}
.puesto .estado-ocupado {color:#b3261e; font-weight:700;}
.puesto .estado-cerrado {color:#9a9a9a; font-weight:700;}
.nota {color:#6b6b6b; font-size:.85rem;}
.chip {display:inline-block; padding:1px 8px; border-radius:20px; font-size:.78rem; border:1px solid #ccc; margin-right:4px;}
.chip.rojo {border-color:#b3261e; color:#b3261e;}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------- utilidades
def nombre_dia(fecha: str) -> str:
    f = pd.Timestamp(str(fecha).removeprefix(vivo.PREFIJO_REAL))
    return f"{DIAS_SEMANA[f.weekday()]} {f.day:02d}-{f.month:02d}-{f.year}"


def coma(x: float, dec: int = 1) -> str:
    return f"{x:.{dec}f}".replace(".", ",")


def hora(x) -> str:
    return a_hora(x) if pd.notna(x) else ""


def avisar(msg: str) -> None:
    """Guarda el mensaje para mostrarlo después de recargar la página (st.rerun lo borraría)."""
    st.session_state["_aviso"] = msg


def mostrar_aviso_pendiente() -> None:
    msg = st.session_state.pop("_aviso", None)
    if msg:
        st.toast(msg)


def mostrar(fig: go.Figure):
    fig.update_layout(separators=",.", font=dict(family="Source Sans Pro, sans-serif", color=TINTA))
    st.plotly_chart(fig, width="stretch")


def tabla(df: pd.DataFrame, decimales: int = 1, estilo=None, **kw):
    sty = df.style.format(precision=decimales, decimal=",", thousands=".", na_rep="")
    if estilo is not None:
        sty = estilo(sty)
    st.dataframe(sty, hide_index=True, width="stretch", **kw)


def kpis(items: list[tuple]):
    """items: (etiqueta, valor, detalle, alerta)."""
    celdas = "".join(
        f"<div class='kpi{' alerta' if a else ''}'><div class='et'>{html.escape(e)}</div>"
        f"<div class='v'>{html.escape(str(v))}</div><div class='d'>{html.escape(d)}</div></div>"
        for e, v, d, a in items)
    st.markdown(f"<div class='kpis'>{celdas}</div>", unsafe_allow_html=True)


def tarjeta_aviso(a):
    etiqueta = {"ahora": "Hacer ahora", "pronto": "Prepararse", "bien": "Todo en orden"}[a.nivel]
    st.markdown(f"<div class='aviso {a.nivel}'><div class='n'>{etiqueta}</div><div class='t'>{html.escape(a.titulo)}</div>"
                f"<div class='d'>{html.escape(a.detalle)}</div></div>", unsafe_allow_html=True)


def ejes_hora(fig: go.Figure, titulo_y: str, alto: int = 330, desde: float = 0) -> go.Figure:
    ticks = list(range(0, HORIZONTE_MIN + 1, 60))
    fig.update_layout(template="simple_white", height=alto, margin=dict(l=10, r=10, t=36, b=10),
                      legend=dict(orientation="h", y=1.12, x=0), hovermode="x unified", font=dict(color=TINTA))
    fig.update_xaxes(tickvals=ticks, ticktext=[a_hora(t) for t in ticks], range=[desde, JORNADA_MIN + 20])
    fig.update_yaxes(title=titulo_y, gridcolor="#ebebeb", showgrid=True, rangemode="tozero")
    return fig


def grafico_sala(pr, umbral: float, pasado=None, real=None, desde: float = 0) -> go.Figure:
    b = pr.banda
    x = np.arange(len(b["p50"]))
    d = int(pr.t0)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x[d:], y=b["p90"][d:], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x[d:], y=b["p10"][d:], fill="tonexty", fillcolor=GRIS_CLARO, line=dict(width=0),
                             name="Rango probable (8 de cada 10 días)"))
    fig.add_trace(go.Scatter(x=x[d:], y=b["p50"][d:], line=dict(color=TINTA, width=2.5), name="Lo más probable"))
    if pasado is not None:
        fig.add_trace(go.Scatter(x=pasado[0], y=pasado[1], line=dict(color=GRIS, width=2), name="Hasta ahora (registro)"))
    if real is not None:
        fig.add_trace(go.Scatter(x=x, y=real[: len(x)], line=dict(color=ROJO, width=1.2, dash="dot"),
                                 name="Lo que pasó (hospital virtual)"))
    fig.add_hline(y=umbral, line=dict(color=ROJO, width=1.5, dash="dash"),
                  annotation_text=f"Colapso ({coma(umbral, 0)} personas)", annotation_position="top right")
    fig.add_hline(y=SILLAS, line=dict(color=GRIS, width=1, dash="dot"),
                  annotation_text=f"{SILLAS} sillas", annotation_position="bottom right")
    if pr.t0 > 0:
        fig.add_vline(x=pr.t0, line=dict(color=GRIS, width=1))
    return ejes_hora(fig, "Personas en la sala", desde=desde)


def grafico_dotacion(tab: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Bar(x=tab["Franja"], y=tab["Puestos planificados"], name="Puestos planificados", marker_color="#cfcac3"))
    fig.add_trace(go.Bar(x=tab["Franja"], y=tab["Puestos necesarios"], name="Puestos necesarios", marker_color=TINTA))
    fig.add_trace(go.Scatter(x=tab["Franja"], y=tab["Recepción necesaria"], name="Recepción necesaria",
                             mode="lines+markers", line=dict(color=ROJO, width=2.5)))
    fig.add_trace(go.Scatter(x=tab["Franja"], y=tab["Recepción planificada"], name="Recepción planificada",
                             mode="lines", line=dict(color=ROJO, width=1.5, dash="dot")))
    fig.update_layout(template="simple_white", barmode="group", height=330, margin=dict(l=10, r=10, t=36, b=10),
                      legend=dict(orientation="h", y=1.14, x=0), yaxis_title="Personas")
    fig.update_xaxes(tickangle=-45)
    return fig


def mapa_calor(t: pd.DataFrame) -> go.Figure:
    filas = {"Uso de los puestos (%)": 100 * t["Uso de puestos"],
             "Personas en la sala / 14 sillas (%)": 100 * t["Personas en la sala (prom.)"] / SILLAS}
    z = np.vstack([v.to_numpy(float) for v in filas.values()])
    fig = go.Figure(go.Heatmap(z=z, x=t["Franja"], y=list(filas), colorscale=ESCALA, zmin=0, zmax=130,
                               text=np.round(z).astype(int), texttemplate="%{text}", colorbar=dict(title="%")))
    fig.update_layout(template="simple_white", height=210, margin=dict(l=10, r=10, t=10, b=10))
    fig.update_xaxes(tickangle=-45)
    return fig


def grafico_esperas(t: pd.DataFrame, a: str = "Llegada a ventanilla", b: str = "Ventanilla al puesto") -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Bar(x=t["Franja"], y=t[a], name="Hasta la ventanilla", marker_color=GRIS))
    fig.add_trace(go.Bar(x=t["Franja"], y=t[b], name="De la ventanilla al puesto", marker_color=TINTA))
    fig.update_layout(template="simple_white", barmode="stack", height=290, margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", y=1.15, x=0), yaxis_title="Minutos (promedio)")
    fig.update_xaxes(tickangle=-45)
    return fig


GLOSARIO = [
    ("Cerca de las 9:31", "Es la hora más probable. El sistema simula el resto del día muchas veces con lo anotado y la "
                          "agenda; la mitad de las veces pasa antes y la otra mitad después."),
    ("Entre 9:26 y 9:40", "En 8 de cada 10 simulaciones la hora cae dentro de ese rango. Si el rango es ancho, hay más "
                          "incertidumbre (por ejemplo, porque todavía no se sabe cuántos más llegarán)."),
    ("P90 (percentil 90)", "El tiempo que no supera 9 de cada 10 pacientes. Se usa en vez del promedio porque un promedio "
                           "de 8 minutos puede esconder a pacientes que esperan 30."),
    ("Personas necesarias", "La menor cantidad de personas en recepción o en los puestos con la que 9 de cada 10 pacientes "
                            "que llegan en esa media hora esperan menos que la meta (barra lateral)."),
    ("Sala llena", f"Las {SILLAS} sillas ocupadas, contando pacientes y acompañantes."),
    ("Colapso", "El nivel en que el personal marca la sala como colapsada. El sistema lo aprende de esos toques."),
    ("Personas en la sala", "Pacientes que esperan más sus acompañantes. Los acompañantes que anota recepción se usan tal "
                            "cual; los demás se estiman según la edad y el examen del paciente."),
    ("Por confirmar", "El paciente sacó número pero aún no pasa por ventanilla: todavía no se sabe a qué viene. Para "
                      "estimar sus horas, el sistema supone lo más probable (la cita más cercana a su llegada, o un "
                      "examen de sangre si es urgencia) y lo corrige al confirmar."),
    ("Capacidad ociosa", "Personas que sobran en un tramo: la espera igual queda dentro de la meta sin ellas."),
]


# --------------------------------------------------------------------- datos y modelo
db.asegurar()
N_HISTORIA = len(db.leer("dias").query("conjunto == 'historia'"))
FUTUROS = db.leer("dias").query("conjunto == 'futuro'")["fecha"].tolist()


def clave_datos() -> tuple:
    dias = db.leer("dias")
    return tuple(dias.loc[dias["cerrado"] == 1, "fecha"]), len(db.leer("marcas"))


@st.cache_resource(show_spinner="Calibrando el modelo con el registro...")
def modelo_calibrado(n_historia: int, clave: tuple) -> Modelo:
    d = db.datos_entrenamiento(n_historia)
    if not len(d["agenda"]):
        return Modelo.solo_prior()
    return Modelo.ajustar(d["agenda"], d["registro"], d["conteos"], d["marcas"])


with st.sidebar:
    st.markdown("### Sala de toma de muestras")
    st.caption("Prueba de concepto del Módulo Integrador INF-421. Todos los pacientes son virtuales.")
    fecha_vivo = st.selectbox("Día de la demostración", FUTUROS, format_func=nombre_dia, key="fecha")
    st.divider()
    st.markdown("**Metas de espera** (9 de cada 10 pacientes)")
    meta_v = st.slider("Hasta que lo llamen a ventanilla (min)", 3, 20, ESPERA_VENTANILLA_ACEPTABLE)
    meta_p = st.slider("De la ventanilla al puesto (min)", 3, 20, ESPERA_PUESTO_ACEPTABLE)
    st.divider()
    n_hist = st.slider("Días de registro con que aprendió el modelo", 0, N_HISTORIA, N_HISTORIA,
                       help="No hay datos reales: el modelo parte con supuestos y aprende de cada día registrado. "
                            "Con 0 días usa solo los supuestos iniciales.")
    modelo = modelo_calibrado(n_hist, clave_datos())


@st.cache_data(show_spinner="Calculando tiempos y recomendaciones...", max_entries=40)
def calcular_vivo(fecha: str, t: float, firma: tuple, n_historia: int, mv: int, mp: int, _clave: tuple):
    mod = modelo_calibrado(n_historia, _clave)
    agenda = db.leer("agenda", fecha)
    servicio = db.servicio(fecha)
    r = vivo.registro(fecha)
    # quien aún no pasa por ventanilla no dice a qué viene: el modelo supone lo más probable
    r_mod = suponer_sin_confirmar(r, agenda, mod, t)
    est = Estado(t0=t, registro=r_mod)
    pr = pronosticar(mod, agenda, servicio, 30, semilla=5, estado=est)
    dot = dotacion_necesaria(mod, agenda, servicio, est, mv, mp, replicas=10, horizonte=4,
                             sala_max=mod.ocupacion.umbral)
    cambia = dot.puestos != servicio.puestos_por_franja() or dot.ventanillas != servicio.ventanillas_por_franja()
    pr_plan = None
    if cambia:
        s2 = dataclasses.replace(servicio, plan_puestos=tuple(dot.puestos), plan_ventanillas=tuple(dot.ventanillas))
        pr_plan = pronosticar(mod, agenda, s2, 30, semilla=5, estado=est)
    personas = mod.ocupacion.estimar_personas(r_mod, t) if len(r) else 0.0
    lista = avisos(dot, pr, pr_plan, r, t, personas, mv, mp)
    ep = estado_puestos(mod, r_mod, servicio, t)
    senales = rigor.detectar(r, t, referencia_dia(fecha, n_historia, _clave), mod) if t >= 20 and len(r) else []
    return pr, dot, pr_plan, personas, lista, ep, cambia, r_mod, senales


@st.cache_data(show_spinner=False, max_entries=20)
def referencia_dia(fecha: str, n_historia: int, _clave: tuple):
    """Cuántos pacientes y urgencias espera el modelo en cada hora del día, antes de abrir. Con esto
    el detector sabe si el día se está saliendo de lo aprendido."""
    mod = modelo_calibrado(n_historia, _clave)
    return rigor.referencia(mod, db.leer("agenda", fecha), db.servicio(fecha), replicas=200)


def firma_registro(r: pd.DataFrame, servicio: Servicio) -> tuple:
    tiempos = r[["llegada", "llamado_v", "confirmacion", "llamado1", "fin1", "llamado2", "fin2"]].to_numpy(float)
    return len(r), float(np.nansum(tiempos)), tuple(servicio.puestos_por_franja()), tuple(servicio.ventanillas_por_franja())


def donde_esta(v) -> str:
    curva = v["tipo"] == "Curva de glucosa"
    if pd.isna(v["llamado_v"]):
        return "Esperando ventanilla"
    if pd.isna(v["confirmacion"]):
        return "En ventanilla"
    if pd.isna(v["llamado1"]):
        return "Esperando el puesto"
    if pd.isna(v["fin1"]):
        return f"En el puesto {int(v['puesto1'])}"
    if curva and pd.isna(v["llamado2"]):
        return "Entre las dos tomas"
    if curva and pd.isna(v["fin2"]):
        return f"En el puesto {int(v['puesto2'])} (2.ª toma)"
    return "Atendido"


# --------------------------------------------------------------------- 1. recepción
VELOCIDADES = {"Pausa": None, "Normal": (5, 15), "Rápida": (15, 15)}   # (minutos simulados, cada tantos segundos)


@st.fragment(run_every=5)
def reloj_automatico(fecha: str):
    """La simulación avanza sola mientras esta pestaña está abierta."""
    vel = VELOCIDADES.get(st.session_state.get("velocidad", "Normal"))
    if vel and vivo.avance_automatico(fecha, *vel):
        st.rerun(scope="app")


def _minutos_reloj() -> float:
    ahora = datetime.now()
    return ahora.hour * 60 + ahora.minute + ahora.second / 60 - 8 * 60


def ahora_real() -> float:
    """Minutos desde las 8:00 con la hora del computador (o la hora elegida para probar)."""
    return _minutos_reloj() + st.session_state.get("desfase_real", 0.0)


@st.fragment(run_every=20)
def refresco_real(minuto: int):
    """La pestaña de uso real se actualiza sola cada minuto."""
    if int(ahora_real()) != minuto:
        st.rerun(scope="app")


def pagina_simulacion():
    pagina_sala(real=False)


def pagina_real():
    pagina_sala(real=True)


def controles_simulacion(fecha, t, cerrado):
    st.caption("Demostración con pacientes virtuales: llegan, esperan y se atienden solos, y responden a la dotación "
               "que se aplique. Se puede anotar a mano encima de ellos.")
    b = st.columns(5)
    for col, (et, m) in zip(b[:3], [("+5 min", 5), ("+15 min", 15), ("+1 hora", 60)]):
        if col.button(et, disabled=cerrado or t >= JORNADA_MIN, width="stretch"):
            vivo.avanzar(fecha, t + m); st.rerun()
    if b[3].button("Cerrar día", disabled=cerrado, width="stretch", help="Termina el día y lo suma al aprendizaje"):
        vivo.cerrar_dia(fecha); st.cache_resource.clear(); st.cache_data.clear(); st.rerun()
    if b[4].button("Reiniciar", width="stretch", help="Vuelve a las 8:00 con la dotación original"):
        vivo.reiniciar_dia(fecha); st.cache_data.clear()
        for k in ("ultimo", "ultimo_ticket"):
            st.session_state.pop(k, None)
        st.rerun()
    vel = st.segmented_control("Avance automático", list(VELOCIDADES), default="Normal", key="velocidad",
                               help="Normal: 5 minutos del día cada 15 segundos (la jornada dura unos 25 minutos). "
                                    "Rápida: 15 minutos cada 15 segundos. Al terminar la jornada, el día vuelve a empezar.")
    if vel and VELOCIDADES[vel]:
        st.caption(f"Avanza solo: {VELOCIDADES[vel][0]} minutos del día cada {VELOCIDADES[vel][1]} segundos.")
    with st.popover("Provocar un imprevisto", disabled=cerrado or t >= JORNADA_MIN - 30):
        st.caption("Prueba de rigor en vivo (sugerencia del profesor del 25-11): llegan urgencias que el modelo no "
                   "esperaba. Al avanzar el reloj aparecen en el tótem y el detector debería avisar que el día se sale "
                   "de lo aprendido. Reiniciar las quita.")
        cual = st.radio("Imprevisto", list(vivo.IMPREVISTOS), label_visibility="collapsed")
        if st.button("Provocar", type="primary"):
            n = vivo.provocar_imprevisto(fecha, t, *vivo.IMPREVISTOS[cual])
            st.cache_data.clear(); avisar(f"Imprevisto en camino: {n} urgencias"); st.rerun()
    if not cerrado:
        reloj_automatico(fecha)


def controles_real(fecha, cerrado):
    st.caption("Uso real: sin pacientes virtuales y con la hora del computador. Cada número es una persona de verdad. "
               "Se guarda aparte de la simulación y, al cerrar el día, el modelo aprende de él.")
    b = st.columns(2)
    if b[0].button("Cerrar el día", disabled=cerrado, width="stretch",
                   help="Termina el día y lo suma a lo que aprende el modelo"):
        vivo.cerrar_dia_real(fecha); st.cache_resource.clear(); st.cache_data.clear()
        avisar("Día cerrado: el modelo lo usará para aprender"); st.rerun()
    with b[1].popover("Borrar lo de hoy", width="stretch"):
        st.caption("Borra todo lo registrado hoy en esta pestaña (por ejemplo, después de practicar).")
        if st.button("Sí, borrar", type="primary"):
            vivo.borrar_dia_real(fecha); st.cache_resource.clear(); st.cache_data.clear()
            for k in ("ultimo", "ultimo_ticket"):
                st.session_state.pop(k, None)
            avisar("Registro de hoy borrado"); st.rerun()


def ajustes_real(fecha, servicio, agenda):
    with st.expander("Probar a otra hora"):
        st.caption("Para practicar o presentar fuera del horario de atención (8:00 a 16:30): el reloj parte en la "
                   "hora elegida y sigue avanzando en tiempo real.")
        c1, c2, c3 = st.columns([2, 1, 1])
        h = c1.time_input("Hora", dtime(9, 0), step=300, label_visibility="collapsed")
        if c2.button("Usar esta hora", width="stretch"):
            st.session_state["desfase_real"] = (h.hour * 60 + h.minute - 8 * 60) - _minutos_reloj()
            st.rerun()
        if c3.button("Hora real", width="stretch", disabled="desfase_real" not in st.session_state):
            st.session_state.pop("desfase_real", None); st.rerun()
    with st.expander("Turno de hoy y agenda del día"):
        c = st.columns(3)
        pm = c[0].number_input("Puestos hasta las 10:00", 1, 7, int(servicio.puestos_manana))
        pt = c[1].number_input("Puestos desde las 10:00", 1, 7, int(servicio.puestos_tarde))
        nv = c[2].number_input("Ventanillas", 1, 3, int(servicio.n_ventanillas))
        st.caption("Quién está en cada puesto (nombre o código). Con esto el modelo aprende qué tan rápida es cada una.")
        cols = st.columns(7)
        funcs = [cols[k].text_input(f"Puesto {k + 1}", servicio.funcionarias[k] if k < len(servicio.funcionarias)
                                    else f"Puesto {k + 1}") for k in range(7)]
        if st.button("Guardar turno"):
            vivo.guardar_turno(fecha, pm, pt, nv, funcs); st.cache_data.clear()
            avisar("Turno guardado"); st.rerun()
        st.divider()
        st.markdown(f"**Agenda del día** (opcional) · {len(agenda)} citas cargadas")
        st.caption("Planilla CSV con las columnas hora, examen, edad y programa. Con la agenda, la ventanilla elige la "
                   "cita y el modelo estima cuántos más van a llegar y a qué hora. Sin agenda, la ventanilla anota la "
                   "hora de la cita a mano y el modelo solo cuenta a los que ya llegaron.")
        ejemplo = pd.DataFrame({"hora": ["08:00", "08:05", "08:10"],
                                "examen": ["Sangre en ayuno", "Sangre", "Curva de glucosa"],
                                "edad": ["Adulto mayor (65+)", "Adulto (15-64)", "Niño (0-14)"],
                                "programa": ["Oncología", "Lista de espera", "Trasplante"]})
        st.download_button("Descargar planilla de ejemplo", ejemplo.to_csv(index=False).encode("utf-8-sig"),
                           "agenda_ejemplo.csv", "text/csv")
        archivo = st.file_uploader("Cargar agenda", type="csv", label_visibility="collapsed")
        if archivo is not None and st.button("Cargar esta agenda", type="primary"):
            n, problemas = vivo.cargar_agenda(fecha, pd.read_csv(archivo))
            for p_ in problemas[:5]:
                st.error(p_)
            if n:
                st.cache_data.clear(); avisar(f"Agenda cargada: {n} citas"); st.rerun()


def pagina_sala(real: bool):
    mostrar_aviso_pendiente()
    if real:
        fecha = vivo.clave_real(date.today())
        vivo.asegurar_dia_real(fecha)
        t = ahora_real()
    else:
        fecha = fecha_vivo
        t = vivo.reloj(fecha)
    cerrado = bool(db.leer("dias", fecha)["cerrado"].iloc[0])
    titulo = "Ventanilla: uso real" if real else "Simulación de la sala"
    c1, c2 = st.columns([4, 5])
    c1.markdown(f"<div class='encabezado'><div><div class='titulo'>{titulo}</div>"
                f"<div class='sub'>{nombre_dia(fecha)}</div></div>"
                f"<div><div class='reloj-et'>Hora</div><div class='reloj'>{a_hora(max(t, 0))}</div></div></div>",
                unsafe_allow_html=True)
    with c2:
        if real:
            controles_real(fecha, cerrado)
        else:
            controles_simulacion(fecha, t, cerrado)
    agenda = db.leer("agenda", fecha)
    servicio = db.servicio(fecha)
    if real:
        ajustes_real(fecha, servicio, agenda)
    if cerrado:
        st.info("Este día está cerrado y ya forma parte de lo que aprendió el modelo. "
                + ("Para practicar de nuevo, usa \"Borrar lo de hoy\"." if real else
                   "Usa Reiniciar para repetir la demostración."))
        return
    if real:
        if not 0 <= t <= JORNADA_MIN:
            st.warning("Fuera del horario de atención (8:00 a 16:30). Para practicar o presentar ahora, usa "
                       "\"Probar a otra hora\".")
            return
        refresco_real(int(t))

    r = vivo.registro(fecha)
    t_calc = float(np.ceil(t)) if real else t       # en uso real se recalcula una vez por minuto
    pr, dot, pr_plan, personas, lista, ep, cambia, r_mod, senales = calcular_vivo(fecha, t_calc, firma_registro(r, servicio), n_hist,
                                                                   meta_v, meta_p, clave_datos())
    ahora = vivo.resumen_ahora(r)
    k = min(int(t // 30), N_FRANJAS - 1)
    abiertos_p, abiertas_v = servicio.puestos_por_franja()[k], servicio.ventanillas_por_franja()[k]
    agend, urg = (pr.sondas.get(x, np.array([np.nan])) for x in ("agendado", "urgencia"))
    if len(agenda):
        mezcla = agenda["tipo"].value_counts(normalize=True).to_dict()
    elif r["tipo"].notna().any():
        mezcla = r["tipo"].dropna().value_counts(normalize=True).to_dict()
    else:
        mezcla = {"Sangre": 1.0}
    at30 = pr.atenciones(t_calc, t_calc + 30)
    kpis([
        ("Personas en la sala", f"{coma(personas, 0)}", f"de {SILLAS} sillas, con acompañantes", personas >= SILLAS),
        ("Esperando ventanilla", ahora["por_ventanilla"], f"{ahora['en_ventanilla']} en ventanilla, {abiertas_v} abiertas", False),
        ("Esperando el puesto", ahora["esperando_puesto"], f"{ahora['en_puesto']} en los puestos, {abiertos_p} abiertos", False),
        ("Si llega alguien ahora", f"{coma(np.nanmedian(agend), 0)} min",
         f"hasta el puesto con hora; urgencia {coma(np.nanmedian(urg), 0)} min", np.nanmedian(agend) > meta_v + meta_p),
        ("Próximos 30 minutos", f"{int(np.median(at30))}",
         f"tomas que se alcanzan a hacer (caben {int(capacidad_maxima(modelo, servicio, t, t + 30, mezcla))})", False),
        ("Atendidos hoy", ahora["atendidos"], "con la toma terminada", False),
    ])

    izq, der = st.columns([2, 3], gap="large")
    with izq:
        panel_totem(fecha, t, real)
        panel_ventanilla(fecha, t, servicio, agenda, r, abiertas_v, real)
        tarjeta_paciente(r, pr, t)
    with der:
        st.markdown("#### Recomendaciones para el personal")
        aviso_imprevisto(fecha, t, servicio, senales)
        for a in lista:
            tarjeta_aviso(a)
        if cambia and any(a.aplicar for a in lista):
            if st.button("Aplicar la dotación recomendada desde ahora", type="primary"):
                vivo.aplicar_plan(fecha, t, dot.puestos, dot.ventanillas)
                st.cache_data.clear(); avisar("Dotación aplicada: el resto del día usa el nuevo plan"); st.rerun()
        with st.expander("Plan de las próximas 2 horas, franja por franja"):
            tb = dot.tabla
            tabla(pd.DataFrame({
                "Franja": tb["Franja"], "Llegarán": tb["Llegarán (aprox.)"].round(0).astype(int),
                "Recepción (hay / hace falta)": tb["Recepción planificada"].astype(str) + " / " + tb["Recepción necesaria"].astype(str),
                "Puestos (hay / hace falta)": tb["Puestos planificados"].astype(str) + " / " + tb["Puestos necesarios"].astype(str),
                "Espera ventanilla, P90 (con lo que hay)": tb["Espera ventanilla con lo planificado (P90)"],
                "Espera puesto, P90 (con lo que hay)": tb["Espera puesto con lo planificado (P90)"],
            }), decimales=0)
            st.caption("P90: lo que no supera 9 de cada 10 pacientes que llegan en esa franja.")

    st.markdown("#### Filas: quién sigue")
    panel_filas(r, pr, t)

    st.markdown("#### Puestos")
    panel_puestos(fecha, t, servicio, ep)

    with st.expander("Todos los pacientes en la sala"):
        panel_pacientes(r, pr, t)

    st.markdown("#### Cómo va a estar la sala")
    g1, g2 = st.columns([3, 1])
    with g1:
        xs = np.arange(0, int(t) + 1, 2)
        pasado = (xs, np.array([modelo.ocupacion.estimar_personas(r_mod, x) for x in xs])) if len(r) else None
        mostrar(grafico_sala(pr, modelo.ocupacion.umbral, pasado=pasado))
    with g2:
        st.markdown("**¿Cómo está la sala ahora?**")
        st.caption("Un toque cada media hora. Con estos toques el modelo aprende cuántos acompañantes trae cada tipo de "
                   "paciente y desde cuántas personas el personal siente la sala colapsada.")
        for nivel, texto in zip(NIVELES, ["Normal", "Llena (sin sillas libres)", "Colapsada"]):
            if st.button(texto, key=f"marca_{nivel}", width="stretch"):
                vivo.marcar_estado(fecha, t, nivel); st.toast("Toque guardado")
        with st.popover("Conteo o sensor (opcional)", width="stretch"):
            n = st.number_input("Personas contadas", 0, 120, 0)
            if st.button("Guardar conteo"):
                vivo.registrar_conteo(fecha, t, int(n)); st.toast("Conteo guardado")

    with st.expander("Qué significa cada número"):
        for t_, d_ in GLOSARIO:
            st.markdown(f"**{t_}.** {d_}")


def aviso_imprevisto(fecha, t, servicio, senales):
    """El detector de la prueba de rigor, en el panel: el modelo dice cuándo ya no puede predecir."""
    sobre = [x for s_, x in senales if s_ == "sobrecarga"]
    holgura = [x for s_, x in senales if s_ == "holgura"]
    if sobre:
        st.markdown("<div class='aviso ahora'><div class='n'>El día se sale de lo aprendido</div>"
                    "<div class='t'>Las horas que da el panel pueden quedarse cortas: prepararse para lo peor</div>"
                    f"<div class='d'>{'<br>'.join(html.escape(x) for x in sobre)}.<br>Modo por defecto: abrir todos los "
                    "puestos y ventanillas disponibles, decirle a cada paciente la hora más tardía de su rango y no "
                    "recomendar que salgan de la sala, hasta que pase una hora sin señales.</div></div>",
                    unsafe_allow_html=True)
        tope = min(len(servicio.funcionarias), 7)
        if st.button("Pasar a modo por defecto: abrir todo desde ahora", type="primary"):
            vivo.aplicar_plan(fecha, t, [tope] * N_FRANJAS, [rigor.VENTANILLAS_MAX] * N_FRANJAS)
            st.cache_data.clear(); avisar("Modo por defecto: todos los puestos y ventanillas abiertos"); st.rerun()
    elif holgura:
        st.markdown("<div class='aviso bien'><div class='n'>El día se sale de lo aprendido</div>"
                    "<div class='t'>Llega menos gente de lo esperado: las esperas reales serán más cortas</div>"
                    f"<div class='d'>{'<br>'.join(html.escape(x) for x in holgura)}.</div></div>", unsafe_allow_html=True)


def panel_totem(fecha, t, real=False):
    st.markdown("#### 1. Tótem: llega un paciente")
    st.caption("Saca su número. Todavía no se sabe a qué viene: eso se anota en la ventanilla.")
    c1, c2 = st.columns(2)
    for col, (texto, urg) in zip((c1, c2), [("Número con hora", False), ("Número de urgencia", True)]):
        if col.button(texto, width="stretch", key=f"totem_{urg}"):
            idv, msg = (vivo.sacar_numero_real if real else vivo.sacar_numero)(fecha, t, urg)
            if idv is not None:
                st.session_state["ultimo_ticket"] = (fecha, msg)
            avisar(msg); st.rerun()
    ticket = st.session_state.get("ultimo_ticket")
    if ticket and ticket[0] == fecha:
        st.markdown(f"Último número entregado: **{ticket[1]}**")


def panel_ventanilla(fecha, t, servicio, agenda, r, abiertas_v, real=False):
    st.markdown("#### 2. Ventanilla")
    cola = vivo.fila_ventanilla(r, t)
    atendiendo = vivo.en_ventanilla(r)
    sig = f"; sigue el número {int(cola['numero'].iloc[0])}" if len(cola) else ""
    st.caption(f"{abiertas_v} {'abierta' if abiertas_v == 1 else 'abiertas'} · {len(atendiendo)} atendiendo · "
               f"{len(cola)} en la fila{sig}.")
    lleno = len(atendiendo) >= abiertas_v
    if st.button("Llamar número", width="stretch", disabled=cola.empty or lleno,
                 type="primary" if atendiendo.empty else "secondary",
                 help="Todas las ventanillas están atendiendo: confirma a alguien primero" if lleno else None):
        avisar(vivo.llamar_ventanilla(fecha, t, servicio)); st.rerun()
    if atendiendo.empty:
        return
    nums = {int(x.numero): int(x.id_visita) for x in atendiendo.itertuples()}
    elegido = next(iter(nums))
    if len(nums) > 1:
        elegido = st.segmented_control("En ventanilla", list(nums), default=elegido, key="vent_sel",
                                       format_func=lambda n: f"N.º {n}") or elegido
    idv = nums[elegido]
    v = atendiendo[atendiendo["id_visita"] == idv].iloc[0]
    orden = (vivo.orden_del_paciente(fecha, idv) if not real else
             {"urgencia": bool(v["urgencia"]), "id_agenda": None, "grupo": None, "tipo": None, "programa": None})
    with st.container(border=True):
        st.markdown(f"**Número {elegido}** · sacó número {'de urgencia' if v['urgencia'] else 'con hora'} · "
                    f"llamado a las {hora(v['llamado_v'])}")
        st.caption("Se anota lo que dice la orden del paciente. La cita se busca por su RUT en la agenda del hospital; "
                   "el panel no guarda el RUT ni el nombre, solo el número."
                   + ("" if real else " En la simulación viene precargado con la orden del paciente virtual."))
        tipo_p = st.segmented_control("Paciente", ["Con hora", "Urgencia"], key=f"vt_tipo_{idv}",
                                      default="Urgencia" if orden["urgencia"] else "Con hora")
        id_cita = grupo = tipo = programa = hora_cita = None
        if tipo_p == "Con hora" and not len(agenda):
            st.caption("No hay agenda cargada: anota la hora de la cita y lo que dice la orden.")
            h = st.time_input("Hora de la cita", value=None, step=300, key=f"vt_hora_{idv}")
            hora_cita = h.hour * 60 + h.minute - 8 * 60 if h is not None else None
            tipo = st.pills("A qué viene", TIPOS, key=f"vt_ex_{idv}")
            grupo = st.pills("Edad", GRUPOS, key=f"vt_ed_{idv}")
            programa = st.pills("Programa", PROGRAMAS, key=f"vt_pr_{idv}")
        elif tipo_p == "Urgencia":
            tipo = st.pills("A qué viene", TIPOS, key=f"vt_ex_{idv}",
                            default=orden["tipo"] if orden["urgencia"] else "Sangre")
            grupo = st.pills("Edad", GRUPOS, key=f"vt_ed_{idv}", default=orden["grupo"])
            programa = st.pills("Programa", PROGRAMAS, key=f"vt_pr_{idv}", default=orden["programa"])
        elif tipo_p == "Con hora":
            tomadas = set(r.loc[r["confirmacion"].notna(), "id_agenda"].dropna().astype(int))
            pend = agenda[~agenda["id_agenda"].isin(tomadas)].copy()
            pend["dist"] = (pend["hora_agendada"] - t).abs()
            cerca = pend.sort_values("dist").head(25)
            if orden["id_agenda"] is not None and orden["id_agenda"] not in set(cerca["id_agenda"]):
                cerca = pd.concat([cerca, pend[pend["id_agenda"] == orden["id_agenda"]]])
            cerca = cerca.sort_values("hora_agendada")
            opciones = {int(f.id_agenda): f"{a_hora(f.hora_agendada)} · {f.tipo} · {f.grupo.split(' (')[0]} · {f.programa}"
                        for f in cerca.itertuples()}
            lista_ids = list(opciones)
            pos = lista_ids.index(orden["id_agenda"]) if orden["id_agenda"] in opciones else 0
            id_cita = st.selectbox("Cita", lista_ids, index=pos, format_func=opciones.get, key=f"vt_cita_{idv}") \
                if opciones else None
        acomp = st.segmented_control("Acompañantes que se ven (opcional)", ["0", "1", "2", "3"], key=f"vt_ac_{idv}",
                                     help="Nunca se le pregunta al paciente. Si no se anota, el sistema lo estima.")
        sin_agenda = tipo_p == "Con hora" and not len(agenda)
        listo = ((tipo_p == "Con hora" and id_cita is not None)
                 or ((tipo_p == "Urgencia" or sin_agenda) and all([tipo, grupo, programa])
                     and (hora_cita is not None or not sin_agenda)))
        if st.button("Confirmar", type="primary", width="stretch", disabled=not listo, key=f"vt_ok_{idv}"):
            msg = vivo.confirmar(fecha, t, idv, tipo_p == "Urgencia", id_cita, grupo, tipo, programa,
                                 int(acomp) if acomp is not None else None, agenda, hora_cita=hora_cita)
            if msg.startswith("Número") and "confirmado" in msg:
                st.session_state["ultimo"] = idv
                avisar(msg); st.rerun()
            else:
                st.error(msg)


def tarjeta_paciente(r, pr, t):
    ultimo = st.session_state.get("ultimo")
    if ultimo is None or not len(r) or not (r["id_visita"] == ultimo).any():
        return
    v = r[r["id_visita"] == ultimo].iloc[0]
    if pd.isna(v["confirmacion"]):
        return
    pp = pr.por_paciente.set_index("id")
    clave = f"v{int(ultimo)}"
    curva = v["tipo"] == "Curva de glucosa"
    fin = v["fin2"] if curva else v["fin1"]
    e = pp.loc[clave] if clave in pp.index else None
    if pd.isna(fin) and e is None:
        return
    # lo que ya ocurrió se muestra con la hora del registro; lo que falta, con la estimación
    filas = [("Confirmó en ventanilla a las", hora(v["confirmacion"]))]
    if pd.notna(v["llamado1"]):
        filas.append(("Lo llamaron al puesto a las", hora(v["llamado1"])))
    else:
        filas += [("Lo llaman al puesto cerca de las", hora(e["llamado"])),
                  ("Rango probable", f"{hora(e['llamado_p10'])} a {hora(e['llamado_p90'])}")]
    if curva:
        filas.append(("Segunda toma de la curva", hora(v["llamado2"]) if pd.notna(v["llamado2"]) else
                      ("cerca de las " + hora(e["llamado2"]) if e is not None else "")))
    if pd.notna(fin):
        filas.append(("Salió a las", hora(fin)))
        decir = "Ya terminó su toma."
    else:
        filas.append(("Sale cerca de las", hora(e["salida"])))
        if pd.isna(v["llamado1"]):
            faltan = max(1, round(e["llamado"] - t))
            decir = (f"“Lo van a llamar en {'1 minuto' if faltan == 1 else f'unos {faltan} minutos'}; "
                     f"debería estar listo cerca de las {hora(e['salida'])}.”")
        elif curva and pd.notna(v["fin1"]) and pd.isna(v["llamado2"]):
            decir = (f"“Su segunda toma es cerca de las {hora(e['llamado2'])}; "
                     f"debería estar listo cerca de las {hora(e['salida'])}.”")
        else:
            decir = "Está en el puesto ahora."
    filas_html = "".join(f"<tr><td>{a}</td><td class='h'>{b}</td></tr>" for a, b in filas)
    chips = (f"<span class='chip'>{html.escape(v['tipo'])}</span><span class='chip'>{html.escape(str(v['grupo']).split(' (')[0])}</span>"
             f"<span class='chip{' rojo' if v['programa'] in INMUNODEPRIMIDOS else ''}'>{html.escape(str(v['programa']))}</span>")
    st.markdown(f"<div class='ticket'><div class='num'>Número {int(v['numero'])}</div>{chips}<table>{filas_html}</table>"
                f"<div class='decir'><b>Qué decirle:</b> {decir}</div></div>", unsafe_allow_html=True)


def _lugar(k: int) -> str:
    return "Siguiente" if k == 0 else f"{k + 1}.º"


def panel_filas(r, pr, t):
    pp = pr.por_paciente.set_index("id")

    def est(df, col):
        ids = "v" + df["id_visita"].astype(int).astype(str)
        return [hora(pp.loc[i, col]) if i in pp.index else "" for i in ids]

    c1, c2 = st.container(), st.container()
    with c1:
        st.markdown("**Esperan la ventanilla**")
        cola = vivo.fila_ventanilla(r, t)
        if cola.empty:
            st.caption("Nadie esperando.")
        else:
            tabla(pd.DataFrame({
                "Lugar": [_lugar(k) for k in range(len(cola))], "Número": cola["numero"].astype(int),
                "Sacó número": np.where(cola["urgencia"], "Urgencia", "Con hora"),
                "Llegó": cola["llegada"].map(hora), "Lleva": (t - cola["llegada"]).round(0).astype(int).astype(str) + " min",
                "Lo llaman cerca de": est(cola, "ventanilla"),
            }), height=min(420, 38 + 35 * len(cola)))
        st.caption("Orden: urgencias primero; después, por orden de llegada. Aún no se sabe a qué viene cada uno.")
    with c2:
        st.markdown("**Esperan un puesto** (ya confirmados en ventanilla)")
        cola = vivo.fila_puestos(r, t)
        listos, curva = cola[cola["_p"] < 3], cola[cola["_p"] == 3]
        if listos.empty:
            st.caption("Nadie esperando un puesto.")
        else:
            vista = pd.DataFrame({
                "Lugar": [_lugar(k) for k in range(len(listos))], "Número": listos["numero"].astype(int),
                "Examen": np.where(listos["_etapa"] == 2, "Curva (2.ª toma)", listos["tipo"]),
                "Edad": listos["grupo"].astype(str).str.split(" (", regex=False).str[0],
                "Programa": listos["programa"],
                "Su hora": np.where(listos["urgencia"], "Urgencia", listos["hora_agendada"].map(hora)),
                "Prioridad": np.select([listos["_p"] == 0, listos["_p"] == 1, listos["hora_agendada"] > t],
                                       ["Urgencia", "2.ª toma (hora fija)", "Llegó antes de su hora"], "Le toca"),
                "Lleva": (t - listos["llegada"]).round(0).astype(int).astype(str) + " min",
                "Lo llaman cerca de": [a if e == 1 else b for e, a, b in
                                       zip(listos["_etapa"], est(listos, "llamado"), est(listos, "llamado2"))],
                "Sale cerca de": est(listos, "salida"),
            })
            tabla(vista, estilo=_resaltar_programa, height=min(420, 38 + 35 * len(vista)))
        if len(curva):
            st.caption("Curva de glucosa entre las dos tomas: " + ", ".join(
                f"n.º {int(x.numero)} (2.ª toma desde las {hora(x.fin1 + ESPERA_CURVA_MIN)})" for x in curva.itertuples()))
        st.caption("Orden: urgencias; después, la segunda toma de la curva (tiene hora fija); después, cada uno según "
                   "la hora de su cita (si llegó atrasado, desde que confirmó). Quien llegó antes de su hora pasa antes "
                   "solo si queda un puesto libre sin nadie a quien ya le toque. En rojo, Oncología o Trasplante "
                   "(inmunodeprimidos).")


def _resaltar_programa(sty):
    def fila(row):
        ri = row["Programa"] in INMUNODEPRIMIDOS
        return [f"color: {ROJO}; font-weight: 600" if (ri and c == "Programa") else "" for c in row.index]
    return sty.apply(fila, axis=1)


def panel_puestos(fecha, t, servicio, ep):
    cols = st.columns(4) + st.columns(4)     # dos filas de cuatro tarjetas
    for i, (_, f) in enumerate(ep.iterrows()):
        col = cols[i] if i < len(cols) else st.columns(1)[0]
        with col.container(border=True):
            p = int(f["Puesto"])
            if f["Estado"] == "Atendiendo":
                txt = (f"<span class='estado-ocupado'>Atendiendo n.º {int(f['Número'])}</span><br>{html.escape(f['Examen'])}<br>"
                       f"libre en ~{coma(f['Se libera en (min)'], 0)} min")
            elif f["Estado"] == "Libre":
                txt = "<span class='estado-libre'>Libre</span><br>&nbsp;<br>&nbsp;"
            else:
                txt = "<span class='estado-cerrado'>Cerrado</span><br>&nbsp;<br>&nbsp;"
            st.markdown(f"<div class='puesto'><div class='p'>Puesto {p}</div><span class='nota'>{html.escape(f['Funcionaria'])}</span>"
                        f"<br>{txt}</div>", unsafe_allow_html=True)
            if f["Estado"] == "Atendiendo":
                if st.button("Terminó", key=f"fin_{p}", width="stretch"):
                    avisar(vivo.terminar(fecha, t, p)); st.rerun()
            elif f["Estado"] == "Libre":
                if st.button("Llamar al siguiente", key=f"ll_{p}", width="stretch"):
                    avisar(vivo.llamar_puesto(fecha, t, servicio, p)); st.rerun()
    st.caption("Cada evento es un clic y queda en el registro con su hora. \"Libre en\" es lo más probable según el examen y "
               "lo que suele demorar esa funcionaria. \"Llamar al siguiente\" llama al primero de la fila de los puestos.")


def panel_pacientes(r, pr, t):
    if not len(r):
        st.caption("Todavía no llega nadie.")
        return
    curva = r["tipo"] == "Curva de glucosa"
    dentro = r[np.where(curva, r["fin2"].isna(), r["fin1"].isna())].copy()
    if not len(dentro):
        st.caption("No hay pacientes en la sala.")
        return
    pp = pr.por_paciente.set_index("id")
    dentro["id"] = "v" + dentro["id_visita"].astype(int).astype(str)
    dentro = dentro.join(pp, on="id", rsuffix="_p")
    entre = dentro["llamado1"].notna()
    cuando = np.where(entre, dentro["llamado2_p"], dentro["llamado"])
    sin_conf = dentro["confirmacion"].isna()
    vista = pd.DataFrame({
        "Número": dentro["numero"].astype(int), "Llegó": dentro["llegada"].map(hora),
        "Examen": dentro["tipo"].where(~sin_conf, "Por confirmar"),
        "Edad": dentro["grupo"].astype(str).str.split(" (", regex=False).str[0].where(~sin_conf, ""),
        "Programa": dentro["programa"].where(~sin_conf, ""),
        "Con hora": np.where(dentro["urgencia"], "Urgencia", hora_cita(dentro)),
        "Dónde está": [donde_esta(v) for _, v in dentro.iterrows()],
        "Lleva": (t - dentro["llegada"]).round(0).astype(int).astype(str) + " min",
        "Lo llaman cerca de": [("" if pd.notna(v["llamado1"]) and pd.isna(v["fin1"]) else hora(c))
                               for c, (_, v) in zip(cuando, dentro.iterrows())],
        "Sale cerca de": dentro["salida"].map(hora),
    }).sort_values("Número")
    tabla(vista, estilo=_resaltar_programa, height=min(420, 38 + 35 * len(vista)))
    st.caption("En rojo, pacientes de Oncología o Trasplante (inmunodeprimidos). \"Por confirmar\": aún no pasa por "
               "ventanilla; sus horas son estimadas con lo más probable.")


def hora_cita(df):
    return df["hora_agendada"].map(hora)


# --------------------------------------------------------------------- 2. plan del día
@st.cache_data(show_spinner="Simulando el día con la agenda y el turno...", max_entries=20)
def plan_del_dia(fecha: str, servicio: Servicio, n_historia: int, mv: int, mp: int, _clave: tuple):
    mod = modelo_calibrado(n_historia, _clave)
    agenda = db.leer("agenda", fecha)
    pr = pronosticar(mod, agenda, servicio, 60, semilla=11)
    dot = dotacion_necesaria(mod, agenda, servicio, None, mv, mp, replicas=10, sala_max=mod.ocupacion.umbral)
    s2 = dataclasses.replace(servicio, plan_puestos=tuple(dot.puestos), plan_ventanillas=tuple(dot.ventanillas))
    pr2 = pronosticar(mod, agenda, s2, 60, semilla=11)
    return pr, dot, pr2


@st.cache_data(show_spinner="Calculando el patrón histórico...")
def patron_historico(n_historia: int, _clave: tuple) -> pd.DataFrame:
    mod = modelo_calibrado(n_historia, _clave)
    d = db.datos_entrenamiento(n_historia)
    filas = []
    for fecha, r in d["registro"].groupby("fecha"):
        medias = mod.ocupacion.medias(r["grupo"].to_numpy(), r["tipo"].to_numpy())
        acomp = np.where(r["acompanantes"].notna(), r["acompanantes"], medias)
        t = indicadores_franja(r.reset_index(drop=True), db.servicio(fecha), acomp)
        t["Día"] = DIAS_SEMANA[pd.Timestamp(str(fecha).removeprefix(vivo.PREFIJO_REAL)).weekday()]
        filas.append(t)
    return pd.concat(filas) if filas else pd.DataFrame()


def pagina_plan():
    st.markdown("<div class='encabezado'><div><div class='titulo'>Plan del día</div>"
                "<div class='sub'>Para la jefatura, antes de abrir: con la agenda y el turno</div></div></div>",
                unsafe_allow_html=True)
    c = st.columns([2, 1, 1, 1])
    fecha = c[0].selectbox("Día", FUTUROS, format_func=nombre_dia, key="fecha_plan")
    base = db.servicio(fecha)
    pm = c[1].number_input("Puestos hasta las 10:00", 1, 7, base.puestos_manana)
    pt = c[2].number_input("Puestos desde las 10:00", 1, 7, base.puestos_tarde)
    nv = c[3].number_input("Personas en recepción", 1, 3, base.n_ventanillas)
    servicio = Servicio(puestos_manana=int(pm), puestos_tarde=int(pt), n_ventanillas=int(nv), funcionarias=base.funcionarias)
    agenda = db.leer("agenda", fecha)
    pr, dot, pr2 = plan_del_dia(fecha, servicio, n_hist, meta_v, meta_p, clave_datos())
    t = pr.tabla
    tb = dot.tabla
    extra = int((tb["Puestos necesarios"] - tb["Puestos planificados"]).clip(lower=0).max())
    extra_v = int((tb["Recepción necesaria"] - tb["Recepción planificada"]).clip(lower=0).max())
    kpis([
        ("Pacientes del día", int(np.median(pr.total_pacientes)),
         f"{len(agenda)} citas; entre {int(np.percentile(pr.total_pacientes, 10))} y {int(np.percentile(pr.total_pacientes, 90))} "
         "con urgencias e inasistencias", False),
        ("Franja más llena", etiqueta_franja(pr.franja_pico), f"hasta {int(t['Personas máx. (mediana)'].max())} personas", False),
        ("Espera P90 en la peor franja", f"{coma(np.nanmax(t['Espera total P90 (min)']), 0)} min",
         "con el turno planificado", np.nanmax(t["Espera total P90 (min)"]) > meta_v + meta_p),
        ("Refuerzo que hace falta", f"+{extra_v} / +{extra}", "recepción / puestos en el peor tramo", extra + extra_v > 0),
        ("Franjas con riesgo de colapso", int((t["Estado"] != "Normal").sum()),
         f"{int((pr2.tabla['Estado'] != 'Normal').sum())} con la dotación recomendada", (t["Estado"] == "Colapso probable").any()),
    ])

    st.markdown("#### Dotación recomendada por franja")
    mostrar(grafico_dotacion(tb))
    lineas = []
    for nec, hay, que in [("Recepción necesaria", "Recepción planificada", "en recepción"),
                          ("Puestos necesarios", "Puestos planificados", "en los puestos")]:
        dif = tb[nec] - tb[hay]
        if (dif > 0).any():
            fr = tb.loc[dif > 0, "Franja"]
            lineas.append(f"- Hace falta reforzar {que} entre las {fr.iloc[0].split('-')[0]} y las {fr.iloc[-1].split('-')[1]} "
                          f"(hasta {int(tb.loc[dif > 0, nec].max())} personas).")
        if (dif < 0).sum() >= 2:
            fr = tb.loc[dif < 0, "Franja"]
            lineas.append(f"- Sobra capacidad {que} en {int((dif < 0).sum())} franjas, desde las {fr.iloc[0].split('-')[0]}: "
                          "esas personas pueden apoyar otras tareas.")
    st.markdown("\n".join(lineas) if lineas else "- El turno planificado alcanza todo el día.")
    st.caption(f"Meta: 9 de cada 10 pacientes pasan a ventanilla en menos de {meta_v} min y al puesto en menos de {meta_p} min "
               "(se cambia en la barra lateral).")

    st.markdown("#### Cómo se verá el día (marco metodológico, etapa 3)")
    st.markdown("**Mapa de calor de la ocupación por franja**")
    vt = pd.DataFrame({"Franja": t["Franja"], "Uso de puestos": t["Uso de puestos (%)"] / 100,
                       "Personas en la sala (prom.)": t["Personas máx. (mediana)"]})
    mostrar(mapa_calor(vt))
    st.caption("Uso de los puestos: tiempo de punción sobre el tiempo disponible. Sala: personas en el momento más lleno de "
               "cada franja sobre las 14 sillas. Sobre 100 %, falta espacio.")
    real = None
    if st.checkbox("Mostrar lo que pasó en el hospital virtual con el turno original (solo demostración)"):
        real = db.leer("verdad_personas", fecha).sort_values("minuto")["personas"].to_numpy()
    mostrar(grafico_sala(pr, pr.umbral, real=real))
    st.markdown("**Dónde se forma la espera**")
    mostrar(grafico_esperas(t, "Espera en ventanilla (min)", "Espera por el puesto (min)"))

    st.markdown("#### Citas que conviene correr")
    st.caption("Si ni con la dotación completa se evita el colapso, el profesor propuso correr algunas horas. Se prueba con el "
               "modelo y se proponen hasta 10 citas, sin pasar a los exámenes en ayuno de las 10:30 ni a la curva de las 9:30.")
    if st.button("Buscar citas para correr"):
        with st.spinner("Probando..."):
            movidas, _, _ = correr_citas(modelo, agenda, servicio, replicas=40)
        st.session_state["movidas"] = (fecha, movidas)
    mv_ = st.session_state.get("movidas")
    if mv_ and mv_[0] == fecha:
        if len(mv_[1]):
            tabla(mv_[1].drop(columns="id_agenda"))
            st.caption("Avisar al paciente antes de que salga de su casa.")
        else:
            st.success("No hace falta correr citas: no hay franjas con colapso probable.")

    st.markdown("#### Tiempos estimados de cada cita")
    pp = pr2.por_paciente.set_index("id")
    ag = agenda.copy(); ag["id"] = "a" + ag["id_agenda"].astype(int).astype(str)
    ag = ag.join(pp, on="id")
    vista = pd.DataFrame({"Cita": ag["hora_agendada"].map(hora), "Examen": ag["tipo"], "Edad": ag["grupo"],
                          "Programa": ag["programa"],
                          "Prob. de que venga": (100 * ag["prob_llega"].fillna(0)).round(0).astype(int).astype(str) + " %",
                          "Llegaría": ag["llegada"].map(hora), "Lo llamarían": ag["llamado"].map(hora),
                          "Saldría": ag["salida"].map(hora)})
    tabla(vista, height=320)
    st.download_button("Descargar plan y tiempos (CSV)", pd.concat([tb.drop(columns="k"), vista], axis=1).to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"plan_{fecha}.csv", mime="text/csv")
    st.caption("Tiempos con la dotación recomendada.")

    st.markdown("#### Patrón histórico por día de la semana y franja")
    h = patron_historico(n_hist, clave_datos())
    if len(h):
        ind = st.segmented_control("Indicador", ["Personas en la sala (prom.)", "Espera P90", "Uso de puestos"],
                                   default="Personas en la sala (prom.)", key="hist_ind")
        piv = h.pivot_table(index="Día", columns="Franja", values=ind, aggfunc="mean", sort=False)
        piv = piv.reindex([d for d in DIAS_SEMANA if d in piv.index])
        z = piv.to_numpy(float) * (100 if ind == "Uso de puestos" else 1)
        fig = go.Figure(go.Heatmap(z=z, x=piv.columns, y=piv.index, colorscale=ESCALA,
                                   text=np.round(z).astype(int), texttemplate="%{text}"))
        fig.update_layout(template="simple_white", height=260, margin=dict(l=10, r=10, t=10, b=10))
        mostrar(fig)
        st.caption("Promedio de los días registrados. Responde a la causa de la dotación ajustada sin respaldo de datos.")


# --------------------------------------------------------------------- 3. escenarios
def pagina_escenarios():
    from poc.preparar import leer_resumen
    st.markdown("<div class='encabezado'><div><div class='titulo'>Escenarios</div>"
                "<div class='sub'>Etapa 4 del marco metodológico (OE4, objetivo específico 4): ¿dónde está el cuello de botella?</div></div></div>",
                unsafe_allow_html=True)
    res = leer_resumen()
    hip = res["hipotesis"]
    kpis([
        ("Hipótesis de diagnóstico", "Respaldada" if hip["Hipótesis respaldada"] else "Rechazada",
         "la sala se satura antes que los puestos", not hip["Hipótesis respaldada"]),
        ("Se satura la sala desde", f"{coma(hip['Tasa a la que se satura la sala'], 0)} /h", "agendados por hora en el peak", False),
        ("Se saturan los puestos desde", f"{coma(hip['Tasa a la que se saturan los puestos'], 0)} /h", "uso sobre 85 %", False),
        ("Ley de Little (informe 2)", "52 /h", "estimación con un acompañante", False),
        ("Recepción calibrada", f"{coma(res['t_ventanilla'], 2)} min", "por paciente, para reproducir 8 min de espera", False),
    ])
    st.caption("Con un acompañante por paciente. El contraste tiene un límite que el marco metodológico declara: como la "
               "recepción se calibra para reproducir la espera de 8 minutos, la calibración favorece de antemano a la hipótesis. "
               "Se confirma recién con la demanda real por franja.")
    b = db.leer("esc_barrido")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=b["Agendados por hora en el peak"], y=b["Personas en la sala, peor franja (prom.)"],
                             name="Personas en la sala (peor franja)", line=dict(color=TINTA, width=2.5)))
    fig.add_trace(go.Scatter(x=b["Agendados por hora en el peak"], y=100 * b["Uso de puestos, peor franja"],
                             name="Uso de puestos (%)", line=dict(color=ROJO, width=2.5), yaxis="y2"))
    fig.add_hline(y=SILLAS, line=dict(color=GRIS, dash="dot"), annotation_text="14 sillas")
    fig.update_layout(template="simple_white", height=330, margin=dict(l=10, r=10, t=30, b=10),
                      xaxis_title="Agendados por hora en el peak", yaxis_title="Personas",
                      yaxis2=dict(title="Uso de puestos (%)", overlaying="y", side="right", range=[0, 120],
                                  tickmode="array", tickvals=[0, 25, 50, 75, 100], showgrid=False),
                      legend=dict(orientation="h", y=1.15))
    mostrar(fig)

    st.markdown("#### Diseño factorial: 81 escenarios, 30 réplicas cada uno")
    f = db.leer("esc_factorial")
    c = st.columns(4)
    filtros = {}
    for col, (clave, nombre) in zip(c, [("acompanantes", "Acompañantes por paciente"), ("puncion", "Duración de la punción"),
                                        ("tasa_peak", "Agendados por hora en el peak"), ("urgencias", "Urgencias (% de la demanda)")]):
        valores = sorted(f[nombre].unique(), key=lambda x: (str(type(x)), x))
        fmt = (lambda x: f"{round(100 * x)} %") if clave == "urgencias" else (lambda x: coma(x, 1) if isinstance(x, float) else str(x))
        filtros[nombre] = col.multiselect(nombre, valores, default=valores, format_func=fmt)
    sel = f.copy()
    for k, v in filtros.items():
        sel = sel[sel[k].isin(v)]
    vista = sel.copy()
    vista["Urgencias (% de la demanda)"] = (100 * vista["Urgencias (% de la demanda)"]).round(0).astype(int).astype(str) + " %"
    vista["Uso de puestos, peor franja"] = (100 * vista["Uso de puestos, peor franja"]).round(0).astype(int).astype(str) + " %"
    for c_ in ["Sala saturada", "Puestos saturados"]:
        vista[c_] = vista[c_].map({1: "Sí", 0: "No", True: "Sí", False: "No"})
    tabla(vista.drop(columns=["Escenario"]), height=340)
    st.download_button("Descargar los 81 escenarios (CSV)", f.to_csv(index=False).encode("utf-8-sig"),
                       file_name="escenarios.csv", mime="text/csv")
    piv = f[f["Duración de la punción"] == "5 a 10 min"].pivot_table(
        index="Acompañantes por paciente", columns="Agendados por hora en el peak",
        values="Personas en la sala, peor franja (prom.)", aggfunc="mean")
    fig = go.Figure(go.Heatmap(z=piv.to_numpy(), x=[f"{x} /h" for x in piv.columns], y=[coma(y, 1) for y in piv.index],
                               colorscale=ESCALA, text=np.round(piv.to_numpy()).astype(int), texttemplate="%{text}"))
    fig.update_layout(template="simple_white", height=230, margin=dict(l=10, r=10, t=30, b=10),
                      title=dict(text="Personas en la sala en la peor franja (punción de 5 a 10 min)", font=dict(size=13)),
                      yaxis_title="Acompañantes por paciente")
    mostrar(fig)
    st.caption("Reglas: sala saturada si el promedio de personas de una franja pasa las 14 sillas; puestos saturados sobre "
               "85 % de uso; capacidad ociosa bajo 50 %.")

    st.markdown("#### Sensibilidad a los supuestos que el servicio no declaró")
    s = db.leer("esc_sensibilidad")
    s["Uso de puestos, peor franja"] = (100 * s["Uso de puestos, peor franja"]).round(0).astype(int).astype(str) + " %"
    tabla(s)

    st.markdown("#### Probar un escenario")
    with st.form("escenario"):
        c = st.columns(4)
        acomp = c[0].select_slider("Acompañantes por paciente", NIVELES_ESC["acompanantes"], value=0.5)
        punc = c[1].select_slider("Duración de la punción", NIVELES_ESC["puncion"], value="5 a 10 min")
        tasa = c[2].slider("Agendados por hora en el peak", 30, 80, 52)
        urg = c[3].slider("Urgencias (% de la demanda)", 0, 30, 10)
        c = st.columns(3)
        pm = c[0].slider("Puestos hasta las 10:00", 1, 7, 7)
        pt = c[1].slider("Puestos desde las 10:00", 1, 7, 5)
        nv = c[2].slider("Ventanillas", 1, 3, 2)
        correr_btn = st.form_submit_button("Simular 30 réplicas", type="primary")
    if correr_btn:
        e = Escenario(acompanantes=acomp, puncion=punc, tasa_peak=tasa, urgencias=urg / 100, puestos_manana=pm,
                      puestos_tarde=pt, ventanillas=nv, t_ventanilla=res["t_ventanilla"])
        with st.spinner("Simulando..."):
            tablas = correr(e, 30, semilla=123)
        r = resumir(e, tablas)
        prom = pd.concat(tablas).groupby("Franja", sort=False).mean(numeric_only=True).reset_index()
        kpis([("Espera promedio", f"{coma(r['Espera promedio (min)'], 1)} min", "llegada al puesto", False),
              ("P90 en la peor franja", f"{coma(r['Espera P90 en la peor franja (min)'], 0)} min",
               f"± {coma(r['IC 95 % del P90 (±min)'], 1)} (intervalo del 95 %)", False),
              ("Sala", "Saturada" if r["Sala saturada"] else "Bajo las sillas", f"peor franja {coma(r['Personas en la sala, peor franja (prom.)'], 0)} personas", r["Sala saturada"]),
              ("Puestos", "Saturados" if r["Puestos saturados"] else "Con holgura", f"{r['Franjas con capacidad ociosa']} franjas ociosas", r["Puestos saturados"])])
        mostrar(mapa_calor(prom))
        mostrar(grafico_esperas(prom))
        st.download_button("Descargar resultados (CSV)", prom.to_csv(index=False).encode("utf-8-sig"), "escenario.csv", "text/csv")


# --------------------------------------------------------------------- 4. verificación y validación
def pagina_verificacion():
    from poc.preparar import leer_resumen
    st.markdown("<div class='encabezado'><div><div class='titulo'>Verificación y validación</div>"
                "<div class='sub'>Etapa 5 del marco metodológico (OE5): ¿la herramienta calcula bien y se parece al servicio?</div></div></div>",
                unsafe_allow_html=True)
    res = leer_resumen()
    erl, val = res["erlang"], res["validez"]
    ext = db.leer("ver_extremos")
    filas = [
        ("1. Contra el estado verdadero", f"{coma(100 * res['concordancia'], 1)} % de las franjas concuerdan",
         "Meta: al menos 95 %", res["concordancia"] >= 0.95),
        ("2. Ley de Little", f"diferencia máxima {coma(100 * res['little_max'], 1)} %",
         "L = tasa x espera, en 30 réplicas", res["little_max"] < 0.02),
        ("3. Erlang C (M/M/7)", f"{coma(erl['Espera en la fila, simulación (min)'], 2)} contra {coma(erl['Espera en la fila, Erlang C (min)'], 2)} min",
         f"dentro del intervalo de ±{coma(erl['IC 95 % (±min)'], 2)}", erl["Aprobada"]),
        ("4. Extremos y calidad de datos", f"{int(ext['Aprobada'].sum())} de {len(ext)} pruebas", "automatizadas con pytest", bool(ext["Aprobada"].all())),
        ("5. Validez aparente", f"espera promedio {coma(val['Espera promedio (min)'], 1)} min",
         "declarado: 8 min; peak 8:00 a 10:00" + (" (sí)" if val["Peak entre 8:00 y 10:00"] else " (no)"),
         val["Reproduce los 8 minutos declarados"] and val["Peak entre 8:00 y 10:00"]),
    ]
    kpis([(a, "Aprobada" if ok else "No aprobada", f"{b}. {c}", not ok) for a, b, c, ok in filas])

    st.markdown("#### 1. Lo calculado desde el registro contra lo que observó el simulador")
    st.caption("El módulo de indicadores solo lee el registro; el simulador mira la sala minuto a minuto por su cuenta. Si "
               "difieren, hay un error de cálculo. Concuerda si el error es de 5 % o menos.")
    c = db.leer("ver_concordancia")
    tabla(c.groupby("Indicador").agg(**{"Franjas comparadas": ("Concuerda", "size"), "Concuerdan (%)": ("Concuerda", lambda x: 100 * x.mean()),
                                         "Error medio": ("Calculado", lambda x: 0)}).drop(columns="Error medio").reset_index())
    st.markdown("#### 2. Ley de Little")
    lt = db.leer("ver_little")
    res_l = lt.drop(columns="Réplica").agg(["mean", "min", "max"])
    res_l.index = ["Promedio", "Mínimo", "Máximo"]
    tabla(res_l.reset_index().rename(columns={"index": ""}), decimales=3)
    st.caption("Pacientes esperando en promedio (L) contra llegadas por minuto por espera promedio. La pequeña diferencia viene "
               "de que el simulador mira cada minuto y el registro guarda la hora exacta.")
    st.markdown("#### 3. Modelo analítico")
    st.markdown(f"Con {coma(erl['Llegadas por minuto'], 1)} llegadas por minuto, 7 puestos y {coma(erl['Minutos de atención (exponencial)'], 1)} "
                f"minutos de atención exponencial, la fórmula de Erlang C da {coma(erl['Espera en la fila, Erlang C (min)'], 2)} minutos "
                f"de espera en la fila y la simulación {coma(erl['Espera en la fila, simulación (min)'], 2)} ± {coma(erl['IC 95 % (±min)'], 2)}.")
    st.markdown("#### 4. Condiciones extremas y calidad de datos")
    e2 = ext.copy(); e2["Aprobada"] = e2["Aprobada"].map({1: "Sí", 0: "No", True: "Sí", False: "No"})
    tabla(e2)
    st.markdown("#### 5. Para revisar con la jefatura")
    st.markdown(f"- Espera promedio del escenario base: **{coma(val['Espera promedio (min)'], 1)} min** (± {coma(val['IC 95 % (±min)'], 1)}); "
                "el servicio declaró 8 minutos.\n"
                f"- Franja con más llegadas: {val['Franja con más llegadas']} (declarado: peak de 8:00 a 10:00).\n"
                f"- Franjas con la sala sobre las 14 sillas: {val['Franjas con la sala sobre las 14 sillas (promedio)']}; "
                f"en la peor, {coma(val['Personas en la sala en la peor franja (promedio)'], 0)} personas en promedio.\n"
                "- En la misma reunión se revisa la pestaña Ventanilla (uso real), para confirmar que se puede usar sin interrumpir la atención.")
    st.markdown("#### Registro (OE1): cobertura del proceso")
    tabla(cubre_el_proceso().assign(Cubierta="Sí"))


# --------------------------------------------------------------------- 5. modelo que aprende
def pagina_aprende():
    st.markdown("<div class='encabezado'><div><div class='titulo'>El modelo que aprende</div>"
                "<div class='sub'>Sugerencia del profesor: un modelo que se reentrena con lo que registra y marca el personal</div></div></div>",
                unsafe_allow_html=True)
    st.markdown("No hay datos reales del laboratorio. El modelo **parte con supuestos** (lo declarado por el servicio y lo "
                "supuesto en el informe 2) y **aprende de cada día registrado**: cada supuesto vale como unos pocos datos, así que "
                "con pocos días manda el supuesto y con muchos manda lo observado. Se separa en los tres submodelos que propuso "
                "el profesor.")
    st.caption(f"Ahora usa {n_hist} días (barra lateral). Al lado de cada valor está el verdadero del hospital virtual, que el "
               "modelo nunca ve, para comprobar que se acerca.")
    prior, mundo = Prior(), Mundo()
    ml, md, mo = modelo.llegadas, modelo.despacho, modelo.ocupacion
    ref = verdad_de_referencia()
    s = db.leer("validacion_submodelos").set_index("Medida")
    kpis([
        ("Hora en que llaman a cada paciente", f"{coma(s.loc['Error en la hora de llamado (min)', 'Calibrado'], 1)} min",
         f"de error a las 9:00; con solo supuestos, {coma(s.loc['Error en la hora de llamado (min)', 'Solo supuestos'], 1)}", False),
        ("Atenciones de los próximos 30 y 60 min", f"{coma(100 * s.loc['Atenciones reales dentro del rango', 'Calibrado'], 0)} %",
         f"dentro del rango; con solo supuestos, {coma(100 * s.loc['Atenciones reales dentro del rango', 'Solo supuestos'], 0)} %", False),
        ("Minutos en ventanilla", f"{coma(s.loc['Error por atención en ventanilla (min)', 'Calibrado'], 2)} min",
         f"de error; con solo supuestos, {coma(s.loc['Error por atención en ventanilla (min)', 'Solo supuestos'], 2)}", False),
        ("Acompañantes por paciente", coma(s.loc["Error en acompañantes por paciente", "Calibrado"], 2),
         f"de error; con solo supuestos, {coma(s.loc['Error en acompañantes por paciente', 'Solo supuestos'], 2)}", False),
    ])
    st.caption("Calibrado con 30 días y probado con 10 días que el modelo no vio.")

    c1, c2, c3 = st.columns(3)
    with c1.container(border=True):
        st.markdown("**1. Llegadas**")
        filas = [{"Edad": g.split(" (")[0], "Llegan": f"{coma(np.mean([100 * ml.asistencia[(g, t)] for t in TIPOS]), 0)} %",
                  "Verdad": f"{coma(ref[f'Llegan: {g}'], 0)} %",
                  "Min. antes": coma(-np.mean([ml.adelanto_media[(g, t)] for t in TIPOS]), 0),
                  "Verdad ": coma(ref[f"Anticipación: {g}"], 0)} for g in GRUPOS]
        tabla(pd.DataFrame(filas))
        st.caption(f"Supuesto inicial: llega el {100 * prior.asistencia:.0f} % y {-prior.adelanto_media:.0f} min antes.")
    with c2.container(border=True):
        st.markdown("**2. Despacho**")
        e = md.resumen_examenes()[["Examen", "Minutos en el puesto"]].rename(columns={"Minutos en el puesto": "Minutos"})
        e["Examen"] = e["Examen"].str.replace("Sangre en ayuno", "Ayuno").str.replace("Curva de glucosa", "Curva")
        e["Verdad"] = [ref[f"Puesto: {t}"] for t in TIPOS]
        tabla(e, decimales=2)
        st.caption(f"Ventanilla: {coma(md.ventanilla[0], 2)} min (verdad {coma(ref['Ventanilla'], 2)}; supuesto "
                   f"{coma(prior.ventanilla_media, 1)}). También aprende qué tan rápida es cada funcionaria.")
    with c3.container(border=True):
        st.markdown("**3. Ocupación física**")
        a = pd.DataFrame([{"Edad": g.split(" (")[0], **{t.replace("Sangre en ayuno", "Ayuno").replace("Curva de glucosa", "Curva"):
                                                          mo.acompanantes[(g, t)] for t in TIPOS}} for g in GRUPOS])
        tabla(a, decimales=2)
        st.caption(f"Acompañantes por paciente. Umbral de colapso: {coma(mo.umbral, 0)} personas (verdad {coma(mundo.umbral_colapso, 0)}). "
                   f"Aprende de {mo.n_anotados} acompañantes anotados y {mo.n_marcas} toques del personal.")
    with st.expander("Funcionarias: qué tan rápida es cada una"):
        g = float(np.exp(np.mean(np.log(list(mundo.velocidad_func.values())))))
        tt = md.resumen_funcionarias()
        tt["Verdad"] = tt["Funcionaria"].map(lambda k: mundo.velocidad_func.get(k, np.nan) / g)
        tabla(tt, decimales=2)
        st.caption("1 = promedio del equipo; 1,2 = se demora 20 % más. Sirve para estimar cuándo se libera cada puesto, no "
                   "para evaluar a nadie.")

    st.markdown("#### Cómo aprende con los días")
    cal = db.leer("calibracion")
    opciones = {"Error en la hora de llamado (min)": "Error en la hora de llamado (min)",
                "Error en personas en la sala": "Error de personas en la sala",
                "Ventanilla (min)": "Ventanilla", "Umbral de colapso (personas)": "Umbral de colapso",
                "Llegan los adultos mayores (%)": "Llegan: Adulto mayor (65+)"}
    elegido = st.segmented_control("Ver", list(opciones), default="Error en la hora de llamado (min)", key="cal_ver")
    col = opciones[elegido or "Error en la hora de llamado (min)"]
    fig = go.Figure(go.Scatter(x=cal["Días de registro"], y=cal[col], mode="lines+markers", line=dict(color=TINTA, width=2.5)))
    if col in ref:
        fig.add_hline(y=ref[col], line=dict(color=ROJO, dash="dash"), annotation_text="Verdad del hospital virtual")
    fig.update_layout(template="simple_white", height=300, margin=dict(l=10, r=10, t=30, b=10),
                      xaxis_title="Días de registro", yaxis_title=elegido)
    mostrar(fig)
    st.caption("La mayor parte de la mejora llega en las primeras dos semanas de registro.")
    with st.expander("Detalle de la validación por submodelo"):
        sub = db.leer("validacion_submodelos")
        for c_ in ["Solo supuestos", "Calibrado"]:
            sub[c_] = [f"{coma(100 * v, 0)} %" if ("rango" in m or "Acierto" in m) else coma(v, 2) for v, m in zip(sub[c_], sub["Medida"])]
        tabla(sub)
        st.markdown("El total de pacientes del día no se puede acertar mejor que unos ±5: quién falta y cuántas urgencias "
                    "llegan es azar. El estado de la sala se acierta 9 de cada 10 veces con o sin calibrar, porque pesa más lo "
                    "que varía el juicio del personal.")


# --------------------------------------------------------------------- pruebas de rigor
COLOR_BRAZO = {rigor.BRAZOS[0]: ROJO, rigor.BRAZOS[1]: TINTA, rigor.BRAZOS[2]: GRIS}
TRAZO_BRAZO = {rigor.BRAZOS[0]: "solid", rigor.BRAZOS[1]: "solid", rigor.BRAZOS[2]: "dot"}


@st.cache_data(show_spinner=False)
def leer_rigor() -> dict | None:
    try:
        return {k: db.leer(f"rigor_{k}") for k in ("dias", "estres", "pacientes", "series", "planes", "catalogo")}
    except Exception:
        return None


def _formato_tabla_comparar(t: pd.DataFrame) -> pd.DataFrame:
    t = t.copy()
    t["Cambio"] = [("" if pd.isna(c) or not np.isfinite(c) else f"{'+' if c > 0 else ''}{coma(c, 0)} %")
                   for c in t["Cambio (%)"]]
    t["Días en que empeora"] = t["Días en que empeora"].astype(str) + " de " + t["Días"].astype(str)
    return t[["Medida", "Sin la herramienta", "Con la herramienta", "Cambio", "Mejor si", "Días en que empeora"]]


def grafico_rigor_sala(series: pd.DataFrame, tipo: str, umbral: float, brazos=None) -> go.Figure:
    fig = go.Figure()
    for brazo in brazos or rigor.BRAZOS:
        s = series[(series["tipo"] == tipo) & (series["brazo"] == brazo)].sort_values("minuto")
        if len(s):
            fig.add_trace(go.Scatter(x=s["minuto"], y=s["personas"], name=brazo, mode="lines",
                                     line=dict(color=COLOR_BRAZO[brazo], width=2.2, dash=TRAZO_BRAZO[brazo])))
    fig.add_hline(y=SILLAS, line=dict(color=GRIS, dash="dot"), annotation_text=f"{SILLAS} sillas")
    fig.add_hline(y=umbral, line=dict(color=ROJO, dash="dash"), annotation_text="Colapso")
    return ejes_hora(fig, "Personas en la sala (de verdad)")


def grafico_rigor_plan(planes: pd.DataFrame, tipo: str, brazos=None) -> go.Figure:
    fig = go.Figure()
    for brazo in brazos or rigor.BRAZOS:
        p = planes[(planes["tipo"] == tipo) & (planes["brazo"] == brazo)].sort_values("franja")
        if len(p):
            x = [etiqueta_franja(k) for k in p["franja"]]
            fig.add_trace(go.Scatter(x=x, y=p["puestos"], name=f"Puestos: {brazo.lower()}", mode="lines",
                                     line=dict(color=COLOR_BRAZO[brazo], width=2.2, dash=TRAZO_BRAZO[brazo], shape="hv")))
            fig.add_trace(go.Scatter(x=x, y=p["ventanillas"], name=f"Ventanillas: {brazo.lower()}", mode="lines+markers",
                                     line=dict(color=COLOR_BRAZO[brazo], width=1.2, dash="dash", shape="hv"),
                                     marker=dict(size=5)))
    fig.update_layout(template="simple_white", height=430, margin=dict(l=10, r=10, t=20, b=10),
                      legend=dict(orientation="h", y=-0.42, x=0, yanchor="top"), yaxis_title="Personas atendiendo",
                      yaxis_range=[0, 7.5])
    fig.update_xaxes(tickangle=-45)
    return fig


def grafico_error_hora(pac: pd.DataFrame, tipo: str) -> go.Figure:
    fig = go.Figure()
    for brazo in rigor.BRAZOS[:2]:
        p = pac[(pac["tipo"] == tipo) & (pac["brazo"] == brazo) & ~pac["urgencia"].astype(bool)]
        dif = (p["llamado"] - p["anunciado"]).clip(-45, 75)
        fig.add_trace(go.Histogram(x=dif, name=brazo, xbins=dict(start=-45, end=75, size=5), opacity=0.75,
                                   marker_color=COLOR_BRAZO[brazo], histnorm="percent"))
    fig.add_vrect(x0=-10, x1=10, fillcolor=GRIS_CLARO, line_width=0, annotation_text="±10 min",
                  annotation_position="top left")
    fig.update_layout(template="simple_white", barmode="overlay", height=300, margin=dict(l=10, r=10, t=36, b=10),
                      legend=dict(orientation="h", y=1.15, x=0),
                      xaxis_title="Minutos entre la hora que se le dijo y la hora en que lo llamaron (positivo = más tarde)",
                      yaxis_title="% de pacientes con hora")
    return fig


def pagina_rigor():
    st.markdown("<div class='encabezado'><div><div class='titulo'>Pruebas de rigor</div>"
                "<div class='sub'>Sugerencia del profesor del 25-11: comparar el hospital sin y con la herramienta, y "
                "forzar al modelo a fallar para ver cómo falla</div></div></div>", unsafe_allow_html=True)
    R = leer_rigor()
    if R is None or not len(R["dias"]):
        st.warning("Faltan los resultados. Correr una vez:  python -m poc.rigor  (unos 5 minutos).")
        return
    dias, estres, pac, series, planes, cat = (R[k] for k in ("dias", "estres", "pacientes", "series", "planes", "catalogo"))
    nombre = dict(zip(cat["tipo"], cat["nombre"]))
    n_tipos = len(cat) - len(rigor.NIVELES_ESTRES)
    umbral = Mundo().umbral_colapso
    n_dias = dias["dia"].nunique()
    st.markdown(f"Cada día de prueba se vive **dos veces con los mismos pacientes virtuales**: una sin la herramienta y "
                f"otra con ella (y una tercera con la herramienta pero sin el modo por defecto). Son {n_tipos} tipos de "
                f"día, {n_dias} días de cada uno, ninguno usado para entrenar el modelo.")
    with st.expander("Qué significa \"sin\" y \"con\" la herramienta"):
        c1, c2 = st.columns(2)
        c1.markdown("**Sin la herramienta**\n"
                    "- El turno planificado de siempre: 7 puestos hasta las 10:00, 5 después y 2 ventanillas (o el turno "
                    "del tipo de día).\n- Al paciente solo se le puede decir la hora de su cita.\n"
                    "- Nadie cambia nada durante el día. En la realidad la jefatura reacciona a ojo, así que la diferencia "
                    "real sería algo menor que la que se ve aquí.")
        c2.markdown("**Con la herramienta** (lo mismo que hace el panel)\n"
                    "- Antes de abrir: dotación recomendada por franja, cuidando la espera y que la sala no colapse.\n"
                    "- Cada hora: se recalcula la dotación de las dos horas siguientes con lo registrado.\n"
                    "- En ventanilla: a cada paciente se le dice a qué hora lo llamarán (se recalcula cada 15 min). Si "
                    f"faltan {rigor.SALE_SI_FALTAN} min o más, puede salir y volver {rigor.VUELVE_ANTES} min antes de la "
                    "hora más temprana probable.\n"
                    "- Detector de imprevistos: si el día se sale de lo aprendido, abre todo lo disponible y da horas "
                    "con margen amplio (modo por defecto), hasta que pase una hora sin señales.")

    t1, t2, t3, t4, t5 = st.tabs(["Sin y con la herramienta", "Tipos de día", "Imprevistos: ¿se da cuenta?",
                                  "Prueba de estrés", "Resultados para el informe"])
    con = dias[dias["brazo"] == rigor.BRAZOS[1]].copy()
    det = con.groupby("tipo", sort=False).agg(
        dias_=("dia", "size"), detecto=("detecto", "sum"), hora=("hora_deteccion", "median"),
        holgura=("holgura", lambda x: int(x.notna().sum())), defecto=("minutos_modo_defecto", "mean"),
        alguno=("detecto", lambda x: 0)).reset_index()
    con["algun_aviso"] = con["detecto"].astype(bool) | con["holgura"].notna()
    det["alguno"] = det["tipo"].map(con.groupby("tipo")["algun_aviso"].sum()).astype(int)
    det["entrenamiento"] = det["tipo"].map(dict(zip(cat["tipo"], cat["entrenamiento"])))
    dentro = det[det["entrenamiento"] == "Dentro"]
    fuera = det[det["entrenamiento"] == "Fuera"]
    falsas = int(dentro.loc[dentro["tipo"] == "normal", "detecto"].sum())
    n_normal = int(dentro.loc[dentro["tipo"] == "normal", "dias_"].sum())
    e = estres.copy()
    e["nivel"] = e["tipo"].str.removeprefix("estres_").astype(float)
    g_e = e.groupby(["nivel", "brazo"]).mean(numeric_only=True).reset_index()
    con_e = g_e[g_e["brazo"] == rigor.BRAZOS[1]].set_index("nivel")
    quiebre = con_e.index[con_e["Esperan más de 30 min en la sala (%)"] > 10]
    base_err = con_e["Error del pronóstico (min)"].iloc[0]
    quiebre_err = con_e.index[con_e["Error del pronóstico (min)"] > 2 * base_err]

    # ---------------------------------------------------------------- 1
    with t1:
        cual = st.segmented_control("Días", ["Días comunes", "Todos los tipos de día"], default="Días comunes", key="rig_cual")
        sub = dias[dias["tipo"] == "normal"] if cual != "Todos los tipos de día" else dias
        comp = rigor.comparar(sub).set_index("Medida")
        kp = []
        for et, medida, un in [("Espera hasta la ventanilla (P90)", "Espera hasta la ventanilla P90 (min)", " min"),
                               ("Esperando en la sala (prom.)", "Minutos esperando en la sala (prom.)", " min"),
                               ("Esperan más de 30 min", "Esperan más de 30 min en la sala (%)", " %"),
                               ("Hora anunciada a ±10 min", "Hora anunciada a ±10 min (%)", " %"),
                               ("Sala colapsada", "Minutos con la sala colapsada", " min al día"),
                               ("Horas de personal", "Horas de personal", " h al día")]:
            a, b = comp.loc[medida, "Sin la herramienta"], comp.loc[medida, "Con la herramienta"]
            kp.append((et, f"{coma(b, 0)}{un}", f"sin la herramienta: {coma(a, 0)}{un}", False))
        kpis(kp)
        tabla(_formato_tabla_comparar(rigor.comparar(sub)), decimales=1)
        st.caption("Promedio de los días. \"Días en que empeora\" cuenta los días en que la herramienta quedó peor que "
                   "sin ella en esa medida. La espera por el puesto se cuenta desde la hora de la cita, porque quien "
                   "llega antes espera su turno por regla.")
        ejemplo = st.selectbox("Ver un día de ejemplo", list(nombre)[:n_tipos], format_func=nombre.get, key="rig_ej")
        g1, g2 = st.columns(2)
        with g1:
            st.markdown("**Personas en la sala**")
            mostrar(grafico_rigor_sala(series, ejemplo, umbral, rigor.BRAZOS[:2]))
        with g2:
            st.markdown("**Cuánto personal atiende**")
            mostrar(grafico_rigor_plan(planes, ejemplo, rigor.BRAZOS[:2]))
        st.markdown("**¿Se cumple la hora que se le dijo al paciente?**")
        mostrar(grafico_error_hora(pac, ejemplo))
        st.caption("Sin la herramienta la única hora que se le puede dar es la de su cita. Con la herramienta se le dice "
                   "la hora estimada al confirmar en ventanilla.")

    # ---------------------------------------------------------------- 2
    with t2:
        st.markdown("El profesor pidió catalogar los días: uno en que el modelo se comporta como se espera, uno en que "
                    "predice completamente fuera de lugar y uno en que \"ni le va ni le viene\". La clase sale del "
                    "pronóstico hecho **antes de abrir** (cuántas personas habrá en la sala minuto a minuto, solo con la "
                    "agenda y el turno), comparado con el de un día común: hasta 1,5 veces el error, **como lo espera**; "
                    "hasta 3 veces, **a medias**; más, **fuera de lugar**. La última columna muestra lo otro que se "
                    "aprende: **durante el día** el pronóstico de la hora de llamado se corrige solo, porque parte de "
                    "lo registrado.")
        cl = rigor.clasificar_tipos(dias)
        vista = pd.DataFrame({
            "Tipo de día": cl["tipo"].map(nombre),
            "¿Lo vio al entrenar?": cl["tipo"].map(dict(zip(cat["tipo"], cat["entrenamiento"]))),
            "Cómo se comporta el modelo": cl["Cómo se comporta el modelo"],
            "Error antes de abrir (personas)": cl["Error antes de abrir (personas)"],
            "Veces el de un día común": cl["Veces el error de un día común"],
            "Espera puesto P90 sin / con": [f"{coma(a, 0)} / {coma(b, 0)}" for a, b in
                                            zip(cl["Espera por el puesto P90 sin"], cl["Espera por el puesto P90 con"])],
            "Sala colapsada (min) sin / con": [f"{coma(a, 0)} / {coma(b, 0)}" for a, b in
                                               zip(cl["Sala colapsada sin (min)"], cl["Sala colapsada con (min)"])],
            "Error de la hora (min) sin / con": [f"{coma(a, 0)} / {coma(b, 0)}" for a, b in
                                                 zip(cl["Error de la hora sin (min)"], cl["Error de la hora con (min)"])],
            "Horas de personal sin / con": [f"{coma(a, 0)} / {coma(b, 0)}" for a, b in
                                            zip(cl["Horas de personal sin"], cl["Horas de personal con"])],
            "Error de la hora de llamado durante el día (min)": cl["Error del pronóstico (min)"],
        })

        def _clase(sty):
            return sty.map(lambda v: f"color:{ROJO}; font-weight:700" if v == "Fuera de lugar" else
                           ("font-weight:700" if v == "A medias" else ""), subset=["Cómo se comporta el modelo"])
        tabla(vista, estilo=_clase)
        st.caption(f"Promedio de {n_dias} días por tipo. \"Dentro\": situaciones que el modelo vio o que conoce de "
                   "antemano (la agenda y el turno son entradas). \"Fuera\": nunca las vio.")
        elegido = st.selectbox("Detalle de un tipo de día", cl["tipo"].tolist(), format_func=nombre.get, key="rig_tipo")
        st.markdown(f"**{nombre[elegido]}.** {cat.set_index('tipo').loc[elegido, 'descripcion']}")
        tabla(_formato_tabla_comparar(rigor.comparar(dias, elegido)), decimales=1)
        mostrar(grafico_rigor_sala(series, elegido, umbral))

    # ---------------------------------------------------------------- 3
    with t3:
        st.markdown("La pregunta del profesor: cuando ocurre algo que el modelo nunca vio, **¿es capaz de saber que su "
                    "predicción va a fracasar?** Cada media hora, el detector compara lo que va pasando con lo que el "
                    "modelo aprendió:")
        st.markdown("- **Llegadas de la última hora**, con hora y de urgencia, frente a lo que el modelo considera posible "
                    "con la agenda del día (99 de cada 100 días simulados).\n"
                    "- **Duración de las tomas y de la ventanilla** en la última hora frente a lo aprendido.\n"
                    "- **Si se cumple la hora anunciada**: si a los últimos llamados los llamaron más de 15 min tarde.\n\n"
                    "Si las señales apuntan a **sobrecarga**, avisa y pasa al modo por defecto. Si apuntan a **holgura** "
                    "(llega menos gente), solo avisa. Con cualquier señal, ese día deja de ofrecer a los pacientes salir "
                    "de la sala: la prueba mostró que, cuando el día se sale de lo aprendido, a quien sale lo pueden "
                    "llamar antes de que vuelva.")
        kpis([
            ("Imprevistos detectados", f"{int(fuera['alguno'].sum())} de {int(fuera['dias_'].sum())}",
             f"días fuera de lo aprendido con aviso: {int(fuera['detecto'].sum())} de sobrecarga y "
             f"{int((fuera['alguno'] - fuera['detecto']).sum())} solo de holgura", False),
            ("Falsas alarmas", f"{falsas} de {n_normal}", "días comunes con aviso de sobrecarga", falsas > 0),
            ("Avisos de holgura", f"{int(det['holgura'].sum())}", "días en que avisó que llegaba menos gente", False),
        ])
        tabla(pd.DataFrame({
            "Tipo de día": det["tipo"].map(nombre), "¿Lo vio al entrenar?": det["entrenamiento"],
            "Avisó sobrecarga": det["detecto"].astype(int).astype(str) + " de " + det["dias_"].astype(str),
            "Hora típica del aviso": [hora(h) if pd.notna(h) else "" for h in det["hora"]],
            "Avisó holgura": det["holgura"].astype(str) + " de " + det["dias_"].astype(str),
            "Minutos en modo por defecto (prom.)": det["defecto"],
        }), decimales=0)
        st.caption("Que avise en la agenda recargada o con dos funcionarias menos puede ser correcto: la sala sí se "
                   "sobrecarga, aunque el modelo conozca la agenda y el turno.")
        st.markdown("#### ¿Sirve el modo por defecto o basta con recalcular cada hora?")
        st.markdown("Para responder a \"¿voy a tomar acciones que puedan empeorar mi situación?\", en los días fuera de lo "
                    "aprendido se comparan las tres formas de trabajar.")
        fuera_dias = dias[dias["tipo"].isin(fuera["tipo"])]
        filas = []
        for col, _ in rigor.METRICAS:
            fila = {"Medida": col}
            for b in rigor.BRAZOS:
                fila[b] = fuera_dias.loc[fuera_dias["brazo"] == b, col].mean()
            filas.append(fila)
        tabla(pd.DataFrame(filas), decimales=1)
        st.caption("Promedio de los días fuera de lo aprendido.")
        ej = st.selectbox("Ver un imprevisto", fuera["tipo"].tolist(), format_func=nombre.get, key="rig_imp")
        motivo = con[(con["tipo"] == ej) & (con["dia"] == 0)]["motivos"]
        if len(motivo) and isinstance(motivo.iloc[0], str) and motivo.iloc[0]:
            st.markdown("Qué vio el detector el primer día: " + "; ".join(motivo.iloc[0].split(" | ")) + ".")
        mostrar(grafico_rigor_sala(series, ej, umbral))
        mostrar(grafico_rigor_plan(planes, ej))

    # ---------------------------------------------------------------- 4
    with t4:
        st.markdown("\"Cuál es el límite, cuál es el punto de estrés máximo que el modelo es capaz de cubrir.\" Se "
                    "multiplica la demanda (citas y urgencias) hasta que la herramienta deja de dar abasto.")
        medidas = ["Esperan más de 30 min en la sala (%)", "Minutos con la sala colapsada",
                   "Espera hasta la ventanilla P90 (min)", "Error de la hora anunciada (min)", "Horas de personal"]
        ver = st.segmented_control("Medida", medidas, default=medidas[0], key="rig_estres") or medidas[0]
        fig = go.Figure()
        for b in rigor.BRAZOS[:2]:
            s_ = g_e[g_e["brazo"] == b]
            fig.add_trace(go.Scatter(x=s_["nivel"], y=s_[ver], name=b, mode="lines+markers",
                                     line=dict(color=COLOR_BRAZO[b], width=2.5)))
        fig.update_layout(template="simple_white", height=330, margin=dict(l=10, r=10, t=36, b=10),
                          legend=dict(orientation="h", y=1.14, x=0), xaxis_title="Demanda (1 = día común)", yaxis_title=ver)
        fig.update_xaxes(tickvals=list(rigor.NIVELES_ESTRES), ticktext=[f"x{coma(v, 2)}" for v in rigor.NIVELES_ESTRES])
        mostrar(fig)
        det_e = e[e["brazo"] == rigor.BRAZOS[1]].groupby("nivel")["detecto"].mean()
        c1, c2 = st.columns(2)
        with c1.container(border=True):
            st.markdown("**Dónde se quiebra la atención**")
            st.markdown(f"Con la herramienta, más de 1 de cada 10 pacientes espera más de 30 min en la sala desde una "
                        f"demanda de **x{coma(quiebre[0], 2)}**." if len(quiebre) else
                        "Hasta la demanda más alta probada, menos de 1 de cada 10 pacientes espera más de 30 min con la "
                        "herramienta.")
            st.caption("Desde ahí ya no alcanza con redistribuir: faltan puestos físicos (son 7) o personas.")
        with c2.container(border=True):
            st.markdown("**Dónde se quiebra el pronóstico**")
            st.markdown(f"El error de la hora de llamado pasa del doble del de un día común desde "
                        f"**x{coma(quiebre_err[0], 2)}**." if len(quiebre_err) else
                        "El error de la hora de llamado no llega al doble del de un día común en ningún nivel probado.")
            st.caption("Detector: avisó sobrecarga en " + ", ".join(f"x{coma(n, 2)}: {coma(100 * v, 0)} %"
                                                                     for n, v in det_e.items()) + " de los días.")
        tabla(g_e[g_e["brazo"].isin(rigor.BRAZOS[:2])][
                  ["nivel", "brazo", "Pacientes", "Espera hasta la ventanilla P90 (min)",
                   "Esperan más de 30 min en la sala (%)", "Minutos con la sala colapsada",
                   "Error de la hora anunciada (min)", "Horas de personal"]]
              .rename(columns={"nivel": "Demanda", "brazo": "Forma de trabajar"}), decimales=1)

    # ---------------------------------------------------------------- 5
    with t5:
        st.markdown("Frases para la sección de resultados, calculadas con estas pruebas. Todos los valores salen del "
                    "hospital virtual (datos sintéticos): muestran cómo se comporta la herramienta, no la mejora que "
                    "tendría la sala real.")
        for f_ in frases_informe(dias, cat, nombre, det, quiebre):
            st.markdown(f"- {f_}")
        st.markdown("#### Lo que el núcleo no hace y la propuesta sí (potencial)")
        antic = dias.loc[(dias["tipo"] == "normal") & (dias["brazo"] == rigor.BRAZOS[0]), "Llegan antes de su hora (min)"].mean()
        st.markdown(
            f"- **Avisar al paciente antes de que salga de su casa.** Hoy los pacientes llegan en promedio {coma(antic, 0)} "
            "minutos antes de su hora y la herramienta no puede cambiarlo, porque solo habla con ellos en la ventanilla. "
            "Con un mensaje el día anterior o esa mañana con su hora estimada, podrían llegar unos 10 minutos antes, "
            "como dijo el profesor.\n"
            "- **Correr citas el día anterior** cuando el plan muestra colapso (ya está en el Plan del día; esta prueba "
            "no lo usa).\n"
            "- **Sensores de ocupación** en vez de los toques del personal.\n"
            "- **Aprender los imprevistos**: con años de registro real, los brotes de invierno dejarían de ser imprevistos.\n"
            "- **Registro real en vez de pacientes virtuales**: los mismos submodelos se calibran sin cambiar el código.")
        st.markdown("#### Alcances de esta prueba")
        st.markdown(
            "- Sin la herramienta se supone que nadie reacciona durante el día; en la realidad la jefatura reacciona a ojo.\n"
            "- El hospital virtual usa la misma estructura de colas que el modelo: la prueba mide cómo responde la "
            "herramienta a situaciones distintas, no si la estructura representa a la sala real.\n"
            "- Quien sale y vuelve no altera la fila en esta prueba; si no alcanza a volver, se cuenta aparte.")
        st.markdown("#### Lo que la prueba obligó a corregir")
        st.markdown(
            "- **La dotación ahorraba personal llenando la sala.** La primera versión solo cuidaba la espera: en el primer día "
            "común de prueba usaba 39 horas de personal en vez de 63,5, pero la sala pasaba 131 minutos colapsada en vez de 86. "
            "Ahora los puestos también deben evitar el colapso en 9 de cada 10 simulaciones.\n"
            "- **Salir de la sala era riesgoso en días raros.** De 44 pacientes que salieron, 29 no alcanzaron a volver, "
            "todos en días fuera de lo aprendido (todos llegan temprano, o brote, accidente y ventanilla caída sin el "
            "modo por defecto). En días comunes nunca falló. Ahora, con cualquier señal del detector, ese día no se "
            "ofrece salir.")


def frases_informe(dias, cat, nombre, det, quiebre) -> list[str]:
    n_dias = dias["dia"].nunique()
    n_tipos = dias["tipo"].nunique()
    comp = rigor.comparar(dias[dias["tipo"] == "normal"]).set_index("Medida")
    todo = rigor.comparar(dias).set_index("Medida")
    fuera = det[det["entrenamiento"] == "Fuera"]
    normal = det[det["tipo"] == "normal"]

    def de_a(medida, c=comp):
        return f"{coma(c.loc[medida, 'Sin la herramienta'], 0)} a {coma(c.loc[medida, 'Con la herramienta'], 0)}"
    ahorro = -comp.loc["Horas de personal", "Cambio (%)"]
    n_con = int(todo.loc["Minutos con la sala colapsada", "Días"])
    cl = rigor.clasificar_tipos(dias)
    por_clase = cl.groupby("Cómo se comporta el modelo")["tipo"].apply(lambda x: ", ".join(nombre[k].lower() for k in x))
    frases = [
        f"En los {n_dias} días comunes de prueba, el núcleo actual de la herramienta bajó la espera hasta la ventanilla "
        f"(P90) de {de_a('Espera hasta la ventanilla P90 (min)')} minutos, el tiempo que cada paciente espera en la sala "
        f"de {de_a('Minutos esperando en la sala (prom.)')} minutos en promedio y el tiempo con la sala colapsada de "
        f"{de_a('Minutos con la sala colapsada')} minutos al día, con un {coma(abs(ahorro), 0)} % "
        f"{'menos' if ahorro > 0 else 'más'} de horas de personal.",
        f"La hora que se le dice al paciente se cumplió con un margen de ±10 minutos en el "
        f"{coma(comp.loc['Hora anunciada a ±10 min (%)', 'Con la herramienta'], 0)} % de los casos, frente al "
        f"{coma(comp.loc['Hora anunciada a ±10 min (%)', 'Sin la herramienta'], 0)} % si solo se le da la hora de su cita.",
        f"Considerando los {n_tipos} tipos de día ({n_con} días), la sala estuvo colapsada "
        f"{coma(todo.loc['Minutos con la sala colapsada', 'Con la herramienta'], 0)} minutos al día con la herramienta y "
        f"{coma(todo.loc['Minutos con la sala colapsada', 'Sin la herramienta'], 0)} sin ella; la herramienta empeoró ese "
        f"indicador en {int(todo.loc['Minutos con la sala colapsada', 'Días en que empeora'])} de {n_con} días.",
    ]
    for clase in ["Como lo espera", "A medias", "Fuera de lugar"]:
        if clase in por_clase:
            frases.append(f"Tipos de día en que el modelo predice {clase.lower()}: {por_clase[clase]}.")
    frases.append(f"El detector avisó que el día se salía de lo aprendido en {int(fuera['alguno'].sum())} de "
                  f"{int(fuera['dias_'].sum())} días fuera de lo aprendido ({int(fuera['detecto'].sum())} por sobrecarga y "
                  f"el resto solo por holgura), y dio {int(normal['detecto'].sum())} falsas alarmas en "
                  f"{int(normal['dias_'].sum())} días comunes.")
    if len(quiebre):
        frases.append(f"El límite de la herramienta está cerca de x{coma(quiebre[0], 2)} la demanda de un día común: desde "
                      "ahí más de 1 de cada 10 pacientes espera más de 30 minutos en la sala aun redistribuyendo el personal.")
    return frases


# --------------------------------------------------------------------- 6. cómo funciona
PROFE = [
    ("28-10, 00:37", "Definir qué va a predecir el modelo: la espera del próximo paciente y la capacidad de la sala",
     "Simulación y Ventanilla: a qué hora llaman y a qué hora sale cada paciente, cuánto espera quien llega ahora y cuántos se atienden en 30 minutos"),
    ("28-10, 00:53", "Definir de manera tajante los datos de entrada y de salida, y cómo se usa esa salida",
     "Cada número del panel dice qué hacer con él (Recomendaciones) y abajo están las entradas y salidas de cada submodelo"),
    ("28-10, 01:51", "Pensarlo como una cañería: flujo de entrada, un bloqueo y un estanque que se llena",
     "Motor de colas con SimPy: ventanilla y puestos en serie, y la sala de espera como lo que se acumula"),
    ("28-10, 03:11", "Que el hospital reaccione antes de que la sala colapse",
     "Avisos con hora: cuándo se llena la sala y cuántas personas hacen falta, antes de que pase"),
    ("28-10, 04:20", "No confiar en que el paciente diga cuántos acompañantes trae",
     "Nunca se le pregunta: recepción los anota solo si los ve, y si no, el modelo los estima por edad y examen"),
    ("28-10, 05:48", "Centrarse en el tiempo del box, que es lo que mejor conoce el hospital",
     "Submodelo de despacho: minutos por examen y velocidad de cada funcionaria, aprendidos del registro"),
    ("28-10, 06:41", "Usar valores físicos medibles: las sillas y lo que el personal considera crítico",
     "Sala llena = 14 sillas; el colapso es lo que marca el personal con un toque"),
    ("28-10, 08:03", "La salida depende del tipo de examen, las urgencias, el personal presente y lo que demora cada especialista",
     "Dotación por franja, urgencias con prioridad, curva de glucosa y velocidad de cada funcionaria del turno"),
    ("28-10, 09:14", "El colapso no se define solo con pacientes: depende de los acompañantes, la edad y el examen",
     "Submodelo de ocupación física: personas = pacientes + acompañantes según edad y examen"),
    ("28-10, 12:13", "Cuántos agendados llegan y a qué hora, porque unos llegan antes",
     "Submodelo de llegadas: asistencia y anticipación por edad y examen"),
    ("28-10, 12:51", "Poder correr la hora a algunos pacientes cuando se viene un colapso",
     "Plan del día: citas que conviene correr, respetando el ayuno y la curva"),
    ("28-10, 11:26", "La hipótesis se comprueba modelando cada elemento del proceso",
     "Validación de cada submodelo por separado (El modelo que aprende) y del total (Verificación)"),
    ("18-11, 15:10", "Una prueba de concepto basada en las tareas formuladas",
     "Este panel sigue las cinco etapas del marco metodológico, una por objetivo específico"),
    ("18-11, 16:14", "Si registra una persona, debe haber un protocolo",
     "Un clic por evento, reglas de consistencia al ingresar y el toque cada media hora"),
    ("18-11, 16:45", "Sensores de ocupación volumétrica si hay recursos",
     "Entrada opcional: conteo o sensor. Si existe, el modelo aprende más rápido"),
    ("18-11, 17:34", "Si no, un modelo estadístico que estime el volumen con los pacientes registrados y aprenda cuando el encargado diga que la sala estaba repleta",
     "Exactamente el submodelo de ocupación: se reentrena con los toques de sala llena o colapsada"),
    ("18-11, 10:13", "Hablar de alcances y no de limitaciones",
     "La sección final de esta página se llama Alcances"),
    ("25-11, 01:17", "Explicar cómo se generan los datos de la simulación",
     "Esta página: \"Cómo se generan los pacientes virtuales\", con cada valor y su distribución"),
    ("25-11, 02:32", "Qué pasa cuando el modelo se enfrenta a algo que no conoce, y si se da cuenta de que va a fallar",
     "Detector de imprevistos con modo por defecto, en el panel y en Pruebas de rigor (botón \"Provocar un imprevisto\" en la Simulación)"),
    ("25-11, 05:07", "La preocupación del hospital: ¿voy a tomar acciones que empeoren mi situación?",
     "Pruebas de rigor: en cuántos días la herramienta empeoró cada medida. La prueba descubrió que la dotación ahorraba personal llenando la sala, y se corrigió"),
    ("25-11, 05:56", "Comparar el hospital sin y con el modelo",
     "Pruebas de rigor: cada día se vive dos veces con los mismos pacientes"),
    ("25-11, 07:28", "Medir lo que le interesa al hospital: que no esperen en la sala más de lo necesario y que la hora que se les dijo se cumpla",
     "Minutos esperando en la sala, pacientes con más de 30 min y hora anunciada a ±10 min"),
    ("25-11, 09:41", "Catalogar días: como lo espera, completamente fuera de lugar y a medias, con muchos días y extremos impensables",
     "Pruebas de rigor, Tipos de día: 10 tipos con 6 días cada uno, clasificados por el error del pronóstico"),
    ("25-11, 09:07", "Buscar el punto de estrés máximo: forzar al modelo a fallar",
     "Pruebas de rigor, Prueba de estrés: la demanda sube hasta x2,5"),
    ("25-11, 11:06", "Presentar el núcleo y el potencial",
     "Pruebas de rigor, Resultados para el informe: frases calculadas y lo que falta del núcleo"),
]


_M = Mundo()
GENERACION = [
    ("1. Agenda", "Citas por hora con el peak de 8:00 a 10:00; el lunes un 6 % más y el viernes un 12 % menos. Cada cita "
     "sortea edad, examen y programa", f"{', '.join(str(x) for x in _M.agenda_por_hora)} citas de las 8:00 a las 15:00"),
    ("2. ¿Se presenta?", "Para cada cita, una moneda cargada según la edad y el examen",
     "Llegan el " + ", ".join(f"{100 * v:.0f} %" for v in _M.asistencia.values()) + " (niños, adultos, mayores)"),
    ("3. ¿A qué hora llega?", "Hora de la cita más una desviación normal según la edad y el examen",
     "En promedio " + ", ".join(f"{-v[0]:.0f}" for v in _M.adelanto.values()) + " min antes (niños, adultos, mayores)"),
    ("4. Urgencias", "Proceso de Poisson: llegan al azar a lo largo del día", f"{coma(_M.urgencias_por_hora, 1)} por hora"),
    ("5. Ventanilla", "Duración lognormal (siempre positiva, con algunas atenciones largas)",
     f"{coma(_M.ventanilla[0], 2)} min en promedio"),
    ("6. Puesto", "Duración lognormal según el examen, multiplicada por la velocidad de la funcionaria",
     ", ".join(f"{coma(v[0], 1)}" for v in _M.box.values()) + " min (sangre, ayuno, curva)"),
    ("7. Acompañantes", "Poisson según la edad y el examen", "De 0,35 (adulto, sangre) a 1,5 (niño, curva)"),
    ("8. Personal", "Turno del día; 15 % de los días falta una funcionaria en la mañana", "7 puestos hasta las 10:00, 5 después, 2 ventanillas"),
    ("9. Toques del personal", "Personas en la sala más un error de juicio; sobre el umbral la marca es \"colapsada\"",
     f"Umbral {coma(_M.umbral_colapso, 0)} personas"),
]


def pagina_como():
    st.markdown("<div class='encabezado'><div><div class='titulo'>Cómo funciona</div>"
                "<div class='sub'>Qué pidió el profesor, cómo se alinea con el informe y qué significa cada número</div></div></div>",
                unsafe_allow_html=True)
    st.markdown("#### Lo que dijo el profesor y cómo lo resuelve el panel")
    st.caption("Con la hora del audio (28-10: retroalimentación de la presentación del informe 2; 18-11: correcciones al informe).")
    cols = st.columns(2)
    for i, (cuando, dijo, quedo) in enumerate(PROFE):
        with cols[i % 2].container(border=True):
            st.markdown(f"<span class='chip'>{cuando}</span> <b>{html.escape(dijo)}</b><br>"
                        f"<span class='nota'>Cómo quedó:</span> {html.escape(quedo)}", unsafe_allow_html=True)

    st.markdown("#### Cómo se alinea con el informe 2")
    tabla(pd.DataFrame([
        ("OE1", "Registro de eventos", "Tótem, ventanilla y puestos: un clic por evento, reglas de consistencia", "Simulación y Ventanilla (uso real)"),
        ("OE2", "Simulador", "Hospital virtual con SimPy, escenario base calibrado a 8 minutos de espera", "Escenarios"),
        ("OE3", "Indicadores por franja", "Mapa de calor, personas frente a 14 sillas, espera por etapa y P90", "Plan del día"),
        ("OE4", "Escenarios y contraste de la hipótesis", "81 escenarios con 30 réplicas y sensibilidad", "Escenarios"),
        ("OE5", "Verificación y validación", "Las cinco pruebas y el protocolo con datos reales", "Verificación"),
        ("Profesor", "Submodelos que aprenden", "Llegadas, despacho y ocupación física, reentrenados con cada día", "El modelo que aprende"),
    ], columns=["Objetivo", "Módulo", "Qué hace", "Dónde se ve"]))
    st.caption("Técnicas y herramientas de la Tabla 6 del marco metodológico: Python, SimPy, SQLite, pandas, NumPy, Streamlit, "
               "Plotly, SciPy, pytest y Git.")

    st.markdown("#### Cómo se generan los pacientes virtuales")
    st.markdown("No hay datos reales del laboratorio, así que un hospital virtual fabrica los días. Sus valores son "
                "inventados para la demostración y el modelo no los ve: solo ve lo que registraría el hospital real "
                "(agenda, turno, clics de ventanilla y puestos, toques del personal). Cada día se arma así:")
    tabla(pd.DataFrame(GENERACION, columns=["Paso", "Cómo se sortea", "Valor del hospital virtual"]))
    st.caption("Es el mismo criterio de las aerolíneas con sus pasajeros: de cada reserva se sortea si se presenta y a "
               "qué hora, y con eso se ve cuánto se llena la sala.")

    st.markdown("#### Qué significa cada número")
    for t_, d_ in GLOSARIO:
        st.markdown(f"**{t_}.** {d_}")

    st.markdown("#### Entradas y salidas")
    fuentes = {"1. Llegadas": "Agenda, número del tótem y confirmación en ventanilla", "2. Despacho": "Clics de ventanilla y puestos, turno del día",
               "3. Ocupación física": "Registro, acompañantes anotados, toques y, opcional, conteos o un sensor"}
    for nombre, clase in [("1. Llegadas", ModeloLlegadas), ("2. Despacho", ModeloDespacho), ("3. Ocupación física", ModeloOcupacion)]:
        with st.container(border=True):
            c1, c2, c3 = st.columns([2, 2, 1])
            c1.markdown(f"**{nombre}: entradas**\n" + "\n".join(f"- {e}" for e in clase.ENTRADAS))
            c2.markdown("**Salidas**\n" + "\n".join(f"- {x}" for x in clase.SALIDAS))
            c3.markdown(f"**Fuente**\n\n{fuentes[nombre]}")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Diccionario de datos del registro")
        tabla(pd.DataFrame(DICCIONARIO, columns=["Campo", "Qué guarda", "Quién lo registra"]))
        st.caption("Sin nombre, RUT ni datos clínicos: solo un número anónimo.")
    with c2:
        st.markdown("#### De dónde sale cada supuesto")
        tabla(pd.DataFrame(FICHA, columns=["Parámetro", "Valor inicial", "Origen", "Cómo se aprende"]))

    st.markdown("#### Alcances")
    st.markdown(
        "- Funciona con los eventos de la pantalla de recepción y de los puestos. Si falta uno, el modelo lo estima.\n"
        "- Las recomendaciones de dotación y de correr citas son un apoyo: la decisión es de la jefatura.\n"
        "- Con sensores de ocupación, como sugirió el profesor, la medición de la sala sería automática y el modelo aprendería más rápido.\n"
        "- Los datos de esta prueba son de un hospital virtual cuyos valores (citas por hora, asistencia, velocidades, "
        "acompañantes) son inventados para la demostración. Con el registro real se calibran los mismos submodelos sin cambiar el código.\n"
        "- El hospital virtual usa la misma estructura de colas que el modelo: la prueba muestra que el modelo aprende bien "
        "y que la herramienta calcula bien, no que la estructura represente a la sala real. Eso se comprueba con el "
        "protocolo de validación con datos reales (OE5).")


# El menú sigue el orden de lo que pidió el profesor: qué hace la herramienta, en qué se basa,
# cómo falla (25-11) y, al final, los objetivos específicos del informe (18-11).
pg = st.navigation({
    "La herramienta": [
        st.Page(pagina_simulacion, title="Simulación", url_path="simulacion", default=True),
        st.Page(pagina_real, title="Ventanilla (uso real)", url_path="ventanilla"),
        st.Page(pagina_plan, title="Plan del día", url_path="plan"),
    ],
    "¿En qué se basa?": [
        st.Page(pagina_aprende, title="El modelo que aprende", url_path="aprende"),
        st.Page(pagina_como, title="Cómo funciona", url_path="como-funciona"),
    ],
    "Forzarlo a fallar": [
        st.Page(pagina_rigor, title="Pruebas de rigor", url_path="rigor"),
    ],
    "Objetivos del informe": [
        st.Page(pagina_escenarios, title="Escenarios", url_path="escenarios"),
        st.Page(pagina_verificacion, title="Verificación", url_path="verificacion"),
    ],
}, position="top")
pg.run()
