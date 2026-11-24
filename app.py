"""Prueba de concepto: tiempos de atención y ocupación de la sala de toma de muestras.

Ejecutar con:  streamlit run app.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from poc import db, vivo
from poc.config import (FICHA, GRUPOS, HORIZONTE_MIN, JORNADA_MIN, NIVELES, SILLAS, TIPOS, Mundo, Prior, Servicio,
                        a_hora, etiqueta_franja)
from poc.pronostico import Estado, capacidad_maxima, estado_puestos, pronosticar
from poc.recomendacion import evaluar_acciones
from poc.submodelos import Modelo, ModeloDespacho, ModeloLlegadas, ModeloOcupacion
from poc.validacion import verdad_de_referencia

st.set_page_config(page_title="Sala de toma de muestras", layout="wide")

TINTA, ROJO, GRIS, GRIS_CLARO = "#111111", "#b3261e", "#6b6b6b", "rgba(17,17,17,0.13)"
DIAS_SEMANA = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]


# --------------------------------------------------------------------- utilidades
def nombre_dia(fecha: str) -> str:
    f = pd.Timestamp(fecha)
    return f"{DIAS_SEMANA[f.weekday()]} {f.day:02d}-{f.month:02d}-{f.year}"


def coma(x: float, dec: int = 1) -> str:
    return f"{x:.{dec}f}".replace(".", ",")


def hora(x) -> str:
    return a_hora(x) if pd.notna(x) else ""


def minutos(x) -> str:
    return "" if pd.isna(x) else f"{max(0, round(x)):.0f} min"


def tabla(df: pd.DataFrame, decimales: int = 1, estilo=None, **kw):
    """Muestra una tabla con coma decimal."""
    sty = df.style.format(precision=decimales, decimal=",", thousands=".", na_rep="")
    if estilo is not None:
        sty = estilo(sty)
    st.dataframe(sty, hide_index=True, width="stretch", **kw)


def colorear_estado(v):
    return {"Colapso probable": f"color: white; background-color: {ROJO}",
            "Riesgo": f"color: {ROJO}; font-weight: 600"}.get(v, "")


def ejes_hora(fig: go.Figure, titulo_y: str, alto: int = 360) -> go.Figure:
    ticks = list(range(0, HORIZONTE_MIN + 1, 60))
    fig.update_layout(template="simple_white", height=alto, margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", y=1.1, x=0), hovermode="x unified", font=dict(color=TINTA))
    fig.update_xaxes(tickvals=ticks, ticktext=[a_hora(t) for t in ticks], range=[0, JORNADA_MIN + 30])
    fig.update_yaxes(title=titulo_y, gridcolor="#e6e6e6", showgrid=True, rangemode="tozero")
    return fig


def grafico_sala(pr, umbral: float, real=None, pasado=None) -> go.Figure:
    b = pr.banda
    x = np.arange(len(b["p50"]))
    d = int(pr.t0)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x[d:], y=b["p90"][d:], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x[d:], y=b["p10"][d:], fill="tonexty", fillcolor=GRIS_CLARO, line=dict(width=0),
                             name="Rango esperable (80 %)"))
    fig.add_trace(go.Scatter(x=x[d:], y=b["p50"][d:], line=dict(color=TINTA, width=2.5), name="Pronóstico"))
    if pasado is not None:
        fig.add_trace(go.Scatter(x=pasado[0], y=pasado[1], line=dict(color=GRIS, width=2), name="Estimado con el registro"))
    if real is not None:
        fig.add_trace(go.Scatter(x=x, y=real[: len(x)], line=dict(color=ROJO, width=1.2, dash="dot"),
                                 name="Lo que pasó (hospital virtual)"))
    fig.add_hline(y=umbral, line=dict(color=ROJO, width=1.5, dash="dash"),
                  annotation_text=f"Colapso ({coma(umbral, 0)} personas)", annotation_position="top left")
    fig.add_hline(y=SILLAS, line=dict(color=GRIS, width=1, dash="dot"),
                  annotation_text=f"{SILLAS} sillas", annotation_position="bottom left")
    if pr.t0 > 0:
        fig.add_vline(x=pr.t0, line=dict(color=GRIS, width=1))
    return ejes_hora(fig, "Personas en la sala")


def grafico_esperas(t: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Bar(x=t["Franja"], y=t["Espera en ventanilla (min)"], name="Espera en ventanilla", marker_color=GRIS))
    fig.add_trace(go.Bar(x=t["Franja"], y=t["Espera por el puesto (min)"], name="Espera por el puesto", marker_color=TINTA))
    fig.update_layout(template="simple_white", barmode="stack", height=300, margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", y=1.15, x=0), yaxis_title="Minutos (promedio)")
    fig.update_xaxes(tickangle=-45)
    return fig


def tabla_franjas(t: pd.DataFrame, desde: int = 0):
    t = t.iloc[desde:].copy()
    for c in ["Capacidad (pac/h)", "Personas máx. (mediana)", "Personas máx. (P90)"]:
        t[c] = t[c].astype(int)
    for c in ["Uso de puestos (%)", "Uso de ventanillas (%)"]:
        t[c] = t[c].round(0).astype(int).astype(str) + " %"
    for c in ["Prob. sala llena", "Prob. de colapso"]:
        t[c] = (100 * t[c]).round(0).astype(int).astype(str) + " %"
    tabla(t, estilo=lambda s: s.map(colorear_estado, subset=["Estado"]))


def tabla_acciones(acciones: pd.DataFrame, movidas: pd.DataFrame):
    a = acciones.copy()
    for c in ["Uso de puestos en el peak (%)"]:
        a[c] = a[c].round(0).astype(int).astype(str) + " %"
    tabla(a, decimales=0)
    if len(movidas):
        st.markdown("**Citas que convendría correr** (avisar al paciente antes de que salga de su casa):")
        tabla(movidas.drop(columns="id_agenda"))


# --------------------------------------------------------------------- datos y modelo
db.asegurar()
N_HISTORIA = len(db.leer("dias").query("conjunto == 'historia'"))


def clave_datos() -> tuple:
    dias = db.leer("dias")
    return tuple(dias.loc[dias["cerrado"] == 1, "fecha"]), len(db.leer("conteos")), len(db.leer("marcas"))


@st.cache_resource(show_spinner="Calibrando los submodelos con el registro...")
def modelo_calibrado(n_historia: int, clave: tuple) -> Modelo:
    d = db.datos_entrenamiento(n_historia)
    if not len(d["agenda"]):
        return Modelo.solo_prior()
    return Modelo.ajustar(d["agenda"], d["registro"], d["conteos"], d["marcas"])


@st.cache_data(show_spinner="Pronosticando el día (cientos de réplicas)...")
def pronostico_previo(n_historia: int, clave: tuple, fecha: str, servicio: Servicio, replicas: int = 200):
    return pronosticar(modelo_calibrado(n_historia, clave), db.leer("agenda", fecha), servicio, replicas, semilla=11)


futuros = db.leer("dias").query("conjunto == 'futuro'")["fecha"].tolist()

st.sidebar.title("Sala de toma de muestras")
st.sidebar.caption("Prueba de concepto del Módulo Integrador INF-421. Estima los tiempos de cada paciente, "
                   "agendado o de urgencia, la capacidad de los puestos y la ocupación de la sala.")
pagina = st.sidebar.radio("Sección", ["Para el personal (en vivo)", "Planificación del día", "Calibración en el tiempo",
                                      "Validación", "Supuestos, entradas y salidas"])
st.sidebar.divider()
n_hist = st.sidebar.slider("Días de registro acumulados", 0, N_HISTORIA, N_HISTORIA,
                           help="No hay datos reales: el modelo parte con supuestos y se calibra con cada día "
                                "registrado. Mueve esto para ver cómo pronostica con más o menos días.")
modelo = modelo_calibrado(n_hist, clave_datos())
st.sidebar.caption(f"Con {n_hist} días el modelo usa {'solo los supuestos iniciales' if n_hist == 0 else 'lo calibrado con el registro'}. "
                   "Todos los pacientes son virtuales: no hay datos de pacientes reales.")


# --------------------------------------------------------------------- 1. en vivo
def pagina_vivo():
    st.header("Para el personal (en vivo)")
    st.caption("Lo que el sistema le diría al personal durante el día: cuándo se libera cada puesto, cuánto esperaría "
               "un paciente que llega ahora, cuántos se alcanzan a atender y a qué hora llamarán a cada uno. Los "
               "eventos los registran los sistemas que el hospital ya tiene, sin preguntarle nada al paciente.")
    c1, c2 = st.columns([2, 3])
    fecha = c1.selectbox("Día de la demostración", futuros, format_func=nombre_dia)
    t = vivo.reloj(fecha)
    cerrado = bool(db.leer("dias", fecha)["cerrado"].iloc[0])
    with c2:
        st.markdown(f"### Hora del sistema: {a_hora(t)}")
        b = st.columns(4)
        if b[0].button("Avanzar 15 min", disabled=cerrado or t >= JORNADA_MIN):
            vivo.avanzar(fecha, t + 15); st.rerun()
        if b[1].button("Avanzar 1 hora", disabled=cerrado or t >= JORNADA_MIN):
            vivo.avanzar(fecha, t + 60); st.rerun()
        if b[2].button("Cerrar el día", disabled=cerrado, help="Termina el día y lo suma a la calibración"):
            vivo.cerrar_dia(fecha); st.cache_resource.clear(); st.cache_data.clear(); st.rerun()
        if b[3].button("Reiniciar el día"):
            vivo.reiniciar_dia(fecha); st.cache_resource.clear(); st.cache_data.clear()
            st.session_state.pop("acciones_vivo", None); st.rerun()
    if cerrado:
        st.info("Este día ya está cerrado y forma parte de la calibración. Reinícialo para repetir la demostración.")
        return

    agenda = db.leer("agenda", fecha)
    servicio = db.servicio(fecha)
    r = vivo.registro(fecha)
    estado = Estado(t0=t, registro=r)
    pr = pronosticar(modelo, agenda, servicio, 120, semilla=5, estado=estado)
    ahora = vivo.resumen_ahora(r)
    mezcla = agenda["tipo"].value_counts(normalize=True).to_dict()

    m = st.columns(5)
    m[0].metric("Por pasar a ventanilla", ahora["por_ventanilla"])
    m[1].metric("Esperando el puesto", ahora["esperando_puesto"])
    m[2].metric("En los puestos", ahora["en_puesto"])
    m[3].metric("Atendidos", ahora["atendidos"])
    m[4].metric("Personas en la sala", coma(modelo.ocupacion.estimar_personas(r, t) if len(r) else 0.0, 0),
                help="Pacientes esperando más los acompañantes que el modelo espera según edad y examen")

    st.subheader("Si llega alguien ahora")
    c = st.columns(4)
    for col, (clave, nombre) in zip(c[:2], [("agendado", "Paciente agendado"), ("urgencia", "Urgencia")]):
        e = pr.sondas.get(clave, np.array([np.nan]))
        col.metric(f"{nombre} que llega ahora", f"{coma(np.nanmedian(e), 0)} min",
                   help=f"Mediana; en 9 de cada 10 casos, menos de {coma(np.nanpercentile(e, 90), 0)} min")
        col.caption(f"de espera hasta el puesto; a más tardar unos {coma(np.nanpercentile(e, 90), 0)} min")
    for col, w in zip(c[2:], (30, 60)):
        a = pr.atenciones(t, t + w)
        cap = capacidad_maxima(modelo, servicio, t, t + w, mezcla)
        col.metric(f"Atenciones en {w} min", f"{int(np.median(a))}",
                   help="Mediana de las tomas que empezarían en ese plazo")
        col.caption(f"Entre {int(np.percentile(a, 10))} y {int(np.percentile(a, 90))}; "
                    f"con los puestos siempre ocupados cabrían {int(cap)}")

    st.subheader("Puestos")
    ep = estado_puestos(modelo, r, servicio, t)
    ep["Velocidad"] = ep["Velocidad"].map(lambda v: f"{'más rápido' if v < 0.97 else 'más lento' if v > 1.03 else 'promedio'} ({coma(v, 2)})")
    for col in ["Minutos en el puesto", "Se libera en (min)", "A más tardar (min, P90)"]:
        ep[col] = ep[col].map(lambda v: "" if pd.isna(v) else coma(v, 0))
    tabla(ep)

    k0 = int(t // 30)
    prox = pr.tabla.iloc[k0: k0 + 4]
    criticas = prox[prox["Prob. de colapso"] >= 0.5]
    if len(criticas):
        f = criticas.iloc[0]
        st.error(f"Alerta: colapso probable en la franja {f['Franja']} (probabilidad {int(100 * f['Prob. de colapso'])} %, "
                 f"hasta {int(f['Personas máx. (P90)'])} personas).")
    elif (prox["Prob. de colapso"] >= 0.2).any():
        st.warning("Riesgo de colapso en las próximas dos horas.")
    else:
        st.success("Sin riesgo de colapso en las próximas dos horas.")
    if st.button("¿Qué conviene hacer? (comparar acciones)"):
        with st.spinner("Probando acciones con el modelo..."):
            st.session_state["acciones_vivo"] = (fecha, t, *evaluar_acciones(modelo, agenda, servicio, estado, 60)[:2])
    av = st.session_state.get("acciones_vivo")
    if av and av[0] == fecha and av[1] == t:
        tabla_acciones(av[2], av[3])
    st.plotly_chart(grafico_sala(pr, modelo.ocupacion.umbral, pasado=serie_estimada(r, t)), width="stretch")
    st.caption("La línea es la mediana minuto a minuto. La probabilidad de colapso mira el máximo de cada franja en cada "
               "réplica, por eso puede ser alta aunque la mediana quede bajo la línea roja.")

    st.subheader("Pacientes en espera: a qué hora los llamarían")
    pp = pr.por_paciente.set_index("id")
    if len(r):
        esperan = r[r["llamado1"].isna() | ((r["tipo"] == "Curva de glucosa") & r["fin1"].notna() & r["llamado2"].isna())].copy()
        if len(esperan):
            esperan["id"] = "v" + esperan["id_visita"].astype(int).astype(str)
            esperan = esperan.join(pp, on="id", rsuffix="_p")
            # Ya tuvo la primera toma: espera la segunda de la curva. "llamado2_p" es la columna del
            # pronóstico (el registro ya trae su propia "llamado2").
            entre = esperan["llamado1"].notna()
            esperan["cuando"] = np.where(entre, esperan["llamado2_p"], esperan["llamado"])
            esperan["tarde"] = np.where(entre, esperan["llamado2_p90"], esperan["llamado_p90"])
            vista = pd.DataFrame({
                "Llegó": esperan["llegada"].map(hora), "Grupo": esperan["grupo"], "Examen": esperan["tipo"],
                "Urgencia": esperan["urgencia"].map({True: "Sí", False: ""}),
                "Dónde está": np.where(esperan["confirmacion"].isna(), "Ventanilla",
                                       np.where(esperan["llamado1"].isna(), "Esperando el puesto", "Entre tomas (curva)")),
                "Lo llamarían a las": esperan["cuando"].map(hora),
                "A más tardar": esperan["tarde"].map(hora)})
            tabla(vista)
        else:
            st.caption("No hay pacientes esperando.")
    st.subheader("Próximas citas (hora siguiente)")
    llegados = set(r["id_agenda"].dropna().astype(int)) if len(r) else set()
    prox_c = agenda[(agenda["hora_agendada"] >= t) & (agenda["hora_agendada"] < t + 60) & ~agenda["id_agenda"].isin(llegados)].copy()
    if len(prox_c):
        prox_c["id"] = "a" + prox_c["id_agenda"].astype(int).astype(str)
        prox_c = prox_c.join(pp, on="id")
        tabla(pd.DataFrame({"Cita": prox_c["hora_agendada"].map(hora), "Grupo": prox_c["grupo"], "Examen": prox_c["tipo"],
                            "Prob. de que venga": (100 * prox_c["prob_llega"].fillna(0)).round(0).astype(int).astype(str) + " %",
                            "Llegaría a las": prox_c["llegada"].map(hora),
                            "Lo llamarían a las": prox_c["llamado"].map(hora),
                            "Espera estimada": prox_c["espera"].map(minutos)}))

    with st.expander("Registrar a mano (cada evento es un clic o lo captura un sistema que ya existe)"):
        c = st.columns(4)
        with c[0]:
            st.markdown("**Tótem**")
            pendientes = agenda[~agenda["id_agenda"].isin(llegados)]
            opciones = {int(f.id_agenda): f"{a_hora(f.hora_agendada)} · {f.grupo} · {f.tipo}" for f in pendientes.itertuples()}
            cita = st.selectbox("Cita", list(opciones), format_func=opciones.get) if opciones else None
            if st.button("Registrar llegada", disabled=cita is None):
                vivo.registrar_llegada(fecha, t, agenda, cita); st.rerun()
            g = st.selectbox("Urgencia sin cita", GRUPOS)
            if st.button("Registrar urgencia"):
                vivo.registrar_llegada(fecha, t, agenda, None, g); st.rerun()
        with c[1]:
            st.markdown("**Ventanilla**")
            if st.button("Llamar número a ventanilla"):
                st.toast(vivo.llamar_ventanilla(fecha, t, servicio.n_ventanillas) or "No hay nadie o las ventanillas están ocupadas"); st.rerun()
            if st.button("Confirmar cita"):
                st.toast(vivo.confirmar(fecha, t) or "No hay nadie en ventanilla"); st.rerun()
        with c[2]:
            st.markdown("**Puestos**")
            if st.button("Llamar al siguiente"):
                st.toast(vivo.llamar_puesto(fecha, t, servicio) or "No hay a quién llamar o no hay puesto libre"); st.rerun()
            ocupados = sorted(vivo.puestos_ocupados(r)) if len(r) else []
            p = st.selectbox("Puesto", ocupados) if ocupados else None
            if st.button("Terminar toma", disabled=p is None):
                vivo.terminar(fecha, t, int(p)); st.rerun()
        with c[3]:
            st.markdown("**Estado de la sala** (un toque)")
            for nivel, texto in zip(NIVELES, ["Normal", "Llena (sin sillas libres)", "Colapsada"]):
                if st.button(texto, key=f"marca_{nivel}"):
                    vivo.marcar_estado(fecha, t, nivel); st.toast("Marca guardada")
            n = st.number_input("Conteo rápido (opcional)", 0, 80, 0)
            if st.button("Guardar conteo"):
                vivo.registrar_conteo(fecha, t, int(n)); st.toast("Conteo guardado")


def serie_estimada(r: pd.DataFrame, t: float):
    xs = np.arange(0, int(t) + 1, 2)
    if not len(r):
        return xs, np.zeros(len(xs))
    return xs, np.array([modelo.ocupacion.estimar_personas(r, x) for x in xs])


# --------------------------------------------------------------------- 2. planificación
def pagina_planificacion():
    st.header("Planificación del día")
    st.caption("Antes de que empiece el día, solo con la agenda y el turno: cuántos pacientes vendrán, cuándo se "
               "llena la sala, dónde se forma la espera y qué recursos hacen falta.")
    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    fecha = c1.selectbox("Día", futuros, format_func=nombre_dia)
    base = db.servicio(fecha)
    pm = c2.number_input("Puestos hasta las 10:00", 1, 7, base.puestos_manana)
    pt = c3.number_input("Puestos desde las 10:00", 1, 7, base.puestos_tarde)
    nv = c4.number_input("Ventanillas", 1, 4, base.n_ventanillas)
    servicio = Servicio(puestos_manana=int(pm), puestos_tarde=int(pt), n_ventanillas=int(nv), tecnologos=base.tecnologos)
    agenda = db.leer("agenda", fecha)
    pr = pronostico_previo(n_hist, clave_datos(), fecha, servicio)
    t = pr.tabla
    k = pr.franja_pico
    m = st.columns(4)
    m[0].metric("Pacientes del día", f"{int(np.median(pr.total_pacientes))}",
                help=f"{len(agenda)} citas más las urgencias; rango esperable de {int(np.percentile(pr.total_pacientes, 10))} "
                     f"a {int(np.percentile(pr.total_pacientes, 90))}")
    m[0].caption(f"{len(agenda)} citas; entre {int(np.percentile(pr.total_pacientes, 10))} y "
                 f"{int(np.percentile(pr.total_pacientes, 90))} contando urgencias e inasistencias")
    m[1].metric("Franja de mayor llenado", etiqueta_franja(k))
    m[2].metric("Peor espera (9 de cada 10 pacientes, menos de)", f"{coma(np.nanmax(t['Espera total P90 (min)']), 0)} min")
    m[3].metric("Franjas con colapso probable", int((t["Estado"] == "Colapso probable").sum()))

    real = None
    if st.checkbox("Mostrar lo que pasó en el hospital virtual (solo para la demostración)"):
        real = db.leer("verdad_personas", fecha).sort_values("minuto")["personas"].to_numpy()
    st.plotly_chart(grafico_sala(pr, pr.umbral, real), width="stretch")
    st.markdown("**Dónde se forma la espera**")
    st.plotly_chart(grafico_esperas(t), width="stretch")
    pk = t.iloc[:4]
    donde = "en la ventanilla" if pk["Espera en ventanilla (min)"].mean() > pk["Espera por el puesto (min)"].mean() else "por el puesto"
    st.caption(f"En el peak (8:00 a 10:00) la espera se forma sobre todo {donde}: uso de ventanillas "
               f"{coma(pk['Uso de ventanillas (%)'].mean(), 0)} % y de puestos {coma(pk['Uso de puestos (%)'].mean(), 0)} %. "
               "Es lo que plantea la hipótesis de diagnóstico del informe 2, ahora medible con el registro.")
    tabla_franjas(t)

    st.subheader("Recursos: qué conviene hacer")
    st.caption("Se prueba con el mismo modelo qué pasa si se abre otra ventanilla, se habilita un puesto más o se "
               f"corren hasta 10 citas a la franja holgada más cercana (los exámenes en ayuno no pasan de las 10:30).")
    if st.button("Comparar acciones", type="primary"):
        with st.spinner("Probando acciones..."):
            st.session_state["acciones"] = (fecha, servicio, *evaluar_acciones(modelo, agenda, servicio)[:2])
    ac = st.session_state.get("acciones")
    if ac and ac[0] == fecha and ac[1] == servicio:
        tabla_acciones(ac[2], ac[3])

    st.subheader("Tiempos estimados de cada cita")
    pp = pr.por_paciente.set_index("id")
    ag = agenda.copy(); ag["id"] = "a" + ag["id_agenda"].astype(int).astype(str)
    ag = ag.join(pp, on="id")
    tabla(pd.DataFrame({"Cita": ag["hora_agendada"].map(hora), "Grupo": ag["grupo"], "Examen": ag["tipo"],
                        "Prob. de que venga": (100 * ag["prob_llega"].fillna(0)).round(0).astype(int).astype(str) + " %",
                        "Llegaría a las": ag["llegada"].map(hora), "Lo llamarían a las": ag["llamado"].map(hora),
                        "Espera estimada": ag["espera"].map(minutos), "Saldría a las": ag["salida"].map(hora)}),
          height=320)


# --------------------------------------------------------------------- 3. calibración
def pagina_calibracion():
    st.header("Calibración en el tiempo")
    st.markdown("No hay datos reales del laboratorio. Por eso el modelo **parte con supuestos** (lo declarado por el "
                "servicio y lo supuesto en el informe 2) y **se calibra solo** con cada día que se registra. Cada "
                "supuesto vale como unos pocos datos: con pocos días manda el supuesto, con muchos manda lo observado.")
    st.caption(f"Ahora el modelo usa {n_hist} días de registro (se cambia en la barra lateral). Al lado de cada valor "
               "está el verdadero del hospital virtual, que el modelo nunca ve, para comprobar que se acerca.")
    prior, mundo = Prior(), Mundo()
    ml, md, mo = modelo.llegadas, modelo.despacho, modelo.ocupacion
    ref = verdad_de_referencia()

    st.subheader("1. Llegadas")
    filas = []
    for g in GRUPOS:
        filas.append({"Grupo": g, "Llegan: supuesto": f"{100 * prior.asistencia:.0f} %",
                      "Llegan: calibrado": f"{coma(np.mean([100 * ml.asistencia[(g, t)] for t in TIPOS]))} %",
                      "Llegan: verdad": f"{coma(ref[f'Llegan: {g}'])} %",
                      "Min. antes: supuesto": -prior.adelanto_media,
                      "Min. antes: calibrado": -np.mean([ml.adelanto_media[(g, t)] for t in TIPOS]),
                      "Min. antes: verdad": ref[f"Anticipación: {g}"]})
    tabla(pd.DataFrame(filas))
    with st.expander("Detalle por grupo y examen"):
        tabla(ml.resumen())

    st.subheader("2. Despacho")
    c1, c2 = st.columns(2)
    with c1:
        e = md.resumen_examenes()
        e.insert(1, "Supuesto", prior.box_media)
        e.insert(3, "Verdad", [ref[f"Puesto: {t}"] for t in TIPOS])
        tabla(e, decimales=2)
        st.markdown(f"Ventanilla: supuesto {coma(prior.ventanilla_media)} min, calibrado {coma(md.ventanilla[0], 2)} min, "
                    f"verdad {coma(ref['Ventanilla'], 2)} min ({md.n_ventanilla} atenciones observadas).")
    with c2:
        g = float(np.exp(np.mean(np.log(list(mundo.velocidad_tm.values())))))
        tt = md.resumen_tecnologos()
        tt["Verdad"] = tt["Tecnólogo"].map(lambda k: mundo.velocidad_tm.get(k, np.nan) / g)
        tabla(tt, decimales=2)

    st.subheader("3. Ocupación física")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("Acompañantes por paciente, calibrado")
        tabla(mo.resumen().reset_index(), decimales=2)
    with c2:
        st.markdown("Verdad del hospital virtual")
        tabla(pd.DataFrame([{"Grupo": g, **{t: mundo.acompanantes[(g, t)] for t in TIPOS}} for g in GRUPOS]), decimales=2)
    st.markdown(f"Se aprende de las marcas del personal: **\"llena\" significa 14 sillas ocupadas**, un número físico "
                f"conocido, y eso fija cuántas personas trae cada paciente; **\"colapsada\"** fija el umbral. Umbral "
                f"calibrado: {coma(mo.umbral)} personas (supuesto {coma(prior.umbral_colapso, 0)}, verdad "
                f"{coma(mundo.umbral_colapso, 0)}). Se usaron {mo.n_marcas} marcas y {mo.n_conteos} conteos opcionales.")

    st.subheader("Cómo converge")
    cal = db.leer("calibracion")
    opciones = {"Ventanilla (min)": "Ventanilla", "Puesto, sangre (min)": "Puesto: Sangre",
                "Llegan los adultos mayores (%)": "Llegan: Adulto mayor (65+)",
                "Anticipación de los adultos mayores (min)": "Anticipación: Adulto mayor (65+)",
                "Umbral de colapso (personas)": "Umbral de colapso"}
    elegido = st.selectbox("Parámetro", list(opciones))
    col = opciones[elegido]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=cal["Días de registro"], y=cal[col], mode="lines+markers", line=dict(color=TINTA, width=2.5),
                             name="Calibrado"))
    fig.add_hline(y=ref[col], line=dict(color=ROJO, dash="dash"), annotation_text="Verdad del hospital virtual")
    fig.update_layout(template="simple_white", height=300, margin=dict(l=10, r=10, t=30, b=10),
                      xaxis_title="Días de registro", yaxis_title=elegido, legend=dict(orientation="h", y=1.15))
    st.plotly_chart(fig, width="stretch")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=cal["Días de registro"], y=cal["Error en la hora de llamado (min)"], mode="lines+markers",
                             line=dict(color=TINTA, width=2.5), name="Error en la hora de llamado (min)"))
    fig.add_trace(go.Scatter(x=cal["Días de registro"], y=cal["Error de personas en la sala"], mode="lines+markers",
                             line=dict(color=ROJO, width=2, dash="dash"), name="Error en personas en la sala"))
    fig.update_layout(template="simple_white", height=300, margin=dict(l=10, r=10, t=30, b=10),
                      xaxis_title="Días de registro", legend=dict(orientation="h", y=1.15))
    st.plotly_chart(fig, width="stretch")
    st.caption("Errores medidos en días que el modelo no vio. La mayor parte de la mejora llega en las primeras dos "
               "semanas de registro.")


# --------------------------------------------------------------------- 4. validación
def pagina_validacion():
    st.header("Validación")
    st.markdown("El profesor planteó que la comprobación de la hipótesis está en **poder modelar cada elemento del "
                "proceso**. Por eso se valida cada submodelo por separado y después el modelo completo. Se calibró con "
                "30 días y se probó con 10 que el modelo no vio, comparando con lo que pasó en el hospital virtual.")
    sub = db.leer("validacion_submodelos")
    s = sub.copy()
    for c in ["Solo supuestos", "Calibrado"]:
        s[c] = [f"{coma(100 * v, 0)} %" if ("rango" in med or "Acierto" in med) else coma(v, 2)
                for v, med in zip(sub[c], sub["Medida"])]
    tabla(s[["Submodelo", "Medida", "Solo supuestos", "Calibrado"]], height=35 * len(s) + 40)
    g = sub.set_index("Medida")
    st.markdown(
        f"- **Tiempos para el personal.** A las 9:00, la hora en que llamarán a cada paciente de la hora y media siguiente "
        f"se estima con un error medio de {coma(g.loc['Error en la hora de llamado (min)', 'Calibrado'])} min "
        f"(con los supuestos iniciales, {coma(g.loc['Error en la hora de llamado (min)', 'Solo supuestos'])} min); ese error "
        f"incluye no saber a qué hora llegará quien todavía no llega. Las "
        f"atenciones de los próximos 30 y 60 minutos quedaron dentro del rango el "
        f"{coma(100 * g.loc['Atenciones reales dentro del rango', 'Calibrado'], 0)} % de las veces.\n"
        f"- **Despacho.** La ventanilla y los tiempos por examen y tecnólogo son lo que más gana con la calibración.\n"
        f"- **Llegadas.** El total del día no se puede acertar mejor que unos ±5 pacientes: quién falta y cuántas "
        f"urgencias llegan es azar. Lo que importa es que el rango sea honesto.\n"
        f"- **Ocupación física.** Los acompañantes calibrados se acercan a la verdad (error "
        f"de {coma(g.loc['Error en acompañantes por paciente', 'Solo supuestos'], 2)} a "
        f"{coma(g.loc['Error en acompañantes por paciente', 'Calibrado'], 2)} por paciente). El estado que marca el personal "
        f"se acierta en 9 de cada 10 casos con o sin calibrar, porque el ruido de juzgar la sala domina.")

    st.subheader("Modelo completo: personas en la sala y alertas")
    res = db.leer("validacion_resumen")
    ver = res.rename(columns={"MAE (personas)": "Error medio (personas)", "Cobertura banda 80%": "Dentro del rango",
                              "Detectadas": "Avisadas como colapso probable", "Falsas alarmas": "Colapso probable que no ocurrió"})
    ver["Dentro del rango"] = (100 * ver["Dentro del rango"]).round(0).astype(int).astype(str) + " %"
    tabla(ver[["Momento", "Modelo", "Error medio (personas)", "Dentro del rango", "Franjas colapsadas",
               "Avisadas como colapso probable", "Con aviso de riesgo", "Colapso probable que no ocurrió", "Avisos sin colapso"]])
    st.caption("Una franja cuenta como colapsada si en algún minuto hubo más personas que el umbral verdadero del hospital "
               "virtual. \"Colapso probable\" es una probabilidad de 50 % o más; \"aviso de riesgo\", de 20 % o más.")
    st.subheader("Alcance de esta validación")
    st.markdown("El hospital virtual usa la misma estructura de colas que el modelo, así que esta prueba demuestra que "
                "el modelo **se calibra bien solo** y que sus estimaciones son útiles si la estructura es correcta. Que "
                "la estructura represente a la sala real se comprueba recién con el registro del hospital: basta "
                "reemplazar a los pacientes virtuales por los eventos reales, porque el formato es el mismo.")


# --------------------------------------------------------------------- 5. supuestos, entradas y salidas
def pagina_supuestos():
    st.header("Supuestos, entradas y salidas")
    st.subheader("De dónde sale cada valor y cómo se calibra")
    tabla(pd.DataFrame(FICHA, columns=["Parámetro", "Valor inicial", "Origen", "Cómo se calibra"]))
    st.caption("Lo declarado por el servicio queda fijo. Todo lo demás parte de un supuesto y se corrige con el registro.")

    st.subheader("Los tres submodelos")
    fuentes = {"1. Llegadas": "Agenda y tótem de número de atención",
               "2. Despacho": "Pantalla de ventanilla, admisión, sistema de llamado al puesto y turno del día",
               "3. Ocupación física": "Registro, toque de \"sala llena/colapsada\" y, opcional, conteos o un sensor"}
    for nombre, clase in [("1. Llegadas", ModeloLlegadas), ("2. Despacho", ModeloDespacho),
                          ("3. Ocupación física", ModeloOcupacion)]:
        with st.container(border=True):
            st.markdown(f"#### {nombre}")
            c1, c2, c3 = st.columns(3)
            c1.markdown("**Entradas**\n" + "\n".join(f"- {e}" for e in clase.ENTRADAS))
            c2.markdown("**Salidas**\n" + "\n".join(f"- {x}" for x in clase.SALIDAS))
            c3.markdown(f"**Fuente del dato**\n\n{fuentes[nombre]}")
    with st.container(border=True):
        st.markdown("#### Modelo general (la cañería)")
        st.markdown("Los pacientes entran según el submodelo de **llegadas**, pasan por la ventanilla y los puestos a la "
                    "velocidad del submodelo de **despacho**, y lo que se acumula en el camino es la sala de espera, que "
                    "el submodelo de **ocupación física** traduce en personas. El día se simula cientos de veces y de "
                    "ahí sale, para cada paciente y cada franja, un valor típico y un rango.")
        c1, c2 = st.columns(2)
        c1.markdown("**Entradas**\n- Agenda del día\n- Turno: puestos, tecnólogos y ventanillas\n- Lo registrado hasta ahora")
        c2.markdown("**Salidas**\n- Hora estimada de llamado y espera de cada paciente, agendado o de urgencia\n"
                    "- Cuándo se libera cada puesto y cuántos se atienden en 30 o 60 minutos\n"
                    "- Pacientes del día, franja pico y personas en la sala\n"
                    "- Probabilidad de sala llena y de colapso por franja\n- Qué acción conviene (ventanilla, puesto o correr citas)")

    st.subheader("Objetivos específicos sugeridos (según la retroalimentación del 28-10)")
    st.markdown("El profesor criticó que los objetivos eran tareas. Una forma de ordenarlos es un objetivo por submodelo, "
                "cada uno medible, y la prueba de concepto muestra un avance de cada uno:")
    tabla(pd.DataFrame([
        ("OE1", "Modelar la capacidad de despacho (ventanilla y puestos) según examen y tecnólogo",
         "Error por toma menor que con el supuesto inicial", "Validación: despacho"),
        ("OE2", "Modelar la ocupación física de la sala según grupo etario y examen",
         "Estado de la sala acertado en 9 de cada 10 marcas", "Validación: ocupación física"),
        ("OE3", "Modelar la llegada de los pacientes agendados y de urgencia",
         "Total del día dentro del rango esperable", "Validación: llegadas"),
        ("OE4", "Integrar los submodelos para estimar tiempos de cada paciente y avisar antes del colapso",
         "Hora de llamado con error menor a 10 min; aviso antes de la franja colapsada", "Para el personal (en vivo)"),
        ("OE5", "Calibrar el modelo con el registro diario y definir la validación con datos reales",
         "Parámetros que se acercan a la verdad con los días", "Calibración en el tiempo"),
    ], columns=["Objetivo", "Qué se logra", "Cómo se mide", "Dónde se ve en la prueba"]))

    st.subheader("Alcances")
    st.markdown(
        "- Funciona con los eventos que ya registran los sistemas del hospital. Si un evento falta, el modelo lo estima.\n"
        "- Los acompañantes se estiman con el toque de \"sala llena\" (14 sillas). Con sensores de ocupación volumétrica "
        "en la sala, como sugirió el profesor, la medición sería automática y el modelo se calibraría más rápido.\n"
        "- Las citas que propone correr respetan el ayuno y la curva de glucosa; llamar al paciente es decisión del personal.\n"
        "- Los datos de esta prueba son de un hospital virtual. Con el registro real se calibran los mismos submodelos "
        "sin cambiar el código.")


{"Para el personal (en vivo)": pagina_vivo, "Planificación del día": pagina_planificacion,
 "Calibración en el tiempo": pagina_calibracion, "Validación": pagina_validacion,
 "Supuestos, entradas y salidas": pagina_supuestos}[pagina]()
