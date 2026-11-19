"""Prueba de concepto: pronóstico de la ocupación de la sala de toma de muestras.

Ejecutar con:  streamlit run app.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from poc import db, vivo
from poc.config import (GRUPOS, HORIZONTE_MIN, JORNADA_MIN, SILLAS, TIPOS, Mundo, Prior, Servicio,
                        a_hora, etiqueta_franja)
from poc.pronostico import Estado, pronosticar
from poc.recomendacion import recomendar
from poc.submodelos import Modelo, ModeloDespacho, ModeloLlegadas, ModeloOcupacion

st.set_page_config(page_title="Sala de toma de muestras", layout="wide")

TINTA, ROJO, GRIS, GRIS_CLARO = "#111111", "#b3261e", "#6b6b6b", "rgba(17,17,17,0.13)"
DIAS_SEMANA = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]


def nombre_dia(fecha: str) -> str:
    f = pd.Timestamp(fecha)
    return f"{DIAS_SEMANA[f.weekday()]} {f.day:02d}-{f.month:02d}-{f.year}"


def coma(x: float, dec: int = 1) -> str:
    return f"{x:.{dec}f}".replace(".", ",")


def ejes_hora(fig: go.Figure, titulo_y: str, alto: int = 380) -> go.Figure:
    ticks = list(range(0, HORIZONTE_MIN + 1, 60))
    fig.update_layout(template="simple_white", height=alto, margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", y=1.08, x=0), hovermode="x unified",
                      font=dict(color=TINTA))
    fig.update_xaxes(tickvals=ticks, ticktext=[a_hora(t) for t in ticks], range=[0, JORNADA_MIN + 30])
    fig.update_yaxes(title=titulo_y, gridcolor="#e6e6e6", showgrid=True, rangemode="tozero")
    return fig


def grafico_pronostico(pr, umbral: float, real: np.ndarray | None = None, pasado: tuple | None = None,
                       titulo_y: str = "Personas en la sala") -> go.Figure:
    b = pr.banda
    x = np.arange(len(b["p50"]))
    desde = int(pr.t0)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x[desde:], y=b["p90"][desde:], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x[desde:], y=b["p10"][desde:], fill="tonexty", fillcolor=GRIS_CLARO,
                             line=dict(width=0), name="Rango esperable (80%)"))
    fig.add_trace(go.Scatter(x=x[desde:], y=b["p50"][desde:], line=dict(color=TINTA, width=2.5), name="Pronóstico (mediana)"))
    if pasado is not None:
        fig.add_trace(go.Scatter(x=pasado[0], y=pasado[1], line=dict(color=GRIS, width=2), name="Estimado con el registro"))
    if real is not None:
        fig.add_trace(go.Scatter(x=x, y=real[: len(x)], line=dict(color=ROJO, width=1.2, dash="dot"),
                                 name="Lo que pasó (mundo virtual)"))
    fig.add_hline(y=umbral, line=dict(color=ROJO, width=1.5, dash="dash"),
                  annotation_text=f"Colapso ({coma(umbral, 0)} personas)", annotation_position="top left")
    fig.add_hline(y=SILLAS, line=dict(color=GRIS, width=1, dash="dot"),
                  annotation_text=f"{SILLAS} sillas", annotation_position="bottom left")
    if pr.t0 > 0:
        fig.add_vline(x=pr.t0, line=dict(color=GRIS, width=1))
    return ejes_hora(fig, titulo_y)


def colorear_estado(v):
    return {"Colapso probable": f"color: white; background-color: {ROJO}",
            "Riesgo": f"color: {ROJO}; font-weight: 600"}.get(v, "")


def tabla(df: pd.DataFrame, decimales: int = 1, estilo=None, **kw):
    """Muestra una tabla con coma decimal y sin ceros de relleno."""
    sty = df.style.format(precision=decimales, decimal=",", thousands=".", na_rep="")
    if estilo is not None:
        sty = estilo(sty)
    st.dataframe(sty, hide_index=True, width="stretch", **kw)


def tabla_franjas(t: pd.DataFrame):
    t = t.copy()
    for c in ["Capacidad de despacho (pac/h)", "Personas máx. (mediana)", "Personas máx. (P90)"]:
        t[c] = t[c].astype(int)
    t["Prob. de colapso"] = (100 * t["Prob. de colapso"]).round(0).astype(int).astype(str) + " %"
    tabla(t, estilo=lambda s: s.map(colorear_estado, subset=["Estado"]))


# --------------------------------------------------------------------- datos y modelo
db.asegurar()


def clave_modelo() -> tuple:
    dias = db.leer("dias")
    cerrados = tuple(dias.loc[dias["cerrado"] == 1, "fecha"])
    return cerrados, len(db.leer("conteos")), len(db.leer("marcas"))


@st.cache_resource(show_spinner="Entrenando los submodelos con el registro...")
def modelo_entrenado(clave: tuple) -> Modelo:
    d = db.datos_entrenamiento()
    return Modelo.ajustar(d["agenda"], d["registro"], d["conteos"], d["marcas"])


@st.cache_data(show_spinner="Pronosticando el día (cientos de réplicas)...")
def pronostico_cacheado(clave: tuple, fecha: str, servicio: Servicio, replicas: int):
    return pronosticar(modelo_entrenado(clave), db.leer("agenda", fecha), servicio, replicas, semilla=11)


modelo = modelo_entrenado(clave_modelo())
futuros = db.leer("dias").query("conjunto == 'futuro'")["fecha"].tolist()

st.sidebar.title("Sala de toma de muestras")
st.sidebar.caption("Prueba de concepto del Módulo Integrador INF-421. Pronostica la ocupación de la sala "
                   "de espera del laboratorio y avisa antes de que colapse.")
pagina = st.sidebar.radio("Sección", ["Pronóstico del día", "Recepción en vivo", "Aprendizaje del modelo",
                                      "Validación de la hipótesis", "Entradas y salidas"])
st.sidebar.divider()
n_cerrados = len(clave_modelo()[0])
st.sidebar.markdown(f"**Modelo entrenado con {n_cerrados} días de registro.**")
st.sidebar.caption("Todos los pacientes son virtuales: los genera un hospital simulado con valores que el "
                   "modelo no conoce. No hay datos de pacientes reales.")


# --------------------------------------------------------------------- 1. pronóstico
def pagina_pronostico():
    st.header("Pronóstico del día")
    st.caption("Con la agenda del día y la dotación del turno, el modelo pronostica cuántas personas habrá en la "
               "sala de espera minuto a minuto y en qué franjas es probable que colapse.")
    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    fecha = c1.selectbox("Día", futuros, format_func=nombre_dia)
    base = db.servicio(fecha)
    pm = c2.number_input("Puestos hasta las 10:00", 1, 7, base.puestos_manana)
    pt = c3.number_input("Puestos desde las 10:00", 1, 7, base.puestos_tarde)
    nv = c4.number_input("Ventanillas", 1, 4, base.n_ventanillas)
    servicio = Servicio(puestos_manana=int(pm), puestos_tarde=int(pt), n_ventanillas=int(nv),
                        ventanilla_media=base.ventanilla_media)
    agenda = db.leer("agenda", fecha)
    pr = pronostico_cacheado(clave_modelo(), fecha, servicio, 200)
    t = pr.tabla
    k = pr.franja_pico
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Citas agendadas", len(agenda))
    m2.metric("Franja de mayor llenado", etiqueta_franja(k))
    m3.metric("Personas en el pico", f"{int(t.loc[k, 'Personas máx. (mediana)'])} a {int(t.loc[k, 'Personas máx. (P90)'])}",
              help="Mediana y percentil 90 del máximo de personas en esa franja")
    m4.metric("Franjas con colapso probable", int((t["Estado"] == "Colapso probable").sum()))

    real = None
    if st.checkbox("Mostrar lo que pasó en el mundo virtual (solo para la demostración)"):
        real = db.leer("verdad_personas", fecha).sort_values("minuto")["personas"].to_numpy()
    st.plotly_chart(grafico_pronostico(pr, pr.umbral, real), width="stretch")
    st.caption("La línea es la mediana minuto a minuto. La probabilidad de colapso mira el máximo de cada franja "
               "en cada réplica, por eso puede ser alta aunque la mediana quede bajo la línea roja.")
    tabla_franjas(t)

    st.subheader("Reacción anticipada: citas que conviene correr")
    st.caption("Si alguna franja tiene colapso probable, el modelo busca citas que alimentan esa franja y propone "
               "moverlas a la franja holgada más cercana. Los exámenes en ayuno no pasan de las 10:30 ni la curva "
               "de glucosa de las 9:30.")
    if st.button("Proponer citas a correr", type="primary"):
        with st.spinner("Probando reprogramaciones..."):
            movidas, antes, despues = recomendar(modelo, agenda, servicio)
        st.session_state["reco"] = (fecha, servicio, movidas, antes, despues)
    reco = st.session_state.get("reco")
    if reco and reco[0] == fecha and reco[1] == servicio:
        _, _, movidas, antes, despues = reco
        n_antes = int((antes.tabla["Estado"] == "Colapso probable").sum())
        n_desp = int((despues.tabla["Estado"] == "Colapso probable").sum())
        if movidas.empty:
            st.success("No hace falta correr citas: ninguna franja tiene colapso probable.")
        else:
            st.markdown(f"Correr **{len(movidas)} citas** deja las franjas con colapso probable en "
                        f"**{n_desp}** (antes eran {n_antes}).")
            if n_desp:
                st.warning("Correr citas no alcanza para todo el día: con esta demanda hace falta reforzar la "
                           "dotación o bajar los cupos de agenda en las franjas marcadas.")
            fig = go.Figure()
            fig.add_trace(go.Scatter(y=antes.banda["p50"], line=dict(color=GRIS, width=2), name="Con la agenda original"))
            fig.add_trace(go.Scatter(y=despues.banda["p50"], line=dict(color=TINTA, width=2.5), name="Con las citas corridas"))
            fig.add_hline(y=antes.umbral, line=dict(color=ROJO, dash="dash"))
            st.plotly_chart(ejes_hora(fig, "Personas en la sala (mediana)", 320), width="stretch")
            tabla(movidas.drop(columns="id_agenda"))


# --------------------------------------------------------------------- 2. recepción en vivo
def serie_estimada(r: pd.DataFrame, t: float):
    xs = np.arange(0, int(t) + 1, 2)
    if not len(r):
        return xs, np.zeros(len(xs))
    return xs, np.array([modelo.ocupacion.estimar_personas(r, x) for x in xs])


def pagina_vivo():
    st.header("Recepción en vivo")
    st.caption("Así se vería durante el día. Los eventos los generan los sistemas que el hospital ya tiene "
               "(tótem de número, admisión, llamado al puesto), así que al paciente no se le pregunta nada. "
               "El personal solo aporta, cuando quiere, un clic de \"sala colapsada\" o un conteo rápido.")
    c1, c2 = st.columns([2, 3])
    fecha = c1.selectbox("Día de la demostración", futuros, format_func=nombre_dia)
    t = vivo.reloj(fecha)
    cerrado = bool(db.leer("dias", fecha)["cerrado"].iloc[0])
    with c2:
        st.markdown(f"### Hora del sistema: {a_hora(t)}")
        b1, b2, b3, b4 = st.columns(4)
        if b1.button("Avanzar 15 min", disabled=cerrado or t >= JORNADA_MIN):
            vivo.avanzar(fecha, t + 15); st.rerun()
        if b2.button("Avanzar 1 hora", disabled=cerrado or t >= JORNADA_MIN):
            vivo.avanzar(fecha, t + 60); st.rerun()
        if b3.button("Cerrar el día", disabled=cerrado, help="Termina el día y lo deja listo para reentrenar"):
            vivo.cerrar_dia(fecha); st.cache_resource.clear(); st.cache_data.clear(); st.rerun()
        if b4.button("Reiniciar el día"):
            vivo.reiniciar_dia(fecha); st.cache_resource.clear(); st.cache_data.clear()
            st.session_state.pop("reco_vivo", None); st.rerun()
    if cerrado:
        st.info("Este día ya está cerrado y forma parte del entrenamiento. Reinícialo para repetir la demostración.")

    agenda = db.leer("agenda", fecha)
    servicio = db.servicio(fecha)
    r = vivo.registro(fecha)
    ahora = vivo.resumen_ahora(r, t)
    personas_ahora = modelo.ocupacion.estimar_personas(r, t) if len(r) else 0.0
    m = st.columns(5)
    m[0].metric("Por pasar a ventanilla", ahora["en_ventanilla"])
    m[1].metric("Esperando el puesto", ahora["esperando_puesto"])
    m[2].metric("En los puestos", f"{ahora['en_puesto']} de {servicio.puestos_por_franja()[min(int(t // 30), 16)]}")
    m[3].metric("Atendidos", ahora["atendidos"])
    m[4].metric("Personas en la sala", coma(personas_ahora, 0),
                help="Pacientes esperando más los acompañantes que el modelo espera según edad y examen")

    estado = Estado(t0=t, registro=r)
    pr = pronosticar(modelo, agenda, servicio, 120, semilla=5, estado=estado) if not cerrado else None
    if pr is not None:
        k0 = int(t // 30)
        prox = pr.tabla.iloc[k0: k0 + 4]
        criticas = prox[prox["Prob. de colapso"] >= 0.5]
        if len(criticas):
            f = criticas.iloc[0]
            st.error(f"Alerta: colapso probable en la franja {f['Franja']} "
                     f"(probabilidad {int(100 * f['Prob. de colapso'])} %, hasta {int(f['Personas máx. (P90)'])} personas).")
            if st.button("Ver qué citas correr"):
                movidas, _, despues = recomendar(modelo, agenda, servicio, estado=estado)
                st.session_state["reco_vivo"] = (fecha, t, movidas, despues)
        elif len(prox[prox["Prob. de colapso"] >= 0.2]):
            st.warning("Riesgo de colapso en las próximas dos horas. Conviene vigilar la sala.")
        else:
            st.success("Sin riesgo de colapso en las próximas dos horas.")
        rv = st.session_state.get("reco_vivo")
        if rv and rv[0] == fecha and rv[1] == t:
            if rv[2].empty:
                st.info("No quedan citas que se puedan correr a tiempo (deben faltar al menos 30 minutos para su hora).")
            else:
                st.markdown(f"Avisar a **{len(rv[2])} pacientes** que aún no llegan para que vengan más tarde:")
                tabla(rv[2].drop(columns="id_agenda"))
        st.plotly_chart(grafico_pronostico(pr, modelo.ocupacion.umbral, pasado=serie_estimada(r, t)),
                        width="stretch")

    with st.expander("Registrar a mano (cada evento es un clic)", expanded=False):
        c = st.columns(4)
        with c[0]:
            st.markdown("**Llegada**")
            llegados = set(r["id_agenda"].dropna().astype(int)) if len(r) else set()
            pendientes = agenda[~agenda["id_agenda"].isin(llegados)]
            opciones = {int(f.id_agenda): f"{a_hora(f.hora_agendada)} · {f.grupo} · {f.tipo}"
                        for f in pendientes.itertuples()}
            cita = st.selectbox("Cita", list(opciones), format_func=opciones.get) if opciones else None
            if st.button("Registrar llegada", disabled=cita is None or cerrado):
                vivo.registrar_llegada(fecha, t, agenda, cita); st.rerun()
            g = st.selectbox("Urgencia sin cita", GRUPOS)
            if st.button("Registrar urgencia", disabled=cerrado):
                vivo.registrar_llegada(fecha, t, agenda, None, g); st.rerun()
        with c[1]:
            st.markdown("**Ventanilla**")
            if st.button("Confirmar al siguiente", disabled=cerrado):
                st.toast(vivo.confirmar_ventanilla(fecha, t) or "No hay nadie esperando ventanilla"); st.rerun()
        with c[2]:
            st.markdown("**Puestos**")
            if st.button("Llamar al siguiente", disabled=cerrado):
                st.toast(vivo.llamar_siguiente(fecha, t) or "No hay a quién llamar o no hay puesto libre"); st.rerun()
            ocupados = sorted(vivo.puestos_ocupados(r)) if len(r) else []
            p = st.selectbox("Puesto", ocupados) if ocupados else None
            if st.button("Terminar atención", disabled=p is None or cerrado):
                vivo.terminar(fecha, t, int(p)); st.rerun()
        with c[3]:
            st.markdown("**Estado de la sala**")
            if st.button("Sala normal", disabled=cerrado):
                vivo.marcar_estado(fecha, t, "normal"); st.toast("Marca guardada")
            if st.button("Sala colapsada", disabled=cerrado):
                vivo.marcar_estado(fecha, t, "colapsada"); st.toast("Marca guardada")
            n = st.number_input("Conteo rápido de personas", 0, 80, int(round(personas_ahora)))
            if st.button("Guardar conteo", disabled=cerrado):
                vivo.registrar_conteo(fecha, t, int(n)); st.toast("Conteo guardado")

    if len(r):
        st.markdown("**Últimos eventos del registro**")
        vista = r.sort_values("llegada", ascending=False).head(12).copy()
        for col in ["hora_agendada", "llegada", "confirmacion", "llamado1", "fin1", "llamado2", "fin2"]:
            vista[col] = vista[col].map(lambda v: a_hora(v) if pd.notna(v) else "")
        vista = vista.rename(columns={"hora_agendada": "Cita", "grupo": "Grupo", "tipo": "Tipo", "llegada": "Llegada",
                                      "confirmacion": "Ventanilla", "llamado1": "Llamado", "fin1": "Término",
                                      "llamado2": "Llamado 2ª toma", "fin2": "Término 2ª toma", "fuente": "Origen"})
        st.dataframe(vista[["Cita", "Grupo", "Tipo", "Llegada", "Ventanilla", "Llamado", "Término",
                            "Llamado 2ª toma", "Término 2ª toma", "Origen"]], hide_index=True, width="stretch")


# --------------------------------------------------------------------- 3. aprendizaje
def pagina_aprendizaje():
    st.header("Aprendizaje del modelo")
    st.caption("Cada submodelo parte de un supuesto inicial y se corrige con el registro. Se muestra al lado el valor "
               "verdadero del hospital virtual, que el modelo nunca ve, para comprobar que aprende bien.")
    if st.button("Reentrenar ahora con los días cerrados"):
        st.cache_resource.clear(); st.cache_data.clear(); st.rerun()
    prior, mundo = Prior(), Mundo()
    ml, md, mo = modelo.llegadas, modelo.despacho, modelo.ocupacion

    st.subheader("1. Llegadas")
    st.markdown("Qué porcentaje de los agendados llega, y cuántos minutos antes de su hora (mediana).")
    tabla(pd.DataFrame([{
        "Grupo": g, "Llegan: supuesto": f"{100 * prior.asistencia:.0f} %",
        "Llegan: aprendido": f"{coma(100 * ml.asistencia[g])} %", "Llegan: verdad": f"{100 * mundo.asistencia[g]:.0f} %",
        "Minutos antes: supuesto": -prior.adelanto_media,
        "Minutos antes: aprendido": -float(np.median(ml.adelantos[g])) if len(ml.adelantos[g]) else None,
        "Minutos antes: verdad": -mundo.adelanto[g][0]} for g in GRUPOS]))

    st.subheader("2. Despacho")
    st.markdown("Minutos que pasa cada paciente en el puesto, según el tipo de examen.")
    tabla(pd.DataFrame([{
        "Tipo de examen": t_, "Supuesto (declarado 5 a 10 min)": prior.box_media[t_],
        "Aprendido": md.box[t_][0], "Verdad": mundo.box[t_][0], "Tomas observadas": md.n_obs[t_]}
        for t_ in TIPOS]), decimales=2)

    st.subheader("3. Ocupación física")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("Acompañantes por paciente, aprendido")
        tabla(mo.resumen().reset_index(), decimales=2)
    with c2:
        st.markdown("Verdad del hospital virtual")
        tabla(pd.DataFrame([{"Grupo": g, **{t_: mundo.acompanantes[(g, t_)] for t_ in TIPOS}} for g in GRUPOS]),
              decimales=2)
    st.markdown(f"El supuesto inicial era **{coma(prior.acompanantes)} acompañantes** para todos (informe 2). "
                f"El umbral de colapso aprendido de las marcas del personal es **{coma(mo.umbral)} personas** "
                f"(supuesto inicial {coma(prior.umbral_colapso, 0)}, verdad virtual {coma(mundo.umbral_colapso, 0)}). "
                f"Se usaron {mo.n_conteos} conteos rápidos y {mo.n_marcas} marcas.")

    st.subheader("Cuántos días de registro hacen falta")
    curva = db.leer("curva_aprendizaje")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=curva["Días de registro"], y=curva["MAE del pronóstico (personas)"], mode="lines+markers",
                             line=dict(color=TINTA, width=2.5), name="Error del pronóstico (personas)"))
    fig.add_trace(go.Scatter(x=curva["Días de registro"], y=curva["Error acompañantes (personas)"] * 10, mode="lines+markers",
                             line=dict(color=ROJO, width=2, dash="dash"), name="Error en acompañantes (x10)"))
    fig.update_layout(template="simple_white", height=320, margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", y=1.1), xaxis_title="Días de registro usados para entrenar")
    st.plotly_chart(fig, width="stretch")
    tabla(curva, decimales=2)


# --------------------------------------------------------------------- 4. validación
def pagina_validacion():
    st.header("Validación de la hipótesis")
    st.markdown("**Hipótesis:** con la agenda, el registro y la dotación del turno se puede predecir cuándo se llena "
                "la sala de espera, con tiempo suficiente para reaccionar antes del colapso.")
    st.caption("Se entrenó con 30 días de registro y se pronosticaron 10 días que el modelo no vio. Después se "
               "comparó con lo que de verdad pasó en esos días del hospital virtual.")
    res = db.leer("validacion_resumen")
    det = db.leer("validacion_detalle")
    ver = res.rename(columns={"MAE (personas)": "Error medio (personas)", "Cobertura banda 80%": "Dentro del rango esperable",
                              "Error del pico (franjas)": "Error en la franja pico",
                              "Detectadas": "Avisadas como colapso probable", "Falsas alarmas": "Colapso probable que no ocurrió"})
    ver["Dentro del rango esperable"] = (100 * ver["Dentro del rango esperable"]).round(0).astype(int).astype(str) + " %"
    tabla(ver[["Momento", "Modelo", "Error medio (personas)", "Dentro del rango esperable", "Error en la franja pico",
               "Franjas colapsadas", "Avisadas como colapso probable", "Con aviso de riesgo",
               "Colapso probable que no ocurrió", "Avisos sin colapso"]])
    st.caption("Una franja cuenta como colapsada si en algún minuto hubo más personas que el umbral verdadero del hospital "
               "virtual. \"Colapso probable\" es una probabilidad de 50 % o más; \"aviso de riesgo\", de 20 % o más.")

    a = res.set_index(["Momento", "Modelo"])
    pre_p = a.loc[("Antes del día (todo el día)", "Solo prior")]
    pre_r = a.loc[("Antes del día (todo el día)", "Reentrenado")]
    v9p = a.loc[("A las 9:00 (hora siguiente)", "Solo prior")]
    v9 = a.loc[("A las 9:00 (hora siguiente)", "Reentrenado")]
    st.markdown(
        f"- **Reentrenar sirve.** Antes de empezar el día, el error medio baja de {coma(pre_p['MAE (personas)'])} a "
        f"{coma(pre_r['MAE (personas)'])} personas. A las 9:00, para la hora siguiente, baja de "
        f"{coma(v9p['MAE (personas)'])} a {coma(v9['MAE (personas)'])}.\n"
        f"- **El aviso llega a tiempo en la mayoría de los casos.** A las 9:00, de {int(v9['Franjas colapsadas'])} franjas "
        f"que colapsaron en la hora siguiente, {int(v9['Con aviso de riesgo'])} tenían aviso de riesgo y "
        f"{int(v9['Detectadas'])} aparecían como colapso probable. Hubo {int(v9['Avisos sin colapso'])} avisos de "
        f"riesgo en franjas que no colapsaron.\n"
        f"- **El rango esperable es confiable.** Lo que pasó quedó dentro del rango del 80 % el "
        f"{int(round(100 * pre_r['Cobertura banda 80%']))} % del tiempo (con los supuestos iniciales, el "
        f"{int(round(100 * pre_p['Cobertura banda 80%']))} %).\n"
        f"- **Lo que no alcanza a ver.** Las franjas que colapsan por poco, apenas sobre el umbral, son las que más se "
        f"escapan: el modelo acierta la magnitud, pero no siempre de qué lado de la línea cae.")

    fig = go.Figure()
    for nombre, color in [("Solo prior", GRIS), ("Reentrenado", TINTA)]:
        s = res[res["Modelo"] == nombre]
        fig.add_trace(go.Bar(x=s["Momento"], y=s["MAE (personas)"], name=nombre, marker_color=color))
    fig.update_layout(template="simple_white", height=320, barmode="group", margin=dict(l=10, r=10, t=30, b=10),
                      yaxis_title="Error medio (personas)", legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, width="stretch")
    with st.expander("Detalle por día"):
        tabla(det, decimales=2)
    st.subheader("Alcance de esta validación")
    st.markdown("El hospital virtual usa la misma estructura de colas que el modelo, así que esta prueba demuestra que "
                "el modelo **aprende bien sus parámetros** y que el pronóstico es útil si la estructura es correcta. "
                "Que la estructura represente bien a la sala real se comprueba recién con el registro del hospital: "
                "basta reemplazar a los pacientes virtuales por los eventos reales, porque el formato es el mismo.")
    if st.button("Volver a correr la validación (1 a 2 minutos)"):
        from poc.preparar import validar
        with st.spinner("Validando..."):
            validar()
        st.rerun()


# --------------------------------------------------------------------- 5. entradas y salidas
def pagina_entradas_salidas():
    st.header("Entradas y salidas del modelo")
    st.caption("El modelo general se arma con tres submodelos. Cada uno se puede construir, probar y mejorar por "
               "separado, y todos se alimentan de datos que el hospital ya tiene o puede tener sin molestar al paciente.")
    fuentes = {
        "1. Llegadas": ("Agenda del día y tótem de número de atención", "Cada día cerrado suma sus citas: quién llegó y cuántos minutos antes"),
        "2. Despacho": ("Sistema de llamado al puesto y cierre de la atención", "Cada toma registrada suma un tiempo en el puesto"),
        "3. Ocupación física": ("Registro, conteos rápidos y botón de \"sala colapsada\" (o un sensor de ocupación)",
                                "Cada conteo corrige los acompañantes y cada marca corrige el umbral de colapso"),
    }
    bloques = [(n, c.ENTRADAS, c.SALIDAS, *fuentes[n]) for n, c in
               [("1. Llegadas", ModeloLlegadas), ("2. Despacho", ModeloDespacho), ("3. Ocupación física", ModeloOcupacion)]]
    bloques.append(("Modelo general (la cañería)",
                    ["Agenda del día", "Dotación del turno", "Lo registrado hasta ahora", "Las salidas de los tres submodelos"],
                    ["Personas en la sala minuto a minuto, con su rango esperable", "Probabilidad de colapso por franja",
                     "Franja de mayor llenado", "Espera esperada por franja", "Citas que conviene correr"],
                    "Los tres submodelos", "Se reentrena junto con los submodelos"))
    for nombre, entradas, salidas, fuente, reentreno in bloques:
        with st.container(border=True):
            st.markdown(f"#### {nombre}")
            c1, c2, c3 = st.columns(3)
            c1.markdown("**Entradas**\n" + "\n".join(f"- {e}" for e in entradas))
            c2.markdown("**Salidas**\n" + "\n".join(f"- {x}" for x in salidas))
            c3.markdown(f"**Fuente del dato**\n\n{fuente}\n\n**Cómo se reentrena**\n\n{reentreno}")

    st.subheader("Cómo se juntan: la cañería")
    st.markdown("Los pacientes entran a la sala según el submodelo de **llegadas** y salen por los puestos a la velocidad "
                "del submodelo de **despacho**. Lo que entra y todavía no sale se acumula en la sala, como el agua en un "
                "estanque con la salida angosta. El submodelo de **ocupación física** traduce esos pacientes en personas "
                "(cada uno con sus acompañantes) y dice desde cuántas personas el personal siente la sala colapsada. "
                "Como cada parte tiene incertidumbre, el día se simula cientos de veces y se informa el rango esperable.")
    st.subheader("Alcances")
    st.markdown(
        "- Funciona con los eventos que ya registran los sistemas del hospital. Si un evento no se registra, el modelo "
        "lo estima, con más incertidumbre.\n"
        "- Los acompañantes se estiman por grupo etario y tipo de examen, a partir de unos seis conteos rápidos al día. Con sensores "
        "de ocupación volumétrica (ultrasonido) en la sala, los conteos serían automáticos y continuos, y el modelo "
        "aprendería más rápido.\n"
        "- Las citas que propone correr respetan el ayuno y la curva de glucosa, pero llamar al paciente sigue siendo "
        "una decisión del personal.\n"
        "- Los datos de esta prueba son de un hospital virtual. Con el registro real se recalibran los mismos submodelos "
        "sin cambiar el código.")


{"Pronóstico del día": pagina_pronostico, "Recepción en vivo": pagina_vivo, "Aprendizaje del modelo": pagina_aprendizaje,
 "Validación de la hipótesis": pagina_validacion, "Entradas y salidas": pagina_entradas_salidas}[pagina]()
