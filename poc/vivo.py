"""Registro en vivo de un día de demostración (lo que usa el personal en el panel).

Eventos de cada visita, cada uno un clic (OE1):

  Anotar llegada      -> recepción anota quién llega y a qué viene (examen, edad, programa)
  Llamar a ventanilla -> se llama el número
  Confirmar           -> se confirma la cita
  Llamar al puesto    -> la funcionaria llama al siguiente (queda el puesto y quién atiende)
  Terminó             -> la funcionaria cierra la toma

En la demostración, además, el resto de los pacientes son virtuales: al avanzar el reloj, el
hospital virtual sigue desde lo que está anotado en el registro, con sus tiempos verdaderos y
con la dotación que tenga el día en ese momento. Así, si el personal sigue una recomendación
(abrir otra ventanilla, habilitar un puesto), los pacientes virtuales lo notan de verdad.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import db
from .config import DURACION_FRANJA, ESPERA_CURVA_MIN, HORIZONTE_MIN, N_FRANJAS, Mundo, Servicio
from .des import Pacientes, simular
from .indicadores import personas_por_minuto
from .mundo import lognormal, nivel_de
from .registro import es_valido

ID_MANUAL = 10_000
COLUMNAS = ["fecha", "id_visita", "id_agenda", "hora_agendada", "grupo", "tipo", "programa", "urgencia",
            "llegada", "llamado_v", "confirmacion", "llamado1", "fin1", "llamado2", "fin2", "puesto1", "puesto2",
            "func1", "func2", "acompanantes", "fuente"]
TIEMPOS = ["llamado_v", "confirmacion", "llamado1", "fin1", "llamado2", "fin2"]
TOQUES = list(range(15, 270, 30)) + [330, 420]      # cuándo la pantalla pide el toque del estado de la sala


# ------------------------------------------------------------------ reloj y lectura
def reloj(fecha: str) -> float:
    with db.closing(db.conectar()) as con:
        con.execute("CREATE TABLE IF NOT EXISTS reloj (fecha TEXT PRIMARY KEY, minuto REAL)")
        fila = con.execute("SELECT minuto FROM reloj WHERE fecha = ?", (fecha,)).fetchone()
    return float(fila[0]) if fila else 0.0


def fijar_reloj(fecha: str, minuto: float) -> None:
    with db.closing(db.conectar()) as con:
        con.execute("CREATE TABLE IF NOT EXISTS reloj (fecha TEXT PRIMARY KEY, minuto REAL)")
        con.execute("INSERT OR REPLACE INTO reloj VALUES (?, ?)", (fecha, float(minuto)))
        con.commit()


def registro(fecha: str) -> pd.DataFrame:
    r = db.leer("registro", fecha)
    if not len(r):
        vacio = pd.DataFrame({c: pd.Series(dtype=float) for c in COLUMNAS})
        for c in ["fecha", "grupo", "tipo", "programa", "func1", "func2", "fuente"]:
            vacio[c] = vacio[c].astype(object)
        vacio["urgencia"] = vacio["urgencia"].astype(bool)
        return vacio
    r["urgencia"] = r["urgencia"].astype(bool)
    for c in ["func1", "func2"]:
        r[c] = r[c].astype(object).where(r[c].notna(), None)
    return r


def _guardar(fecha: str, r: pd.DataFrame) -> None:
    db.ejecutar("DELETE FROM registro WHERE fecha = ?", (fecha,))
    if len(r):
        db.escribir(r[COLUMNAS].sort_values("llegada", kind="stable"), "registro")


def _verdad(fecha: str) -> pd.DataFrame:
    v = db.leer("verdad_pacientes", fecha)
    v["urgencia"] = v["urgencia"].astype(bool)
    v["anota"] = v["anota"].astype(bool)
    return v


# ------------------------------------------------------------------ hospital virtual
def _simular_desde(t: float, r: pd.DataFrame, v: pd.DataFrame, servicio: Servicio):
    """Sigue el día desde el estado del registro a las t, con los tiempos verdaderos."""
    m = Mundo()
    fact = [m.velocidad_func.get(f, 1.0) for f in servicio.funcionarias]
    llegados = r.set_index("id_visita")
    ids = v["id_visita"].to_numpy()
    n = len(v)
    lleg = v["llegada"].to_numpy(float)
    entrada = np.where(lleg > t, lleg, t)
    etapa = np.zeros(n, int); orden = lleg.copy()
    vent = v["t_ventanilla"].to_numpy(float).copy()
    box1 = v["box1"].to_numpy(float).copy(); box2 = v["box2"].to_numpy(float).copy()
    sin_factor = np.zeros(n, bool); puesto = np.full(n, np.nan)
    conocidos = {c: np.full(n, np.nan) for c in TIEMPOS}
    curva = (v["tipo"] == "Curva de glucosa").to_numpy()
    for j, i in enumerate(ids):
        if i not in llegados.index:
            continue
        x = llegados.loc[i]
        val = {c: float(x[c]) if pd.notna(x[c]) else np.nan for c in TIEMPOS}
        for c in TIEMPOS:
            conocidos[c][j] = val[c]
        orden[j] = float(x["llegada"])
        llv, conf, ll1, f1, ll2, f2 = (val[c] for c in TIEMPOS)
        if (curva[j] and not np.isnan(f2)) or (not curva[j] and not np.isnan(f1)):
            entrada[j] = np.nan
        elif not np.isnan(ll2):
            etapa[j] = 4; puesto[j] = x["puesto2"]; sin_factor[j] = True
            box2[j] = max(box2[j] * m.velocidad_func.get(x["func2"], 1.0) - (t - ll2), 0.05)
        elif not np.isnan(f1):
            etapa[j] = 2; entrada[j] = max(f1 + ESPERA_CURVA_MIN, t); orden[j] = entrada[j]
        elif not np.isnan(ll1):
            etapa[j] = 3; puesto[j] = x["puesto1"]; sin_factor[j] = True
            box1[j] = max(box1[j] * m.velocidad_func.get(x["func1"], 1.0) - (t - ll1), 0.05)
        elif not np.isnan(conf):
            etapa[j] = 1; orden[j] = conf
        elif not np.isnan(llv):
            etapa[j] = 5; orden[j] = llv; vent[j] = max(vent[j] - (t - llv), 0.05)
    pac = Pacientes(llegada=lleg, curva=curva, urgencia=v["urgencia"].to_numpy(bool),
                    ventanilla=vent, box1=box1, box2=box2, entrada=entrada, etapa=etapa, orden=orden,
                    sin_factor=sin_factor, puesto_ini=puesto)
    rec = simular(pac, servicio.puestos_por_franja(), servicio.ventanillas_por_franja(), fact)
    for c in TIEMPOS:
        k = conocidos[c]
        setattr(rec, c, np.where(np.isnan(k), getattr(rec, c), k))
    for e in (1, 2):
        pk = np.array([llegados.loc[i, f"puesto{e}"] if i in llegados.index else np.nan for i in ids], float)
        setattr(rec, f"puesto{e}", np.where(np.isnan(pk), getattr(rec, f"puesto{e}"), pk))
    return rec


def avanzar(fecha: str, hasta: float) -> None:
    """Corre el reloj: los pacientes virtuales llegan y avanzan con sus tiempos verdaderos."""
    hasta = min(float(hasta), HORIZONTE_MIN)
    t = reloj(fecha)
    if hasta <= t:
        return
    servicio = db.servicio(fecha)
    r = registro(fecha)
    v = _verdad(fecha)
    rec = _simular_desde(t, r, v, servicio)
    previo = r.set_index("id_visita")
    funcs = np.array(servicio.funcionarias, dtype=object)
    filas = []
    for j, x in enumerate(v.itertuples(index=False)):
        if x.llegada > hasta:
            continue
        fila = {"fecha": fecha, "id_visita": int(x.id_visita), "id_agenda": x.id_agenda,
                "hora_agendada": x.hora_agendada, "grupo": x.grupo, "tipo": x.tipo, "programa": x.programa,
                "urgencia": bool(x.urgencia), "llegada": float(x.llegada)}
        for c in TIEMPOS:
            val = getattr(rec, c)[j]
            fila[c] = val if not np.isnan(val) and val <= hasta else np.nan
        for e in (1, 2):
            p = getattr(rec, f"puesto{e}")[j]
            ok = not np.isnan(fila[f"llamado{e}"]) and not np.isnan(p)
            fila[f"puesto{e}"] = p if ok else np.nan
            fila[f"func{e}"] = funcs[int(p) - 1] if ok and int(p) <= len(funcs) else None
        if x.id_visita in previo.index:
            fila["acompanantes"] = previo.loc[x.id_visita, "acompanantes"]
            fila["fuente"] = previo.loc[x.id_visita, "fuente"]
        else:
            fila["acompanantes"] = float(x.acomp) if x.anota else np.nan
            fila["fuente"] = "virtual"
        filas.append(fila)
    nuevo = pd.DataFrame(filas, columns=COLUMNAS)
    _guardar(fecha, nuevo)
    _toques(fecha, t, hasta, nuevo, v)
    fijar_reloj(fecha, hasta)


def _toques(fecha: str, desde: float, hasta: float, r: pd.DataFrame, v: pd.DataFrame) -> None:
    """El personal virtual toca el estado de la sala cuando la pantalla se lo pide."""
    pendientes = [m for m in TOQUES if desde < m <= hasta]
    if not pendientes or not len(r):
        return
    acomp = r["id_visita"].map(v.set_index("id_visita")["acomp"]).fillna(0).to_numpy(float)
    _, pers = personas_por_minuto(r, acomp)
    rng = np.random.default_rng(int(desde * 7 + hasta))
    niveles = nivel_de(pers[pendientes], Mundo(), rng)
    db.escribir(pd.DataFrame({"fecha": fecha, "minuto": pendientes, "estado": niveles, "fuente": "virtual"}), "marcas")


def personas_verdaderas(fecha: str, r: pd.DataFrame) -> np.ndarray:
    """Solo para la demostración: personas que de verdad hay en la sala (el modelo no lo ve)."""
    v = _verdad(fecha)
    acomp = r["id_visita"].map(v.set_index("id_visita")["acomp"]).fillna(0).to_numpy(float)
    return personas_por_minuto(r, acomp)[1]


# ------------------------------------------------------------------ acciones del personal
def anotar_llegada(fecha: str, t: float, agenda: pd.DataFrame, id_agenda: int | None, grupo: str, tipo: str,
                   programa: str, acompanantes: int | None) -> tuple[int | None, list[str]]:
    """Recepción anota a quien llega. Devuelve el número de la visita o los problemas."""
    r = registro(fecha)
    v = _verdad(fecha)
    if id_agenda is not None:
        cita = agenda[agenda["id_agenda"] == id_agenda].iloc[0]
        grupo, tipo, programa = cita["grupo"], cita["tipo"], cita["programa"]
        hora_cita, urg = float(cita["hora_agendada"]), False
    else:
        hora_cita, urg = np.nan, True
    fila = {"llegada": t, "acompanantes": acompanantes if acompanantes is not None else np.nan}
    problemas = es_valido(fila)
    if id_agenda is not None and len(r) and (r["id_agenda"] == id_agenda).any():
        problemas.append("Esa cita ya está anotada")
    if problemas:
        return None, problemas
    m = Mundo()
    rng = np.random.default_rng(int(t * 1000) + len(v))
    suya = v[v["id_agenda"] == id_agenda] if id_agenda is not None else v.iloc[0:0]
    if len(suya):
        # el paciente virtual de esa cita es el que llegó: conserva sus tiempos verdaderos
        idv = int(suya["id_visita"].iloc[0])
        v.loc[v["id_visita"] == idv, "llegada"] = t
        if acompanantes is not None:
            v.loc[v["id_visita"] == idv, "acomp"] = float(acompanantes)
            v.loc[v["id_visita"] == idv, "anota"] = True
    else:
        usados = r["id_visita"].dropna().astype(int).tolist() + v["id_visita"].astype(int).tolist()
        idv = max([ID_MANUAL - 1] + usados) + 1
        nuevo = {"fecha": fecha, "id_visita": idv, "id_agenda": float(id_agenda) if id_agenda is not None else np.nan,
                 "hora_agendada": hora_cita, "grupo": grupo, "tipo": tipo, "programa": programa, "urgencia": urg,
                 "llegada": t, "t_ventanilla": float(lognormal(rng, *m.ventanilla, 1)[0]),
                 "box1": float(lognormal(rng, *m.box[tipo], 1)[0]),
                 "box2": float(lognormal(rng, *m.box[tipo], 1)[0]) if tipo == "Curva de glucosa" else 0.0,
                 "acomp": float(acompanantes if acompanantes is not None else rng.poisson(m.acompanantes[(grupo, tipo)])),
                 "anota": acompanantes is not None}
        v = pd.concat([v, pd.DataFrame([nuevo])], ignore_index=True)
    db.ejecutar("DELETE FROM verdad_pacientes WHERE fecha = ?", (fecha,))
    db.escribir(v, "verdad_pacientes")
    fila_r = {c: np.nan for c in COLUMNAS}
    fila_r.update(fecha=fecha, id_visita=idv, id_agenda=float(id_agenda) if id_agenda is not None else np.nan,
                  hora_agendada=hora_cita, grupo=grupo, tipo=tipo, programa=programa, urgencia=urg, llegada=t,
                  acompanantes=fila["acompanantes"], fuente="manual", func1=None, func2=None)
    _guardar(fecha, pd.concat([r, pd.DataFrame([fila_r])], ignore_index=True))
    return idv, []


def _manual(r: pd.DataFrame, i, cambios: dict) -> None:
    for c, val in cambios.items():
        r.loc[i, c] = val
    r.loc[i, "fuente"] = "manual"


def ventanillas_abiertas(servicio: Servicio, t: float) -> int:
    return servicio.ventanillas_por_franja()[min(int(t // DURACION_FRANJA), N_FRANJAS - 1)]


def puestos_abiertos(servicio: Servicio, t: float) -> int:
    return servicio.puestos_por_franja()[min(int(t // DURACION_FRANJA), N_FRANJAS - 1)]


def llamar_ventanilla(fecha: str, t: float, servicio: Servicio) -> str:
    r = registro(fecha)
    atendiendo = int((r["llamado_v"].notna() & r["confirmacion"].isna()).sum())
    esperan = r[r["llamado_v"].isna() & (r["llegada"] <= t)]
    if esperan.empty:
        return "No hay nadie esperando la ventanilla"
    if atendiendo >= ventanillas_abiertas(servicio, t):
        return "Todas las ventanillas están atendiendo"
    i = esperan.sort_values(["urgencia", "llegada"], ascending=[False, True]).index[0]
    _manual(r, i, {"llamado_v": t})
    _guardar(fecha, r)
    return f"Número {int(r.loc[i, 'id_visita'])} llamado a ventanilla"


def confirmar(fecha: str, t: float) -> str:
    r = registro(fecha)
    en_v = r[r["llamado_v"].notna() & r["confirmacion"].isna()]
    if en_v.empty:
        return "No hay nadie en ventanilla"
    i = en_v.sort_values("llamado_v").index[0]
    _manual(r, i, {"confirmacion": t})
    _guardar(fecha, r)
    return f"Número {int(r.loc[i, 'id_visita'])} confirmado"


def puestos_ocupados(r: pd.DataFrame) -> dict:
    ocup = {}
    for i, v in r.iterrows():
        for etapa in (1, 2):
            if pd.notna(v[f"llamado{etapa}"]) and pd.isna(v[f"fin{etapa}"]) and pd.notna(v[f"puesto{etapa}"]):
                ocup[int(v[f"puesto{etapa}"])] = (i, etapa)
    return ocup


def llamar_puesto(fecha: str, t: float, servicio: Servicio, puesto: int) -> str:
    r = registro(fecha)
    curva = r["tipo"] == "Curva de glucosa"
    primera = r[r["confirmacion"].notna() & r["llamado1"].isna()].assign(
        _etapa=1, _p=lambda d: np.where(d["urgencia"], 0, 2), _o=lambda d: d["confirmacion"])
    segunda = r[curva & r["fin1"].notna() & r["llamado2"].isna() & (r["fin1"] + ESPERA_CURVA_MIN <= t)].assign(
        _etapa=2, _p=1, _o=lambda d: d["fin1"])
    cola = pd.concat([primera, segunda]).sort_values(["_p", "_o"])
    if cola.empty:
        return "No hay nadie esperando el puesto"
    if puesto in puestos_ocupados(r):
        return f"El puesto {puesto} está atendiendo"
    i, etapa = cola.index[0], int(cola.iloc[0]["_etapa"])
    _manual(r, i, {f"llamado{etapa}": t, f"puesto{etapa}": puesto, f"func{etapa}": servicio.funcionarias[puesto - 1]})
    _guardar(fecha, r)
    return f"Número {int(r.loc[i, 'id_visita'])} al puesto {puesto}"


def terminar(fecha: str, t: float, puesto: int) -> str:
    r = registro(fecha)
    ocup = puestos_ocupados(r)
    if puesto not in ocup:
        return f"El puesto {puesto} no está atendiendo"
    i, etapa = ocup[puesto]
    _manual(r, i, {f"fin{etapa}": t})
    _guardar(fecha, r)
    return f"Puesto {puesto} libre"


def marcar_estado(fecha: str, t: float, estado: str) -> None:
    db.escribir(pd.DataFrame([{"fecha": fecha, "minuto": t, "estado": estado, "fuente": "manual"}]), "marcas")


def registrar_conteo(fecha: str, t: float, personas: int) -> None:
    db.escribir(pd.DataFrame([{"fecha": fecha, "minuto": t, "personas": personas, "fuente": "manual"}]), "conteos")


def aplicar_plan(fecha: str, t: float, puestos: list[int], ventanillas: list[int]) -> None:
    """La jefatura sigue la recomendación desde ahora: lo ya pasado no cambia."""
    actual = db.servicio(fecha)
    k = min(int(t // DURACION_FRANJA), N_FRANJAS - 1)
    pp = actual.puestos_por_franja()[:k] + list(puestos)[k:]
    vv = actual.ventanillas_por_franja()[:k] + list(ventanillas)[k:]
    db.guardar_plan(fecha, pp, vv)


def cerrar_dia(fecha: str) -> None:
    """Termina el día y lo deja disponible para calibrar."""
    avanzar(fecha, HORIZONTE_MIN)
    r = registro(fecha)
    curva = r["tipo"] == "Curva de glucosa"
    abiertas = np.where(curva, r["fin2"].isna(), r["fin1"].isna())
    if abiertas.any():
        _guardar(fecha, r[~abiertas])
    db.ejecutar("UPDATE dias SET cerrado = 1 WHERE fecha = ?", (fecha,))


def reiniciar_dia(fecha: str) -> None:
    db.borrar_dia_vivo(fecha)
    db.ejecutar("DELETE FROM verdad_pacientes WHERE fecha = ?", (fecha,))
    orig = db.leer("verdad_original", fecha)
    if len(orig):
        db.escribir(orig, "verdad_pacientes")
    fijar_reloj(fecha, 0.0)


def resumen_ahora(r: pd.DataFrame) -> dict:
    if not len(r):
        return {"por_ventanilla": 0, "en_ventanilla": 0, "esperando_puesto": 0, "en_puesto": 0, "atendidos": 0}
    curva = r["tipo"] == "Curva de glucosa"
    return {"por_ventanilla": int(r["llamado_v"].isna().sum()),
            "en_ventanilla": int((r["llamado_v"].notna() & r["confirmacion"].isna()).sum()),
            "esperando_puesto": int((r["confirmacion"].notna() & r["llamado1"].isna()).sum()
                                    + (curva & r["fin1"].notna() & r["llamado2"].isna()).sum()),
            "en_puesto": len(puestos_ocupados(r)),
            "atendidos": int(np.where(curva, r["fin2"].notna(), r["fin1"].notna()).sum())}
