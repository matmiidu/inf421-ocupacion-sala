"""Registro en vivo de un día de demostración.

Los eventos del registro son los que ya capturan los sistemas del hospital, así que ninguno
le pide datos al paciente:

  llegada              -> el tótem entrega el número de atención
  llamado a ventanilla -> la pantalla llama el número
  confirmación         -> admisión confirma la cita
  llamado al puesto    -> sistema de llamado por pantalla y altavoz (queda quién atiende)
  término              -> la tecnóloga cierra la toma

En la demostración los pacientes virtuales van generando esos eventos al avanzar el reloj,
y además se pueden registrar a mano con los botones. Una visita tocada a mano pasa a ser
"manual" y el reloj ya no la cambia.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import db
from .config import HORIZONTE_MIN, Servicio
from .validacion import estado_hasta

ID_MANUAL = 10_000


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
    if len(r):
        r["urgencia"] = r["urgencia"].astype(bool)
        for c in ["tm1", "tm2"]:
            r[c] = r[c].astype(object).where(r[c].notna(), None)
    return r


def _guardar(fecha: str, r: pd.DataFrame) -> None:
    db.ejecutar("DELETE FROM registro WHERE fecha = ?", (fecha,))
    if len(r):
        db.escribir(r, "registro")


def avanzar(fecha: str, hasta: float) -> None:
    """Los pacientes virtuales generan todos sus eventos hasta el minuto indicado."""
    hasta = min(hasta, HORIZONTE_MIN)
    actual = registro(fecha)
    manual = actual[actual["fuente"] == "manual"] if len(actual) else actual
    verdad = db.leer("verdad_registro", fecha)
    if len(manual):
        verdad = verdad[~verdad["id_agenda"].isin(manual["id_agenda"].dropna())
                        & ~verdad["id_visita"].isin(manual["id_visita"])]
    verdad["urgencia"] = verdad["urgencia"].astype(bool)
    virtual = estado_hasta(verdad, hasta).registro.assign(fuente="virtual")
    _guardar(fecha, pd.concat([manual, virtual], ignore_index=True).sort_values("llegada"))
    for t in ["conteos", "marcas"]:
        db.ejecutar(f"DELETE FROM {t} WHERE fecha = ? AND fuente = 'virtual'", (fecha,))
        v = db.leer(f"verdad_{t}", fecha)
        v = v[v["minuto"] <= hasta]
        if len(v):
            db.escribir(v.assign(fuente="virtual"), t)
    fijar_reloj(fecha, hasta)


def registrar_llegada(fecha: str, t: float, agenda: pd.DataFrame, id_agenda: int | None,
                      grupo: str | None = None, tipo: str = "Sangre") -> None:
    r = registro(fecha)
    nuevo = {c: np.nan for c in r.columns} if len(r) else {}
    if id_agenda is not None:
        cita = agenda[agenda["id_agenda"] == id_agenda].iloc[0]
        nuevo.update(id_agenda=float(id_agenda), hora_agendada=cita["hora_agendada"], grupo=cita["grupo"],
                     tipo=cita["tipo"], urgencia=False)
    else:
        nuevo.update(id_agenda=np.nan, hora_agendada=np.nan, grupo=grupo, tipo=tipo, urgencia=True)
    previo = r["id_visita"].max() if len(r) else 0
    nuevo.update(fecha=fecha, id_visita=int(max(previo + 1, ID_MANUAL)), llegada=t, fuente="manual",
                 tm1=None, tm2=None)
    _guardar(fecha, pd.concat([r, pd.DataFrame([nuevo])], ignore_index=True))


def llamar_ventanilla(fecha: str, t: float, n_ventanillas: int) -> str | None:
    r = registro(fecha)
    atendiendo = (r["llamado_v"].notna() & r["confirmacion"].isna()).sum()
    esperan = r[r["llamado_v"].isna() & (r["llegada"] <= t)]
    if esperan.empty or atendiendo >= n_ventanillas:
        return None
    i = esperan.sort_values(["urgencia", "llegada"], ascending=[False, True]).index[0]
    r.loc[i, "llamado_v"] = t; r.loc[i, "fuente"] = "manual"
    _guardar(fecha, r)
    return f"número de la visita {int(r.loc[i, 'id_visita'])} llamado a ventanilla"


def confirmar(fecha: str, t: float) -> str | None:
    r = registro(fecha)
    en_v = r[r["llamado_v"].notna() & r["confirmacion"].isna()]
    if en_v.empty:
        return None
    i = en_v.sort_values("llamado_v").index[0]
    r.loc[i, "confirmacion"] = t; r.loc[i, "fuente"] = "manual"
    _guardar(fecha, r)
    return f"visita {int(r.loc[i, 'id_visita'])} confirmada"


def puestos_ocupados(r: pd.DataFrame) -> dict:
    ocup = {}
    for i, v in r.iterrows():
        for etapa in (1, 2):
            if pd.notna(v[f"llamado{etapa}"]) and pd.isna(v[f"fin{etapa}"]):
                ocup[int(v[f"puesto{etapa}"])] = (i, etapa)
    return ocup


def llamar_puesto(fecha: str, t: float, servicio: Servicio) -> str | None:
    r = registro(fecha)
    curva = r["tipo"] == "Curva de glucosa"
    primera = r[r["confirmacion"].notna() & r["llamado1"].isna()].assign(
        _etapa=1, _p=lambda d: np.where(d["urgencia"], 0, 2), _o=lambda d: d["confirmacion"])
    segunda = r[curva & r["fin1"].notna() & r["llamado2"].isna() & (r["fin1"] + 120 <= t)].assign(
        _etapa=2, _p=1, _o=lambda d: d["fin1"])
    cola = pd.concat([primera, segunda]).sort_values(["_p", "_o"])
    activos = servicio.puestos_por_franja()[min(int(t // 30), 16)]
    libres = [p for p in range(1, activos + 1) if p not in puestos_ocupados(r)]
    if cola.empty or not libres:
        return None
    i, etapa = cola.index[0], int(cola.iloc[0]["_etapa"])
    p = libres[0]
    r.loc[i, f"llamado{etapa}"] = t
    r.loc[i, f"puesto{etapa}"] = p
    r.loc[i, f"tm{etapa}"] = servicio.tecnologos[p - 1]
    r.loc[i, "fuente"] = "manual"
    _guardar(fecha, r)
    return f"visita {int(r.loc[i, 'id_visita'])} al puesto {p}"


def terminar(fecha: str, t: float, puesto: int) -> None:
    r = registro(fecha)
    ocup = puestos_ocupados(r)
    if puesto in ocup:
        i, etapa = ocup[puesto]
        r.loc[i, f"fin{etapa}"] = t
        r.loc[i, "fuente"] = "manual"
        _guardar(fecha, r)


def marcar_estado(fecha: str, t: float, estado: str) -> None:
    db.escribir(pd.DataFrame([{"fecha": fecha, "minuto": t, "estado": estado, "fuente": "manual"}]), "marcas")


def registrar_conteo(fecha: str, t: float, personas: int) -> None:
    db.escribir(pd.DataFrame([{"fecha": fecha, "minuto": t, "personas": personas, "fuente": "manual"}]), "conteos")


def cerrar_dia(fecha: str) -> None:
    """Termina el día con los pacientes virtuales y lo deja disponible para calibrar."""
    avanzar(fecha, HORIZONTE_MIN)
    r = registro(fecha)
    abiertas = r["fuente"].eq("manual") & r["fin1"].isna()   # visitas manuales que quedaron a medias
    if abiertas.any():
        _guardar(fecha, r[~abiertas])
    db.ejecutar("UPDATE dias SET cerrado = 1 WHERE fecha = ?", (fecha,))


def reiniciar_dia(fecha: str) -> None:
    db.borrar_dia_vivo(fecha)
    fijar_reloj(fecha, 0.0)


def resumen_ahora(r: pd.DataFrame) -> dict:
    if not len(r):
        return {"por_ventanilla": 0, "esperando_puesto": 0, "en_puesto": 0, "atendidos": 0}
    curva = r["tipo"] == "Curva de glucosa"
    return {
        "por_ventanilla": int(r["confirmacion"].isna().sum()),
        "esperando_puesto": int((r["confirmacion"].notna() & r["llamado1"].isna()).sum()
                                + (curva & r["fin1"].notna() & r["llamado2"].isna()).sum()),
        "en_puesto": len(puestos_ocupados(r)),
        "atendidos": int(np.where(curva, r["fin2"].notna(), r["fin1"].notna()).sum()),
    }
