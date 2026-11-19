"""Registro en vivo de un día de demostración.

Los cuatro eventos del registro son los que ya capturan los sistemas del hospital, así que
ninguno le pide datos al paciente:

  llegada       -> tótem de número de atención
  ventanilla    -> admisión confirma la cita
  llamado       -> sistema de llamado por pantalla y altavoz al puesto
  término       -> la funcionaria cierra la atención en el puesto

En la demostración los pacientes virtuales van generando esos eventos al avanzar el reloj,
y además se pueden registrar a mano con los botones. Una visita tocada a mano pasa a ser
"manual" y el reloj ya no la cambia.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import db
from .config import HORIZONTE_MIN, PUESTOS_MAX
from .validacion import COLUMNAS_TIEMPO, estado_hasta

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
    return r


def _guardar_registro(fecha: str, r: pd.DataFrame) -> None:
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
    _guardar_registro(fecha, pd.concat([manual, virtual], ignore_index=True).sort_values("llegada"))
    for t in ["conteos", "marcas"]:
        db.ejecutar(f"DELETE FROM {t} WHERE fecha = ? AND fuente = 'virtual'", (fecha,))
        v = db.leer(f"verdad_{t}", fecha)
        v = v[v["minuto"] <= hasta]
        if len(v):
            db.escribir(v.assign(fuente="virtual"), t)
    fijar_reloj(fecha, hasta)


def _marcar_manual(r: pd.DataFrame, idx) -> None:
    r.loc[idx, "fuente"] = "manual"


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
    nuevo.update(fecha=fecha, id_visita=int(max(previo + 1, ID_MANUAL)), llegada=t, fuente="manual")
    _guardar_registro(fecha, pd.concat([r, pd.DataFrame([nuevo])], ignore_index=True))


def confirmar_ventanilla(fecha: str, t: float) -> str | None:
    r = registro(fecha)
    esperan = r[r["confirmacion"].isna() & (r["llegada"] <= t)]
    if esperan.empty:
        return None
    i = esperan.sort_values(["urgencia", "llegada"], ascending=[False, True]).index[0]
    r.loc[i, "confirmacion"] = t
    _marcar_manual(r, i)
    _guardar_registro(fecha, r)
    return f"visita {int(r.loc[i, 'id_visita'])}"


def puestos_ocupados(r: pd.DataFrame) -> dict:
    ocup = {}
    for _, v in r.iterrows():
        if pd.notna(v["llamado1"]) and pd.isna(v["fin1"]):
            ocup[int(v["puesto1"])] = (v.name, 1)
        if pd.notna(v.get("llamado2")) and pd.isna(v.get("fin2")):
            ocup[int(v["puesto2"])] = (v.name, 2)
    return ocup


def llamar_siguiente(fecha: str, t: float) -> str | None:
    r = registro(fecha)
    curva = r["tipo"] == "Curva de glucosa"
    primera = r[r["confirmacion"].notna() & r["llamado1"].isna()].assign(_etapa=1, _p=lambda d: np.where(d["urgencia"], 0, 2), _o=lambda d: d["confirmacion"])
    segunda = r[curva & r["fin1"].notna() & r["llamado2"].isna() & (r["fin1"] + 120 <= t)].assign(_etapa=2, _p=1, _o=lambda d: d["fin1"])
    cola = pd.concat([primera, segunda]).sort_values(["_p", "_o"])
    libres = [p for p in range(1, PUESTOS_MAX + 1) if p not in puestos_ocupados(r)]
    if cola.empty or not libres:
        return None
    i, etapa = cola.index[0], int(cola.iloc[0]["_etapa"])
    r.loc[i, f"llamado{etapa}"] = t
    r.loc[i, f"puesto{etapa}"] = libres[0]
    _marcar_manual(r, i)
    _guardar_registro(fecha, r)
    return f"visita {int(r.loc[i, 'id_visita'])} al puesto {libres[0]}"


def terminar(fecha: str, t: float, puesto: int) -> None:
    r = registro(fecha)
    ocup = puestos_ocupados(r)
    if puesto in ocup:
        i, etapa = ocup[puesto]
        r.loc[i, f"fin{etapa}"] = t
        _marcar_manual(r, i)
        _guardar_registro(fecha, r)


def marcar_estado(fecha: str, t: float, estado: str) -> None:
    db.escribir(pd.DataFrame([{"fecha": fecha, "minuto": t, "estado": estado, "fuente": "manual"}]), "marcas")


def registrar_conteo(fecha: str, t: float, personas: int) -> None:
    db.escribir(pd.DataFrame([{"fecha": fecha, "minuto": t, "personas": personas, "fuente": "manual"}]), "conteos")


def cerrar_dia(fecha: str) -> None:
    """Termina el día con los pacientes virtuales y lo deja disponible para reentrenar."""
    avanzar(fecha, HORIZONTE_MIN)
    r = registro(fecha)
    # Visitas manuales que quedaron abiertas: se descartan los tiempos incompletos.
    abiertas = r["fuente"].eq("manual") & r["fin1"].isna()
    if abiertas.any():
        r = r[~abiertas]
        _guardar_registro(fecha, r)
    db.ejecutar("UPDATE dias SET cerrado = 1 WHERE fecha = ?", (fecha,))


def reiniciar_dia(fecha: str) -> None:
    db.borrar_dia_vivo(fecha)
    fijar_reloj(fecha, 0.0)


def resumen_ahora(r: pd.DataFrame, t: float) -> dict:
    if not len(r):
        return {"en_ventanilla": 0, "esperando_puesto": 0, "en_puesto": 0, "atendidos": 0}
    curva = r["tipo"] == "Curva de glucosa"
    return {
        "en_ventanilla": int((r["confirmacion"].isna()).sum()),
        "esperando_puesto": int((r["confirmacion"].notna() & r["llamado1"].isna()).sum()
                                + (curva & r["fin1"].notna() & r["llamado2"].isna()).sum()),
        "en_puesto": len(puestos_ocupados(r)),
        "atendidos": int((np.where(curva, r["fin2"].notna(), r["fin1"].notna())).sum()),
    }


__all__ = ["COLUMNAS_TIEMPO"]
