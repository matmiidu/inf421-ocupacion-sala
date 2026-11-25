"""Módulo de registro (etapa 1 del marco metodológico, OE1): diccionario de datos y reglas.

Una fila por visita. No guarda nombre, RUT ni datos clínicos: solo un número anónimo.
Cada evento es un clic en la pantalla de recepción o de los puestos (meta: 5 segundos o
menos), y la pantalla revisa la consistencia en el momento del ingreso.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import HORIZONTE_MIN, JORNADA_MIN

# Diccionario de datos: campo, qué guarda, quién lo registra (carril del diagrama BPMN).
DICCIONARIO = [
    ("id_visita", "Número anónimo de la visita (en pantalla se muestra el número del tótem)", "Sistema"),
    ("urgencia", "Con hora o urgencia", "Tótem: el paciente elige al sacar número; la ventanilla lo corrige si hace falta"),
    ("id_agenda / hora_agendada", "Cita a la que viene (si tiene hora)", "Ventanilla, al confirmar"),
    ("programa", "Programa de origen: Oncología, Trasplante o Lista de espera", "Ventanilla, al confirmar"),
    ("tipo", "A qué viene: sangre, sangre en ayuno o curva de glucosa", "Ventanilla, al confirmar"),
    ("grupo", "Grupo de edad", "Ventanilla, al confirmar"),
    ("acompanantes", "Acompañantes que se ven (opcional; nunca se le pregunta al paciente)", "Ventanilla"),
    ("llegada", "Hora de llegada a la sala", "Tótem (un clic: Sacar número)"),
    ("llamado_v", "Hora en que se llama su número a ventanilla", "Ventanilla (un clic: Llamar número)"),
    ("confirmacion", "Hora en que termina la admisión: desde aquí se sabe a qué viene", "Ventanilla (un clic: Confirmar)"),
    ("llamado1 / puesto1 / func1", "Inicio de la punción, puesto y funcionaria", "Puesto (un clic: Llamar siguiente)"),
    ("fin1", "Término de la punción", "Puesto (un clic: Terminó)"),
    ("llamado2 / fin2", "Segunda toma de la curva de glucosa", "Puesto"),
]

ORDEN = ["llegada", "llamado_v", "confirmacion", "llamado1", "fin1", "llamado2", "fin2"]
NOMBRE = {"llegada": "la llegada", "llamado_v": "el llamado a ventanilla", "confirmacion": "la confirmación",
          "llamado1": "el inicio de la punción", "fin1": "el término de la punción",
          "llamado2": "el inicio de la segunda toma", "fin2": "el término de la segunda toma"}


def revisar(registro: pd.DataFrame) -> pd.DataFrame:
    """Reglas de consistencia: orden del proceso, horas dentro de la jornada, acompañantes >= 0
    y que no falte una etapa intermedia. Devuelve una fila por problema."""
    problemas = []
    for _, v in registro.iterrows():
        horas = [(c, float(v[c])) for c in ORDEN if c in v and pd.notna(v[c])]
        if pd.notna(v.get("llegada")) and not 0 <= float(v["llegada"]) <= JORNADA_MIN:
            problemas.append((v["id_visita"], "La llegada está fuera de la jornada (8:00 a 16:30)"))
        for c, x in horas:
            if not 0 <= x <= HORIZONTE_MIN:
                problemas.append((v["id_visita"], f"La hora de {NOMBRE[c]} está fuera del horario del servicio"))
        for (c1, x1), (c2, x2) in zip(horas, horas[1:]):
            if x2 < x1:
                problemas.append((v["id_visita"], f"La hora de {NOMBRE[c2]} es anterior a la de {NOMBRE[c1]}"))
        presentes = [c for c, _ in horas]
        if presentes:
            ultimo = max(ORDEN.index(c) for c in presentes)
            for c in ORDEN[:ultimo]:
                if c in ("llamado_v", "llamado2", "fin2") or c in presentes or c not in v:
                    continue
                problemas.append((v["id_visita"], f"Falta {NOMBRE[c]}"))
        a = v.get("acompanantes")
        if a is not None and pd.notna(a) and float(a) < 0:
            problemas.append((v["id_visita"], "El número de acompañantes no puede ser negativo"))
    return pd.DataFrame(problemas, columns=["id_visita", "Problema"])


def cubre_el_proceso() -> pd.DataFrame:
    """Lista de chequeo del OE1: cada etapa del proceso con al menos un campo del registro."""
    etapas = [("Llegada a la sala de espera", "llegada"), ("Confirmación en ventanilla", "confirmacion"),
              ("Llamado por altavoz y pantalla", "llamado_v, llamado1"), ("Inicio de la punción", "llamado1"),
              ("Término de la punción", "fin1"), ("Acompañantes", "acompanantes (o estimados por el modelo)"),
              ("Tipo de paciente y programa de origen", "urgencia, programa")]
    return pd.DataFrame([{"Etapa del proceso": e, "Campo del registro": c, "Cubierta": True} for e, c in etapas])


def es_valido(fila: dict) -> list[str]:
    """Para la pantalla: problemas de una sola visita antes de guardarla."""
    p = revisar(pd.DataFrame([{"id_visita": 0, **fila}]))
    return p["Problema"].tolist()


__all__ = ["DICCIONARIO", "revisar", "cubre_el_proceso", "es_valido", "np"]
