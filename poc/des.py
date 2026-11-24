"""Motor de colas de la sala: la "cañería" del profesor.

Entra un flujo de pacientes (llegadas), pasa por la ventanilla y por los puestos de punción
(el estrechamiento), y lo que se acumula entre la entrada y la salida es la sala de espera
(el estanque). El mismo motor se usa de dos formas:

- con los valores verdaderos del mundo virtual, para generar el registro de los pacientes
  virtuales (mundo.py);
- con los valores aprendidos por los submodelos, para pronosticar un día (pronostico.py).

Es una simulación de eventos discretos escrita con heapq, sin SimPy, porque el pronóstico
la repite cientos de veces por día y necesita ser rápida.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np

from .config import DURACION_FRANJA, ESPERA_CURVA_MIN, HORIZONTE_MIN, N_FRANJAS

LLEGA, FIN_VENTANILLA, FIN_BOX, VUELVE, CAMBIO = range(5)


@dataclass
class Pacientes:
    """Un día de pacientes, como arreglos paralelos (uno por paciente)."""
    llegada: np.ndarray       # minuto de llegada a la sala
    curva: np.ndarray         # bool: curva de glucosa (dos tomas separadas por 2 horas)
    urgencia: np.ndarray      # bool: entra con prioridad
    ventanilla: np.ndarray    # minutos de atención en ventanilla
    box1: np.ndarray          # minutos en el puesto (primera toma)
    box2: np.ndarray          # minutos en el puesto (segunda toma, solo curva)
    # Para pronosticar durante el día: dónde está cada paciente en t0 y cuándo entra al motor.
    # etapa 0 = por pasar a ventanilla, 1 = esperando el puesto, 2 = esperando la segunda toma,
    # 3 = en el puesto (primera toma), 4 = en el puesto (segunda toma). entrada NaN = ya se fue.
    entrada: np.ndarray | None = None
    etapa: np.ndarray | None = None
    orden: np.ndarray | None = None   # desempate en la fila (hora en que se puso en ella)
    sin_factor: np.ndarray | None = None   # True: su duración ya es la definitiva (en el puesto en t0)

    def __len__(self) -> int:
        return len(self.llegada)


@dataclass
class Recorrido:
    """Lo que le pasó a cada paciente. NaN cuando no aplica."""
    llamado_v: np.ndarray        # su número aparece en la pantalla de ventanilla
    confirmacion: np.ndarray
    llamado1: np.ndarray
    fin1: np.ndarray
    llamado2: np.ndarray
    fin2: np.ndarray
    puesto1: np.ndarray
    puesto2: np.ndarray

    @property
    def salida(self) -> np.ndarray:
        return np.where(np.isnan(self.fin2), self.fin1, self.fin2)


def simular(p: Pacientes, puestos_por_franja: list[int], n_ventanillas: int,
            factores: list[float] | None = None) -> Recorrido:
    """factores[k]: cuánto más lento es el tecnólogo del puesto k+1 (1 = promedio)."""
    n = len(p)
    factores = list(factores) if factores is not None else [1.0] * max(puestos_por_franja)
    sin_factor = np.zeros(n, bool) if p.sin_factor is None else p.sin_factor
    llv = np.full(n, np.nan)
    conf = np.full(n, np.nan); ll1 = np.full(n, np.nan); f1 = np.full(n, np.nan)
    ll2 = np.full(n, np.nan); f2 = np.full(n, np.nan)
    pu1 = np.full(n, np.nan); pu2 = np.full(n, np.nan)

    def capacidad(t: float) -> int:
        return puestos_por_franja[min(max(int(t // DURACION_FRANJA), 0), N_FRANJAS - 1)]

    eventos: list = []
    seq = 0
    entrada = p.llegada if p.entrada is None else p.entrada
    etapa_ini = np.zeros(n, int) if p.etapa is None else p.etapa
    orden = entrada if p.orden is None else p.orden
    for i in range(n):
        if not np.isnan(entrada[i]):
            eventos.append((float(entrada[i]), seq, LLEGA, i)); seq += 1
    for k in range(1, N_FRANJAS):
        eventos.append((float(k * DURACION_FRANJA), seq, CAMBIO, -1)); seq += 1
    heapq.heapify(eventos)

    cola_v: list = []          # (prioridad, hora, seq, i)
    cola_b: list = []          # (prioridad, hora, seq, i, etapa)
    ventanillas_libres = n_ventanillas
    libres = list(range(1, max(puestos_por_franja) + 1))
    ocupados = 0

    def atender_ventanilla(t: float):
        nonlocal ventanillas_libres, seq
        while ventanillas_libres > 0 and cola_v:
            _, _, _, i = heapq.heappop(cola_v)
            ventanillas_libres -= 1
            llv[i] = t
            heapq.heappush(eventos, (t + p.ventanilla[i], seq, FIN_VENTANILLA, i)); seq += 1

    def atender_box(t: float):
        nonlocal ocupados, seq
        while cola_b and ocupados < capacidad(t) and libres:
            _, _, _, i, etapa = heapq.heappop(cola_b)
            ocupados += 1
            puesto = libres.pop(0)
            if etapa == 1:
                ll1[i] = t; pu1[i] = puesto; dur = p.box1[i]
            else:
                ll2[i] = t; pu2[i] = puesto; dur = p.box2[i]
            if not sin_factor[i]:
                dur = dur * factores[puesto - 1]
            heapq.heappush(eventos, (t + dur, seq, FIN_BOX, i * 2 + (etapa - 1))); seq += 1
            # se guarda el puesto para liberarlo al terminar
            puestos_en_uso[i * 2 + (etapa - 1)] = puesto

    puestos_en_uso: dict = {}
    while eventos:
        t, _, tipo, x = heapq.heappop(eventos)
        if tipo == LLEGA and etapa_ini[x] > 0:
            e = etapa_ini[x]
            prio = {1: 0 if p.urgencia[x] else 2, 2: 1, 3: -1, 4: -1}[e]
            heapq.heappush(cola_b, (prio, float(orden[x]), seq, x, 2 if e in (2, 4) else 1)); seq += 1
            atender_box(t)
        elif tipo == LLEGA:
            prio = 0 if p.urgencia[x] else 2
            if n_ventanillas > 0:
                heapq.heappush(cola_v, (prio, t, seq, x)); seq += 1
                atender_ventanilla(t)
            else:
                llv[x] = t; conf[x] = t
                heapq.heappush(cola_b, (prio, t, seq, x, 1)); seq += 1
                atender_box(t)
        elif tipo == FIN_VENTANILLA:
            ventanillas_libres += 1
            conf[x] = t
            prio = 0 if p.urgencia[x] else 2
            heapq.heappush(cola_b, (prio, t, seq, x, 1)); seq += 1
            atender_ventanilla(t)
            atender_box(t)
        elif tipo == FIN_BOX:
            i, etapa = divmod(x, 2)
            ocupados -= 1
            libres.append(puestos_en_uso.pop(x)); libres.sort()
            if etapa == 0:
                f1[i] = t
                if p.curva[i]:
                    heapq.heappush(eventos, (t + ESPERA_CURVA_MIN, seq, VUELVE, i)); seq += 1
            else:
                f2[i] = t
            atender_box(t)
        elif tipo == VUELVE:
            # la segunda toma de la curva tiene hora fija: entra con prioridad sobre los normales
            heapq.heappush(cola_b, (1, t, seq, x, 2)); seq += 1
            atender_box(t)
        else:  # CAMBIO de dotación
            atender_box(t)
    return Recorrido(llv, conf, ll1, f1, ll2, f2, pu1, pu2)


MINUTOS = np.arange(HORIZONTE_MIN, dtype=float)


def _presentes(inicios: np.ndarray, fines: np.ndarray, pesos: np.ndarray | None = None) -> np.ndarray:
    """Cuántos intervalos [inicio, fin) cubren cada minuto de MINUTOS (con pesos opcionales)."""
    ok = ~(np.isnan(inicios) | np.isnan(fines))
    a, b = inicios[ok], fines[ok]
    if pesos is None:
        return (np.searchsorted(np.sort(a), MINUTOS, side="right")
                - np.searchsorted(np.sort(b), MINUTOS, side="right")).astype(float)
    w = pesos[ok].astype(float)
    serie = np.zeros(len(MINUTOS) + 1)
    ia = np.clip(np.ceil(a).astype(int), 0, len(MINUTOS))
    ib = np.clip(np.ceil(b).astype(int), 0, len(MINUTOS))
    np.add.at(serie, ia, w)
    np.add.at(serie, ib, -w)
    return np.cumsum(serie)[:-1]


def pacientes_en_sala(p: Pacientes, r: Recorrido) -> np.ndarray:
    """Pacientes esperando (antes de la primera toma y entre las dos tomas de la curva)."""
    return _presentes(p.llegada, r.llamado1) + _presentes(r.fin1, r.llamado2)


def personas_en_sala(p: Pacientes, r: Recorrido, acompanantes: np.ndarray) -> np.ndarray:
    """Pacientes esperando más sus acompañantes. El acompañante se queda en la sala desde que
    llega el paciente hasta que este se va (también mientras el paciente está en el puesto)."""
    return pacientes_en_sala(p, r) + _presentes(p.llegada, r.salida, acompanantes)


def por_franja(serie: np.ndarray, como: str = "max") -> np.ndarray:
    """Resume una serie por minuto en las 17 franjas de la jornada."""
    bloques = serie[: N_FRANJAS * DURACION_FRANJA].reshape(N_FRANJAS, DURACION_FRANJA)
    return bloques.max(axis=1) if como == "max" else bloques.mean(axis=1)
