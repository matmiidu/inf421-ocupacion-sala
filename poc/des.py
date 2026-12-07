"""Motor de colas de la sala, escrito con SimPy (simulación de eventos discretos).

Es la "cañería" del profesor y el sistema de dos colas en serie del marco metodológico
(etapa 2): entra un flujo de pacientes, pasa por la recepción en ventanilla y por los puestos
de punción, y lo que se acumula entre la entrada y la salida es la sala de espera.

- Cada ventanilla es una persona de recepción y cada puesto una funcionaria: cada una toma al
  siguiente paciente de su fila (las urgencias pasan primero).
- Ventanilla: después de las urgencias, por orden de llegada (antes de la ventanilla nadie sabe
  quién tiene hora). Puestos: urgencias; después la segunda toma de la curva (hora fija);
  después cada agendado según la hora de su cita, o según la hora en que confirmó si llegó
  atrasado. Quien llega temprano se atiende antes solo si no hay otro a quien ya le toca: un
  puesto libre nunca queda esperando. Cuántas ventanillas y puestos
  están abiertos cambia por franja; al cerrar, se termina la atención en curso.
- La curva de glucosa vuelve a la fila dos horas después de la primera toma.

El mismo motor se usa de dos formas:

- con los valores verdaderos del hospital virtual, para generar el registro de los pacientes
  virtuales (mundo.py), guardando además el estado verdadero minuto a minuto (verificación);
- con los valores aprendidos por los submodelos, para estimar los tiempos de cada paciente.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import simpy

from .config import DURACION_FRANJA, ESPERA_CURVA_MIN, HORIZONTE_MIN, N_FRANJAS, SILLAS


@dataclass
class Pacientes:
    """Un día de pacientes, como arreglos paralelos (uno por paciente)."""
    llegada: np.ndarray       # minuto de llegada a la sala
    curva: np.ndarray         # bool: curva de glucosa (dos tomas separadas por 2 horas)
    urgencia: np.ndarray      # bool: entra con prioridad
    ventanilla: np.ndarray    # minutos de atención en ventanilla
    box1: np.ndarray          # minutos en el puesto (primera toma)
    box2: np.ndarray          # minutos en el puesto (segunda toma, solo curva)
    # Para estimar durante el día: dónde está cada paciente en t0 y cuándo entra al motor.
    # etapa 0 = por pasar a ventanilla, 1 = esperando el puesto, 2 = esperando la segunda toma,
    # 3 = en el puesto (primera toma), 4 = en el puesto (segunda toma), 5 = en ventanilla.
    # entrada NaN = ya se fue.
    entrada: np.ndarray | None = None
    etapa: np.ndarray | None = None
    orden: np.ndarray | None = None        # desempate en la fila (hora en que se puso en ella)
    sin_factor: np.ndarray | None = None   # True: su duración ya es la definitiva
    puesto_ini: np.ndarray | None = None   # puesto que ocupa en t0 (etapas 3 y 4)
    hora_cita: np.ndarray | None = None    # hora de la cita (NaN: urgencia o sin cita conocida)
    # Solo en el hospital virtual, cuando el personal sigue los avisos (ver Servicio.prioriza_avisos):
    prioritario: np.ndarray | None = None  # bool: se le llama primero si la sala está llena al confirmar
    limite_espera: np.ndarray | None = None  # minuto desde el que se le llama primero (NaN: no aplica)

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
    estado: dict | None = None   # estado verdadero minuto a minuto (solo si se pide)

    @property
    def salida(self) -> np.ndarray:
        return np.where(np.isnan(self.fin2), self.fin1, self.fin2)


def _bordes(puestos_por_franja: list[int]):
    """Funciones para saber cuántos puestos hay en cada minuto y cuándo cambia."""
    def capacidad(t: float) -> int:
        return puestos_por_franja[min(max(int(t // DURACION_FRANJA), 0), N_FRANJAS - 1)]

    def proximo(t: float, activo: bool, k: int) -> float | None:
        """Próximo borde de franja en que el puesto k pasa a estar activo (o inactivo)."""
        for j in range(int(t // DURACION_FRANJA) + 1, N_FRANJAS):
            if (puestos_por_franja[j] >= k) == activo:
                return float(j * DURACION_FRANJA)
        return None
    return capacidad, proximo


def simular(p: Pacientes, puestos_por_franja: list[int], n_ventanillas: int | list[int],
            factores: list[float] | None = None, monitor: bool = False,
            acompanantes: np.ndarray | None = None) -> Recorrido:
    """n_ventanillas: un número fijo o uno por franja. factores[k]: cuánto más lenta es la
    funcionaria del puesto k+1 (1 = promedio).

    Con monitor=True guarda el estado verdadero minuto a minuto: pacientes en la fila de
    ventanilla, en ventanilla, esperando el puesto, entre las tomas de la curva, en los puestos
    y, si se dan los acompañantes, las personas en la sala.
    """
    n = len(p)
    env = simpy.Environment()
    n_puestos = max(max(puestos_por_franja), 1)
    factores = list(factores) if factores is not None else [1.0] * n_puestos
    factores += [1.0] * (n_puestos - len(factores))
    sin_factor = np.zeros(n, bool) if p.sin_factor is None else p.sin_factor
    entrada = p.llegada if p.entrada is None else p.entrada
    etapa_ini = np.zeros(n, int) if p.etapa is None else p.etapa
    orden = entrada if p.orden is None else p.orden
    puesto_ini = np.full(n, np.nan) if p.puesto_ini is None else p.puesto_ini
    cita = np.full(n, np.nan) if p.hora_cita is None else np.asarray(p.hora_cita, float)
    prioritario = np.zeros(n, bool) if p.prioritario is None else np.asarray(p.prioritario, bool)
    limite = np.full(n, np.nan) if p.limite_espera is None else np.asarray(p.limite_espera, float)
    sala = {"personas": 0.0}   # personas en la sala el último minuto (lo ve el personal)

    def turno(i: int, ahora: float) -> float:
        """Lugar en la fila de los puestos: la hora de su cita, o ahora si ya pasó (o no tiene)."""
        if p.urgencia[i] or np.isnan(cita[i]):
            return ahora
        return max(ahora, float(cita[i]))

    llv = np.full(n, np.nan); conf = np.full(n, np.nan)
    ll1 = np.full(n, np.nan); f1 = np.full(n, np.nan)
    ll2 = np.full(n, np.nan); f2 = np.full(n, np.nan)
    pu1 = np.full(n, np.nan); pu2 = np.full(n, np.nan)

    vent_franja = [n_ventanillas] * N_FRANJAS if np.isscalar(n_ventanillas) else list(n_ventanillas)
    capacidad, proximo = _bordes(puestos_por_franja)
    cap_v, proximo_v = _bordes(vent_franja)
    hay_ventanilla = max(vent_franja) > 0
    seq = itertools.count()
    fila = simpy.PriorityStore(env)       # esperando el puesto
    fila_v = simpy.PriorityStore(env)     # esperando la ventanilla
    cuenta = {"en_puesto": 0, "entre_tomas": 0, "en_ventanilla": 0, "copias": 0}

    def prio_normal(i: int) -> int:
        if p.urgencia[i]:
            return 0
        if prioritario[i] and sala["personas"] >= SILLAS - 1:
            return 1
        if not np.isnan(limite[i]) and env.now >= limite[i]:
            return 1
        return 2

    def vencer(i: int):
        """Pasado su límite, si aún no lo llaman, el personal lo pone primero (copia en la fila)."""
        yield env.timeout(limite[i] - env.now)
        if np.isnan(ll1[i]):
            cuenta["copias"] += 1
            a_la_fila(i, 1, env.now, 1)

    def confirmado(i: int):
        prio = prio_normal(i)
        a_la_fila(i, prio, turno(i, env.now), 1)
        if prio == 2 and not np.isnan(limite[i]):
            env.process(vencer(i))

    def a_la_fila(i: int, prio: int, orden_i: float, etapa: int):
        fila.put(simpy.PriorityItem((prio, orden_i, next(seq)), (i, etapa)))

    def termino(i: int, etapa: int):
        if etapa == 1:
            f1[i] = env.now
            if p.curva[i]:
                env.process(vuelve(i))
        else:
            f2[i] = env.now

    def vuelve(i: int):
        cuenta["entre_tomas"] += 1
        yield env.timeout(ESPERA_CURVA_MIN)
        cuenta["entre_tomas"] -= 1
        a_la_fila(i, 1, env.now, 2)      # la segunda toma tiene hora fija: va antes que los normales

    def paciente(i: int):
        yield env.timeout(max(float(entrada[i]) - env.now, 0.0))
        e = etapa_ini[i]
        prio = 0 if p.urgencia[i] else 2
        if e == 1:
            a_la_fila(i, prio, float(orden[i]), 1)
        elif e == 2:
            a_la_fila(i, 1, float(orden[i]), 2)
        elif not hay_ventanilla:
            llv[i] = conf[i] = env.now
            confirmado(i)
        else:
            # quien ya estaba en ventanilla en t0 termina primero
            clave = (-1 if e == 5 else prio, float(orden[i]), next(seq))
            fila_v.put(simpy.PriorityItem(clave, i))

    def recepcion(k: int):
        """La persona de la ventanilla k: llama al siguiente número mientras su ventanilla esté abierta."""
        while True:
            t = env.now
            if k > cap_v(t):
                nxt = proximo_v(t, True, k)
                if nxt is None:
                    return
                yield env.timeout(nxt - t)
                continue
            cierre = proximo_v(t, False, k)
            pedido = fila_v.get()
            if cierre is None:
                item = yield pedido
            else:
                yield pedido | env.timeout(cierre - t)
                if not pedido.triggered:
                    pedido.cancel()
                    continue
                item = pedido.value
            i = item.item
            if np.isnan(llv[i]):
                llv[i] = env.now
            cuenta["en_ventanilla"] += 1
            yield env.timeout(float(p.ventanilla[i]))
            cuenta["en_ventanilla"] -= 1
            conf[i] = env.now
            confirmado(i)

    def atender(k: int, i: int, etapa: int):
        if etapa == 1:
            ll1[i] = env.now; pu1[i] = k; dur = p.box1[i]
        else:
            ll2[i] = env.now; pu2[i] = k; dur = p.box2[i]
        if not sin_factor[i]:
            dur = dur * factores[k - 1]
        cuenta["en_puesto"] += 1
        yield env.timeout(float(dur))
        cuenta["en_puesto"] -= 1
        termino(i, etapa)

    def funcionaria(k: int, ocupante):
        if ocupante is not None:          # en t0 ya estaba atendiendo a alguien
            i, etapa = ocupante
            (pu1 if etapa == 1 else pu2)[i] = k
            yield env.timeout(max(float(entrada[i]) - env.now, 0.0))   # el pronóstico parte en t0
            cuenta["en_puesto"] += 1
            yield env.timeout(float(p.box1[i] if etapa == 1 else p.box2[i]))
            cuenta["en_puesto"] -= 1
            termino(i, etapa)
        while True:
            t = env.now
            if k > capacidad(t):
                nxt = proximo(t, True, k)
                if nxt is None:
                    return
                yield env.timeout(nxt - t)
                continue
            cierre = proximo(t, False, k)
            pedido = fila.get()
            if cierre is None:
                item = yield pedido
            else:
                yield pedido | env.timeout(cierre - t)
                if not pedido.triggered:
                    pedido.cancel()
                    continue
                item = pedido.value
            i, etapa = item.item
            if etapa == 1 and not np.isnan(ll1[i]):   # la otra copia de alguien ya llamado
                cuenta["copias"] -= 1
                continue
            yield from atender(k, i, etapa)

    # quién ocupa cada puesto al inicio (pronóstico durante el día)
    ocupantes: dict[int, tuple[int, int]] = {}
    sin_puesto = []
    for i in np.where(np.isin(etapa_ini, (3, 4)) & ~np.isnan(entrada))[0]:
        etapa = 1 if etapa_ini[i] == 3 else 2
        k = int(puesto_ini[i]) if not np.isnan(puesto_ini[i]) else -1
        if 1 <= k <= n_puestos and k not in ocupantes:
            ocupantes[k] = (i, etapa)
        else:
            sin_puesto.append((i, etapa))
    for i, etapa in sin_puesto:
        libres = [k for k in range(1, n_puestos + 1) if k not in ocupantes]
        if libres:
            ocupantes[libres[0]] = (i, etapa)
    for k in range(1, n_puestos + 1):
        env.process(funcionaria(k, ocupantes.get(k)))
    for k in range(1, max(vent_franja) + 1):
        env.process(recepcion(k))
    for i in range(n):
        if not np.isnan(entrada[i]) and etapa_ini[i] not in (3, 4):
            env.process(paciente(i))

    estado = None
    if monitor:
        estado = {c: np.zeros(HORIZONTE_MIN) for c in
                  ("fila_ventanilla", "en_ventanilla", "esperando_puesto", "entre_tomas", "en_puesto", "personas")}
        llegada = p.llegada
        acomp = np.zeros(n) if acompanantes is None else np.asarray(acompanantes, float)

        def observador():
            for minuto in range(HORIZONTE_MIN):
                # se mira un instante después del minuto, cuando ya pasó todo lo de ese minuto
                yield env.timeout(minuto + 1e-7 - env.now)
                fv = len(fila_v.items)
                estado["fila_ventanilla"][minuto] = fv
                estado["en_ventanilla"][minuto] = cuenta["en_ventanilla"]
                en_fila = len(fila.items) - cuenta["copias"]
                estado["esperando_puesto"][minuto] = en_fila
                estado["entre_tomas"][minuto] = cuenta["entre_tomas"]
                estado["en_puesto"][minuto] = cuenta["en_puesto"]
                # acompañantes de quien llegó y todavía no se va
                salida = np.where(p.curva, f2, f1)
                dentro = (llegada <= minuto) & ~(salida <= minuto)
                esperan = fv + cuenta["en_ventanilla"] + en_fila + cuenta["entre_tomas"]
                estado["personas"][minuto] = esperan + acomp[dentro].sum()
                sala["personas"] = estado["personas"][minuto]

        env.process(observador())
    env.run()
    return Recorrido(llv, conf, ll1, f1, ll2, f2, pu1, pu2, estado)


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
