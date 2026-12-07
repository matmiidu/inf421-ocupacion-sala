"""Lo que el panel le dice al personal, en palabras, con el porqué de cada cosa.

Cada aviso responde a una pregunta concreta del personal: ¿falta gente en recepción o en los
puestos?, ¿sobra en algún tramo?, ¿se va a llenar o colapsar la sala?, ¿hay pacientes
inmunodeprimidos esperando con la sala llena?, ¿alguien lleva demasiado esperando?
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import DURACION_FRANJA, INMUNODEPRIMIDOS, SILLAS, a_hora


@dataclass
class Aviso:
    nivel: str            # "ahora": hacerlo ya; "pronto": prepararse; "bien": no hay que hacer nada
    titulo: str
    detalle: str
    aplicar: bool = False   # se puede aplicar el plan de dotación con un botón


def _tramos(tabla: pd.DataFrame, necesita: str, hay: str, signo: int) -> list[tuple[int, int]]:
    """Tramos seguidos de franjas en que lo necesario es mayor (signo 1) o menor (-1) que lo planificado."""
    marca = (np.sign(tabla[necesita] - tabla[hay]) == signo).to_numpy()
    dif = (tabla[necesita] - tabla[hay]).to_numpy()
    tramos, ini = [], None
    for j, m in enumerate(marca):
        if ini is not None and (not m or dif[j] != dif[ini]):   # un tramo = misma diferencia
            tramos.append((ini, j - 1))
            ini = None
        if m and ini is None:
            ini = j
    if ini is not None:
        tramos.append((ini, len(marca) - 1))
    return tramos


def minutos(x: float) -> str:
    return f"{max(0, round(x)):.0f} min"


def _plural(n: int, uno: str, varios: str) -> str:
    return uno if n == 1 else varios


def avisos(dot, pr, pr_plan, registro: pd.DataFrame, t: float, personas_ahora: float,
           espera_ventanilla: float, espera_puesto: float) -> list[Aviso]:
    tab = dot.tabla.reset_index(drop=True)
    out: list[Aviso] = []

    def inicio(j: int) -> float:
        return int(tab.loc[j, "k"]) * DURACION_FRANJA

    def fin(j: int) -> str:
        return a_hora((int(tab.loc[j, "k"]) + 1) * DURACION_FRANJA)

    # 1 y 2. falta gente en recepción o en los puestos
    casos = [("Recepción necesaria", "Recepción planificada", "ventanilla", "recepción", "persona", "personas",
              espera_ventanilla, "lo llamen a la ventanilla"),
             ("Puestos necesarios", "Puestos planificados", "puesto", "los puestos", "funcionaria", "funcionarias",
              espera_puesto, "pase al puesto después de la ventanilla")]
    for necesita, hay, ev, donde, uno, varios, meta, que in casos:
        tramos = _tramos(tab, necesita, hay, 1)
        if not tramos:
            continue
        a, b = tramos[0]
        n_nec, n_hay = int(tab.loc[a:b, necesita].max()), int(tab.loc[a, hay])
        falta = n_nec - n_hay
        ya = inicio(a) <= t
        cuando = "ahora" if ya else f"desde las {a_hora(inicio(a))}"
        lleg = tab.loc[a:b, "Llegarán (aprox.)"].sum()
        con_hay = tab.loc[a:b, f"Espera {ev} con lo planificado (P90)"].max()
        con_nec = tab.loc[a:b, f"Espera {ev} con lo recomendado (P90)"].max()
        limite = getattr(dot, "sala_max", None)
        por_sala = (ev == "puesto" and limite is not None and con_hay <= meta + 0.5
                    and "Sala P90 con lo planificado" in tab)
        if por_sala:
            # la espera ya cumple la meta: el refuerzo es para que la sala no pase el límite de colapso
            sala_hay = tab.loc[a:b, "Sala P90 con lo planificado"].max()
            sala_nec = tab.loc[a:b, "Sala P90 con lo recomendado"].max()
            justo = abs(sala_hay - limite) < 1 or abs(sala_nec - limite) < 1

            def gente(x: float) -> str:   # cerca del límite, un decimal para que no parezcan iguales
                return f"{x:.1f}".replace(".", ",") if justo else f"{x:.0f}"
            if sala_hay - sala_nec < 1:
                # reforzar no cambia la sala: no se pide personal, se avisa del límite
                tramo = f"entre las {a_hora(max(inicio(a), t))} y las {fin(b)}"
                cuanto = (f"llegaría a unas {sala_hay:.0f} personas, justo en el límite de colapso" if justo else
                          f"llegaría a {sala_hay:.0f} personas, sobre el límite de colapso ({limite:.0f})")
                out.append(Aviso(
                    "pronto", (f"La sala quedaría justo en el límite de colapso {tramo}" if justo else
                               f"La sala pasaría el límite de colapso {tramo} aunque se abran más puestos"),
                    f"En 1 de cada 10 días {cuanto}. La espera ya cumple la meta y abrir más puestos casi no lo cambia: "
                    f"conviene pedir a los acompañantes que esperen fuera si pueden o correr algunas citas (Plan del día)."))
                continue
            despues = (f"con {n_nec}, se queda en {gente(sala_nec)} personas o menos." if sala_nec <= limite else
                       f"con {n_nec}, baja a {gente(sala_nec)}.")
            detalle = (f"Llegarán unas {lleg:.0f} personas en ese tramo. La espera ya cumple la meta, pero la sala se "
                       f"llenaría demasiado: con {n_hay}, en 1 de cada 10 días llegaría a {gente(sala_hay)} personas, "
                       f"sobre el límite de colapso ({gente(limite)}); {despues}")
        else:
            detalle = (f"Llegarán unas {lleg:.0f} personas en ese tramo. Con {n_hay}, uno de cada 10 pacientes esperaría "
                       f"más de {minutos(con_hay)} hasta que {que}; con {n_nec}, menos de {minutos(con_nec)} "
                       f"(la meta es {minutos(meta)}).")
        out.append(Aviso(
            "ahora" if ya else "pronto",
            f"{'Hace' if ya else 'Hará'} falta {falta} {_plural(falta, uno, varios)} más en {donde} {cuando} "
            f"y hasta las {fin(b)} ({n_nec} en total)"
            + (" para que la sala no colapse" if por_sala else ""),
            detalle, True))

    # 3. sobra gente por al menos una hora: capacidad ociosa
    for necesita, hay, donde, uno, varios in [("Puestos necesarios", "Puestos planificados", "los puestos", "funcionaria", "funcionarias"),
                                              ("Recepción necesaria", "Recepción planificada", "recepción", "persona", "personas")]:
        for a, b in _tramos(tab, necesita, hay, -1):
            if b - a < 1:
                continue
            sobra = int((tab.loc[a:b, hay] - tab.loc[a:b, necesita]).min())
            if sobra < 1:
                continue
            n_nec = int(tab.loc[a:b, necesita].max())
            out.append(Aviso(
                "pronto",
                f"Entre las {a_hora(max(inicio(a), t))} y las {fin(b)} {_plural(n_nec, 'basta', 'bastan')} {n_nec} en {donde}: "
                f"{sobra} {_plural(sobra, uno, varios)} {_plural(sobra, 'puede', 'pueden')} apoyar en otra tarea",
                "Con menos personas la espera igual queda dentro de la meta. Es capacidad ociosa: sirve para reforzar "
                "recepción, preparar insumos o cubrir colaciones sin que se forme fila.", True))
            break

    # 4. la sala de espera
    k0 = int(t // DURACION_FRANJA)
    prox = pr.tabla.iloc[k0: k0 + 4]
    p_col = prox["Prob. de colapso"].to_numpy()
    llena = np.where(pr.banda["p50"][int(t):] >= SILLAS)[0]
    if len(p_col) and p_col.max() >= 0.5:
        j = int(np.argmax(p_col >= 0.5))
        txt = (f"En {round(10 * p_col[j])} de cada 10 días simulados la sala pasa el límite que el personal marca "
               f"como colapso entre las {prox['Franja'].iloc[j].replace('-', ' y las ')}.")
        if pr_plan is not None:
            pp = pr_plan.tabla.iloc[k0: k0 + 4]["Prob. de colapso"].to_numpy()
            if round(10 * pp.max()) < round(10 * p_col[j]):
                txt += f" Con la dotación recomendada baja a {round(10 * pp.max())} de cada 10."
            else:
                txt += " Reforzar el personal no alcanza a evitarlo."
            if pp.max() >= 0.5:
                txt += (" Conviene avisar a algunas citas de esa hora que pueden venir más tarde "
                        "(ver Plan del día, citas que conviene correr).")
        out.append(Aviso("ahora", "Riesgo de colapso de la sala de espera", txt))
    elif len(llena) and personas_ahora < SILLAS:
        out.append(Aviso(
            "pronto", f"La sala quedaría sin sillas libres cerca de las {a_hora(t + llena[0])}",
            f"Se estiman más de {SILLAS} personas, contando pacientes y acompañantes. Conviene llamar a ventanilla sin "
            "pausas y pedir a los acompañantes que esperen fuera si pueden."))

    # 5. pacientes que no deberían seguir esperando
    if len(registro):
        esperan = registro[registro["llamado1"].isna() & (registro["llegada"] <= t)]
        num = esperan["numero"] if "numero" in esperan else esperan["id_visita"]
        inmuno = esperan[esperan["programa"].isin(INMUNODEPRIMIDOS)]
        if len(inmuno) and personas_ahora >= SILLAS - 1:
            nums = ", ".join(str(int(x)) for x in num[inmuno.index].head(6))
            n = len(inmuno)
            out.append(Aviso(
                "ahora", f"{n} {_plural(n, 'paciente', 'pacientes')} de Oncología o Trasplante "
                         f"{_plural(n, 'espera', 'esperan')} con la sala llena",
                f"Números {nums}. Son pacientes inmunodeprimidos: conviene que esperen en un lugar aparte (llamarlos primero alarga la espera del resto)."))
        # a quien llegó antes de su hora se le cuenta la espera desde su hora
        desde = esperan["llegada"]
        if "hora_agendada" in esperan:
            desde = np.fmax(desde, esperan["hora_agendada"].where(~esperan["urgencia"].astype(bool)))
        largo = esperan[(t - desde) > espera_ventanilla + espera_puesto + 10]
        if len(largo):
            peor = largo.loc[desde[largo.index].idxmin()]
            n = len(largo)
            ayuno = largo["tipo"].isin(["Sangre en ayuno", "Curva de glucosa"]).sum()
            out.append(Aviso(
                "pronto", f"El número {int(num[peor.name])} lleva {minutos(t - desde[peor.name])} esperando",
                f"{n} {_plural(n, 'paciente lleva', 'pacientes llevan')} más de "
                f"{minutos(espera_ventanilla + espera_puesto + 10)} en la sala"
                + (f", {ayuno} en ayuno: revisar que no se les venza el ayuno." if ayuno else ".")))

    if not any(x.nivel in ("ahora", "pronto") for x in out):
        hasta = a_hora((int(tab["k"].max()) + 1) * DURACION_FRANJA) if len(tab) else a_hora(t)
        out.append(Aviso(
            "bien", f"Con la dotación de ahora alcanza hasta las {hasta}",
            f"Nueve de cada 10 pacientes pasarán a ventanilla en menos de {minutos(espera_ventanilla)} y al puesto en "
            f"menos de {minutos(espera_puesto)}. No hace falta cambiar nada."))
    orden = {"ahora": 0, "pronto": 1, "bien": 2}
    return sorted(out, key=lambda x: orden[x.nivel])
