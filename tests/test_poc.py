"""Pruebas de la prueba de concepto."""
import numpy as np
import pandas as pd
import pytest

from poc.config import Mundo, Prior, Servicio, TIPOS
from poc.des import Pacientes, personas_en_sala, simular
from poc.mundo import generar_mundo
from poc.pronostico import Estado, pronosticar
from poc.recomendacion import recomendar
from poc.submodelos import Modelo
from poc.validacion import estado_hasta


@pytest.fixture(scope="module")
def mundo():
    return generar_mundo(list(pd.bdate_range("2026-09-07", periods=25)), semilla=1)


@pytest.fixture(scope="module")
def modelo(mundo):
    h = mundo[:20]
    cat = lambda k: pd.concat([getattr(d, k) for d in h], ignore_index=True)
    return Modelo.ajustar(cat("agenda"), cat("registro"), cat("conteos"), cat("marcas"))


def _pacientes(llegadas, box=5.0):
    n = len(llegadas)
    return Pacientes(np.array(llegadas, float), np.zeros(n, bool), np.zeros(n, bool), np.zeros(n),
                     np.full(n, box), np.zeros(n))


def test_un_puesto_atiende_en_orden_de_llegada():
    rec = simular(_pacientes([0, 1, 2]), [1] * 17, n_ventanillas=0)
    assert np.allclose(rec.llamado1, [0, 5, 10])
    assert np.allclose(rec.fin1, [5, 10, 15])


def test_la_curva_vuelve_a_las_dos_horas():
    p = _pacientes([0])
    p.curva[:] = True; p.box2[:] = 4
    rec = simular(p, [7] * 17, n_ventanillas=0)
    assert rec.llamado2[0] == pytest.approx(rec.fin1[0] + 120)
    assert rec.fin2[0] == pytest.approx(rec.llamado2[0] + 4)


def test_nunca_hay_mas_atenciones_simultaneas_que_puestos(mundo):
    d = mundo[0]
    r = d.registro
    for t in np.arange(0, 480, 3):
        en_puesto = ((r.llamado1 <= t) & (t < r.fin1)).sum() + ((r.llamado2 <= t) & (t < r.fin2)).sum()
        assert en_puesto <= d.servicio.puestos_por_franja()[min(int(t // 30), 16)] + 1   # +1: cambio de dotación


def test_personas_incluye_acompanantes():
    p = _pacientes([0, 0], box=10)
    rec = simular(p, [1] * 17, n_ventanillas=0)
    sala = personas_en_sala(p, rec, np.array([2, 0]))
    assert sala[1] == 1 + 2      # uno espera; el que está en el puesto deja a sus 2 acompañantes en la sala
    assert sala[12] == 0         # el primero ya salió a los 10 y el segundo está en el puesto, solo


def test_reentrenar_acerca_los_parametros_a_la_verdad(modelo):
    m, prior = Mundo(), Modelo.solo_prior()
    for g, v in m.asistencia.items():
        assert abs(modelo.llegadas.asistencia[g] - v) < abs(prior.llegadas.asistencia[g] - v) + 0.01
    for t in TIPOS:
        assert abs(modelo.despacho.box[t][0] - m.box[t][0]) < 0.3
    err = lambda mod: np.mean([abs(mod.ocupacion.acompanantes[c] - v) for c, v in m.acompanantes.items()])
    assert err(modelo) < err(prior)


def test_el_registro_no_guarda_acompanantes(mundo):
    assert "acompanantes" not in mundo[0].registro.columns


def test_pronostico_entrega_banda_ordenada(modelo, mundo):
    d = mundo[22]
    pr = pronosticar(modelo, d.agenda, d.servicio, replicas=40)
    b = pr.banda
    assert (b["p10"] <= b["p50"]).all() and (b["p50"] <= b["p90"]).all()
    assert len(pr.tabla) == 17
    assert pr.tabla["Prob. de colapso"].between(0, 1).all()


def test_pronostico_en_vivo_respeta_lo_registrado(modelo, mundo):
    d = mundo[22]
    est = estado_hasta(d.registro, 90.0)
    assert (est.registro["llegada"] <= 90).all()
    assert not (est.registro[["llamado1", "fin1"]] > 90).any().any()
    pr = pronosticar(modelo, d.agenda, d.servicio, replicas=30, estado=est)
    assert pr.t0 == 90.0


def test_recomendar_respeta_el_ayuno(modelo, mundo):
    d = mundo[22]
    movidas, antes, despues = recomendar(modelo, d.agenda, d.servicio, replicas=30)
    if len(movidas):
        for _, m in movidas.iterrows():
            h, mi = map(int, m["Hora propuesta"].split(":"))
            minuto = h * 60 + mi - 480
            if m["Tipo"] == "Sangre en ayuno":
                assert minuto <= 150
            if m["Tipo"] == "Curva de glucosa":
                assert minuto <= 90
        assert (despues.tabla["Prob. de colapso"] >= 0.5).sum() <= (antes.tabla["Prob. de colapso"] >= 0.5).sum()
