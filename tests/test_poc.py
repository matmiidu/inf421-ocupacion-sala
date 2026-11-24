"""Pruebas de la prueba de concepto."""
import numpy as np
import pandas as pd
import pytest

from poc.config import Mundo, NIVELES, TIPOS
from poc.des import Pacientes, personas_en_sala, simular
from poc.mundo import generar_mundo
from poc.pronostico import capacidad_maxima, estado_puestos, pronosticar
from poc.recomendacion import correr_citas, evaluar_acciones
from poc.submodelos import Modelo
from poc.validacion import entrenar, estado_hasta


@pytest.fixture(scope="module")
def mundo():
    return generar_mundo(list(pd.bdate_range("2026-09-07", periods=25)), semilla=1)


@pytest.fixture(scope="module")
def modelo(mundo):
    return entrenar(mundo[:20])


def _pacientes(llegadas, box=5.0):
    n = len(llegadas)
    return Pacientes(np.array(llegadas, float), np.zeros(n, bool), np.zeros(n, bool), np.zeros(n),
                     np.full(n, box), np.zeros(n))


# ------------------------------------------------------------------ motor de colas
def test_un_puesto_atiende_en_orden_de_llegada():
    rec = simular(_pacientes([0, 1, 2]), [1] * 17, n_ventanillas=0)
    assert np.allclose(rec.llamado1, [0, 5, 10])
    assert np.allclose(rec.fin1, [5, 10, 15])


def test_la_velocidad_del_tecnologo_alarga_la_toma():
    rec = simular(_pacientes([0]), [1] * 17, n_ventanillas=0, factores=[1.2])
    assert rec.fin1[0] == pytest.approx(6.0)


def test_la_curva_vuelve_a_las_dos_horas():
    p = _pacientes([0])
    p.curva[:] = True; p.box2[:] = 4
    rec = simular(p, [7] * 17, n_ventanillas=0)
    assert rec.llamado2[0] == pytest.approx(rec.fin1[0] + 120)
    assert rec.fin2[0] == pytest.approx(rec.llamado2[0] + 4)


def test_ventanilla_registra_llamado_y_confirmacion():
    p = _pacientes([0, 0]); p.ventanilla[:] = 2
    rec = simular(p, [7] * 17, n_ventanillas=1)
    assert np.allclose(rec.llamado_v, [0, 2]) and np.allclose(rec.confirmacion, [2, 4])


def test_personas_incluye_acompanantes():
    p = _pacientes([0, 0], box=10)
    rec = simular(p, [1] * 17, n_ventanillas=0)
    sala = personas_en_sala(p, rec, np.array([2, 0]))
    assert sala[1] == 1 + 2      # uno espera; el que está en el puesto deja a sus 2 acompañantes en la sala
    assert sala[12] == 0         # el primero ya salió y el segundo está en el puesto, solo


# ------------------------------------------------------------------ hospital virtual
def test_el_registro_no_guarda_acompanantes(mundo):
    assert "acompanantes" not in mundo[0].registro.columns


def test_las_marcas_tienen_tres_niveles(mundo):
    assert set(pd.concat([d.marcas for d in mundo])["estado"]) <= set(NIVELES)


# ------------------------------------------------------------------ submodelos
def test_calibrar_acerca_los_parametros_a_la_verdad(modelo):
    m, prior = Mundo(), Modelo.solo_prior()
    g = float(np.exp(np.mean(np.log(list(m.velocidad_tm.values())))))
    for t in TIPOS:
        assert abs(modelo.despacho.box[t][0] - m.box[t][0] * g) < 0.4
    assert abs(modelo.despacho.ventanilla[0] - m.ventanilla[0]) < abs(prior.despacho.ventanilla[0] - m.ventanilla[0])
    err_v = np.mean([abs(modelo.despacho.velocidad.get(k, 1) - v / g) for k, v in m.velocidad_tm.items()])
    assert err_v < 0.05
    err = lambda mod: np.mean([abs(mod.ocupacion.acompanantes[c] - v) for c, v in m.acompanantes.items()])
    assert err(modelo) < err(prior)


def test_sin_registro_el_modelo_usa_los_supuestos():
    p = Modelo.solo_prior()
    assert p.despacho.ventanilla[0] == 3.0
    assert p.ocupacion.umbral == pytest.approx(21.0)


# ------------------------------------------------------------------ pronóstico y tiempos
def test_pronostico_entrega_banda_ordenada(modelo, mundo):
    d = mundo[22]
    pr = pronosticar(modelo, d.agenda, d.servicio, replicas=40)
    b = pr.banda
    assert (b["p10"] <= b["p50"]).all() and (b["p50"] <= b["p90"]).all()
    assert len(pr.tabla) == 17
    assert pr.tabla["Prob. de colapso"].between(0, 1).all()
    assert pr.por_paciente["prob_llega"].between(0, 1).all()


def test_pronostico_en_vivo_respeta_lo_registrado(modelo, mundo):
    d = mundo[22]
    est = estado_hasta(d.registro, 90.0)
    assert (est.registro["llegada"] <= 90).all()
    assert not (est.registro[["llamado_v", "llamado1", "fin1"]] > 90).any().any()
    pr = pronosticar(modelo, d.agenda, d.servicio, replicas=30, estado=est)
    assert pr.t0 == 90.0
    assert set(pr.sondas) == {"agendado", "urgencia"}
    llamados = pr.por_paciente["llamado"].dropna()
    ya_llamados = est.registro.dropna(subset=["llamado1"])
    ids = "v" + ya_llamados["id_visita"].astype(int).astype(str)
    fijo = pr.por_paciente.set_index("id").loc[ids, "llamado"].to_numpy()
    assert np.allclose(fijo, ya_llamados["llamado1"].to_numpy())   # lo ya ocurrido no se re-simula
    assert len(llamados)


def test_urgencia_no_espera_mas_que_un_agendado(modelo, mundo):
    d = mundo[22]
    pr = pronosticar(modelo, d.agenda, d.servicio, replicas=60, estado=estado_hasta(d.registro, 30.0))
    assert np.median(pr.sondas["urgencia"]) <= np.median(pr.sondas["agendado"]) + 0.5


def test_atenciones_no_superan_la_capacidad(modelo, mundo):
    d = mundo[22]
    pr = pronosticar(modelo, d.agenda, d.servicio, replicas=40, estado=estado_hasta(d.registro, 60.0))
    mezcla = d.agenda["tipo"].value_counts(normalize=True).to_dict()
    cap = capacidad_maxima(modelo, d.servicio, 60, 120, mezcla)
    assert np.median(pr.atenciones(60, 120)) <= cap * 1.15 + d.servicio.puestos_manana


def test_estado_puestos(modelo, mundo):
    d = mundo[22]
    est = estado_hasta(d.registro, 60.0)
    ep = estado_puestos(modelo, est.registro, d.servicio, 60.0)
    assert len(ep) == d.servicio.puestos_manana
    assert (ep.loc[ep["Estado"] == "Atendiendo", "Se libera en (min)"] > 0).all()


# ------------------------------------------------------------------ recursos
def test_correr_citas_respeta_ayuno_y_tope(modelo, mundo):
    d = mundo[22]
    movidas, _, _ = correr_citas(modelo, d.agenda, d.servicio, replicas=30, max_citas=6)
    assert len(movidas) <= 6
    for _, m in movidas.iterrows():
        h, mi = map(int, m["Hora propuesta"].split(":"))
        minuto = h * 60 + mi - 480
        if m["Examen"] == "Sangre en ayuno":
            assert minuto <= 150
        if m["Examen"] == "Curva de glucosa":
            assert minuto <= 90


def test_evaluar_acciones_incluye_las_alternativas(modelo, mundo):
    d = mundo[22]
    acciones, _, _ = evaluar_acciones(modelo, d.agenda, d.servicio, replicas=20, max_citas=3)
    assert acciones["Acción"].iloc[0] == "Dejar todo como está"
    assert any("ventanilla" in a for a in acciones["Acción"])
