"""Pruebas automatizadas (etapa 5: se repiten con cada cambio del código)."""
import numpy as np
import pandas as pd
import pytest

from poc.avisos import avisos
from poc.config import NIVELES, TIPOS, Mundo, Servicio
from poc.des import Pacientes, personas_en_sala, simular
from poc.dotacion import dotacion_necesaria
from poc.escenarios import Escenario, _registro, generar_dia
from poc.indicadores import indicadores_franja, personas_por_minuto, uso_puestos
from poc.mundo import generar_mundo
from poc.pronostico import Estado, capacidad_maxima, estado_puestos, pronosticar, suponer_sin_confirmar
from poc.vivo import fila_puestos, fila_ventanilla
from poc.recomendacion import correr_citas, evaluar_acciones
from poc.registro import revisar
from poc.submodelos import Modelo
from poc.validacion import entrenar, estado_hasta
from poc.verificacion import condiciones_extremas, contra_erlang, erlang_c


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


# ------------------------------------------------------------------ motor de colas (SimPy)
def test_un_puesto_atiende_en_orden_de_llegada():
    rec = simular(_pacientes([0, 1, 2]), [1] * 17, n_ventanillas=0)
    assert np.allclose(rec.llamado1, [0, 5, 10])
    assert np.allclose(rec.fin1, [5, 10, 15])


def test_la_velocidad_de_la_funcionaria_alarga_la_toma():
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


def test_ventanillas_por_franja():
    p = _pacientes([0, 0, 0, 0]); p.ventanilla[:] = 10
    rec = simular(p, [7] * 17, n_ventanillas=[1] * 17)
    assert np.allclose(np.sort(rec.llamado_v), [0, 10, 20, 30])
    p = _pacientes([31, 31, 31]); p.ventanilla[:] = 10
    rec = simular(p, [7] * 17, n_ventanillas=[1] + [3] * 16)    # desde las 8:30 hay tres ventanillas
    assert np.allclose(rec.llamado_v, [31, 31, 31])


def test_el_puesto_que_cierra_termina_la_atencion_en_curso():
    rec = simular(_pacientes([115, 116, 117], box=10), [2] * 4 + [1] * 13, n_ventanillas=0)
    assert np.allclose(rec.llamado1, [115, 116, 125])     # a las 10:00 queda un puesto: el tercero espera


def test_el_uso_de_puestos_no_pasa_de_100_al_cerrar_puestos():
    # 7 atenciones que empiezan a las 9:55 y terminan a las 10:10, cuando el plan baja a 5 puestos
    r = pd.DataFrame({"llamado1": [115.0] * 7, "fin1": [130.0] * 7,
                      "llamado2": [np.nan] * 7, "fin2": [np.nan] * 7})
    plan = [7] * 4 + [5] * 13
    uso = uso_puestos(r, plan)
    assert uso.max() <= 1.0
    assert uso[4] == pytest.approx(70 / (7 * 10 + 5 * 20))


def test_en_los_puestos_pasa_primero_a_quien_le_toca_por_su_hora():
    # un puesto, ocupado hasta el minuto 15 por quien llegó al 0 (cita al 0)
    # A llegó al 1 con cita a las 8:40 (min 40); B llegó al 5 con cita a las 8:10 (min 10)
    p = _pacientes([0, 1, 5], box=10)
    p.hora_cita = np.array([0.0, 40.0, 10.0])
    rec = simular(p, [1] * 17, n_ventanillas=0)
    assert rec.llamado1[2] == pytest.approx(10)      # B: a su hora
    assert rec.llamado1[1] == pytest.approx(20)      # A: después, aunque llegó antes


def test_quien_llega_temprano_se_atiende_si_hay_puesto_libre():
    p = _pacientes([0], box=5)
    p.hora_cita = np.array([30.0])
    rec = simular(p, [1] * 17, n_ventanillas=0)
    assert rec.llamado1[0] == pytest.approx(0)       # un puesto libre no queda esperando


def test_personas_incluye_acompanantes():
    p = _pacientes([0, 0], box=10)
    rec = simular(p, [1] * 17, n_ventanillas=0)
    sala = personas_en_sala(p, rec, np.array([2, 0]))
    assert sala[1] == 1 + 2
    assert sala[12] == 0


# ------------------------------------------------------------------ registro e indicadores
def test_el_registro_no_le_pregunta_al_paciente(mundo):
    r = pd.concat([d.registro for d in mundo])
    anotados = r["acompanantes"].notna().mean()
    assert 0.1 < anotados < 0.6            # recepción solo anota a veces
    assert (r["acompanantes"].dropna() >= 0).all()
    assert set(r["programa"]) <= {"Oncología", "Trasplante", "Lista de espera"}


def test_las_marcas_tienen_tres_niveles(mundo):
    assert set(pd.concat([d.marcas for d in mundo])["estado"]) <= set(NIVELES)


def test_indicadores_coinciden_con_el_estado_verdadero(mundo):
    for d in mundo[:5]:
        _, pers = personas_por_minuto(d.registro, d.acompanantes)
        assert np.allclose(pers, d.personas)


def test_reglas_de_consistencia_del_registro(mundo):
    assert revisar(mundo[0].registro).empty
    malo = mundo[0].registro.head(3).copy()
    malo.loc[malo.index[0], "fin1"] = malo.loc[malo.index[0], "llamado1"] - 1
    malo.loc[malo.index[1], "acompanantes"] = -1
    malo.loc[malo.index[2], "confirmacion"] = np.nan
    assert set(revisar(malo)["id_visita"]) == set(malo["id_visita"])


def test_condiciones_extremas():
    assert condiciones_extremas()["Aprobada"].all()


def test_erlang_c():
    assert erlang_c(0.8, 1 / 7.5, 7) == pytest.approx(4.60, abs=0.05)
    assert contra_erlang(replicas=8, largo=3000)["Aprobada"]


def test_ley_de_little_en_un_escenario():
    e = Escenario(t_ventanilla=2.2)
    pac, acomp = generar_dia(e, np.random.default_rng(3))
    rec = simular(pac, e.servicio().puestos_por_franja(), 2, monitor=True, acompanantes=acomp)
    est = rec.estado
    L = (est["fila_ventanilla"] + est["en_ventanilla"] + est["esperando_puesto"]).mean()
    lw = len(pac) / len(est["personas"]) * np.nanmean(rec.llamado1 - pac.llegada)
    assert L == pytest.approx(lw, rel=0.02)
    t = indicadores_franja(_registro(pac, rec), e.servicio(), acomp)
    assert len(t) == 17 and t["Uso de puestos"].between(0, 1.3).all()


# ------------------------------------------------------------------ submodelos
def test_calibrar_acerca_los_parametros_a_la_verdad(modelo):
    m, prior = Mundo(), Modelo.solo_prior()
    g = float(np.exp(np.mean(np.log(list(m.velocidad_func.values())))))
    for t in TIPOS:
        assert abs(modelo.despacho.box[t][0] - m.box[t][0] * g) < 0.4
    assert abs(modelo.despacho.ventanilla[0] - m.ventanilla[0]) < 0.15
    err_v = np.mean([abs(modelo.despacho.velocidad.get(k, 1) - v / g) for k, v in m.velocidad_func.items()])
    assert err_v < 0.05
    err = lambda mod: np.mean([abs(mod.ocupacion.acompanantes[c] - v) for c, v in m.acompanantes.items()])
    assert err(modelo) < err(prior)


def test_sin_registro_el_modelo_usa_los_supuestos():
    p = Modelo.solo_prior()
    assert p.despacho.ventanilla[0] == 3.0
    assert p.ocupacion.umbral == pytest.approx(21.0)


# ------------------------------------------------------------------ tiempos para el personal
def test_pronostico_entrega_banda_ordenada(modelo, mundo):
    d = mundo[22]
    pr = pronosticar(modelo, d.agenda, d.servicio, replicas=30)
    b = pr.banda
    assert (b["p10"] <= b["p50"]).all() and (b["p50"] <= b["p90"]).all()
    assert pr.tabla["Prob. de colapso"].between(0, 1).all()
    assert (pr.por_paciente["salida"] >= pr.por_paciente["llamado"]).all()


def test_pronostico_en_vivo_respeta_lo_registrado(modelo, mundo):
    d = mundo[22]
    est = estado_hasta(d.registro, 90.0)
    pr = pronosticar(modelo, d.agenda, d.servicio, replicas=20, estado=est)
    ya = est.registro.dropna(subset=["llamado1"])
    ids = "v" + ya["id_visita"].astype(int).astype(str)
    fijo = pr.por_paciente.set_index("id").loc[ids, "llamado"].to_numpy()
    assert np.allclose(fijo, ya["llamado1"].to_numpy())
    en_puesto = est.registro[est.registro["llamado1"].notna() & est.registro["fin1"].isna()]
    sal = pr.por_paciente.set_index("id").loc["v" + en_puesto["id_visita"].astype(int).astype(str), "salida"]
    assert (sal >= 90).all()                     # quien está en el puesto sale después de ahora


def test_urgencia_no_espera_mas_que_un_agendado(modelo, mundo):
    d = mundo[22]
    pr = pronosticar(modelo, d.agenda, d.servicio, replicas=40, estado=estado_hasta(d.registro, 30.0))
    assert np.median(pr.sondas["urgencia"]) <= np.median(pr.sondas["agendado"]) + 0.5


def test_atenciones_no_superan_la_capacidad(modelo, mundo):
    d = mundo[22]
    pr = pronosticar(modelo, d.agenda, d.servicio, replicas=30, estado=estado_hasta(d.registro, 60.0))
    mezcla = d.agenda["tipo"].value_counts(normalize=True).to_dict()
    cap = capacidad_maxima(modelo, d.servicio, 60, 120, mezcla)
    assert np.median(pr.atenciones(60, 120)) <= cap * 1.15 + d.servicio.puestos_manana


def test_estado_puestos(modelo, mundo):
    d = mundo[22]
    est = estado_hasta(d.registro, 60.0)
    ep = estado_puestos(modelo, est.registro, d.servicio, 60.0)
    assert len(ep) == d.servicio.puestos_manana
    assert (ep.loc[ep["Estado"] == "Atendiendo", "Se libera en (min)"] > 0).all()


# ------------------------------------------------------------------ dotación y avisos
def test_mas_demanda_pide_mas_personas(modelo, mundo):
    d = mundo[22]
    normal = dotacion_necesaria(modelo, d.agenda, d.servicio, replicas=6, horizonte=4)
    doble = pd.concat([d.agenda, d.agenda.assign(id_agenda=d.agenda["id_agenda"] + 1000)])
    alta = dotacion_necesaria(modelo, doble, d.servicio, replicas=6, horizonte=4)
    total = lambda x: (x.tabla["Puestos necesarios"] + x.tabla["Recepción necesaria"]).sum()
    assert total(alta) > total(normal)
    assert alta.tabla["Puestos necesarios"].between(1, 7).all()


def test_avisos_en_palabras(modelo, mundo):
    d = mundo[22]
    est = estado_hasta(d.registro, 60.0)
    dot = dotacion_necesaria(modelo, d.agenda, d.servicio, est, replicas=6, horizonte=4)
    pr = pronosticar(modelo, d.agenda, d.servicio, replicas=20, estado=est)
    lista = avisos(dot, pr, None, est.registro, 60.0, 20.0, 8, 7)
    assert lista and all(a.titulo and a.detalle for a in lista)
    assert {a.nivel for a in lista} <= {"ahora", "pronto", "bien"}


# ------------------------------------------------------------------ correr citas
def test_correr_citas_respeta_ayuno_y_tope(modelo, mundo):
    d = mundo[22]
    movidas, _, _ = correr_citas(modelo, d.agenda, d.servicio, replicas=20, max_citas=6)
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
    acciones, _, _ = evaluar_acciones(modelo, d.agenda, d.servicio, replicas=12, max_citas=3)
    assert acciones["Acción"].iloc[0] == "Dejar todo como está"
    assert any("ventanilla" in a for a in acciones["Acción"])


def test_servicio_con_plan_por_franja():
    s = Servicio(plan_puestos=tuple([6] * 17), plan_ventanillas=tuple([3] * 17))
    assert s.puestos_por_franja()[0] == 6 and s.ventanillas_por_franja()[5] == 3


# ------------------------------------------------------------------ tótem, ventanilla y filas
def _sin_confirmar(registro, t0):
    """Lo que vería el panel a las t0: quien no confirmó en ventanilla no dice a qué viene."""
    r = estado_hasta(registro, t0).registro.copy()
    falta = r["confirmacion"].isna()
    r.loc[falta, ["id_agenda", "hora_agendada"]] = np.nan
    for c in ["grupo", "tipo", "programa"]:
        r[c] = r[c].astype(object)
        r.loc[falta, c] = None
    return r, falta


def test_antes_de_ventanilla_se_supone_la_cita_sin_contarla_dos_veces(modelo, mundo):
    d = mundo[22]
    r, falta = _sin_confirmar(d.registro, 75.0)
    assert falta.sum() >= 1
    s = suponer_sin_confirmar(r, d.agenda, modelo, 75.0)
    assert s["tipo"].notna().all() and s["grupo"].notna().all()
    citas = s["id_agenda"].dropna().astype(int)
    assert citas.is_unique                                   # ninguna cita se asigna dos veces
    assert (s.loc[falta & s["urgencia"], "tipo"] == "Sangre").all()
    assert s.loc[falta & ~s["urgencia"], "id_agenda"].notna().all()
    pr = pronosticar(modelo, d.agenda, d.servicio, replicas=10, estado=Estado(75.0, s))
    assert len(pr.por_paciente)


def test_filas_respetan_las_prioridades(mundo):
    r = estado_hasta(mundo[22].registro, 75.0).registro
    fv = fila_ventanilla(r, 75.0)
    assert (np.diff(fv["urgencia"].astype(int).to_numpy()) <= 0).all()      # urgencias primero
    normales = fv[~fv["urgencia"]]
    assert normales["llegada"].is_monotonic_increasing                     # después, por llegada
    fp = fila_puestos(r, 75.0)
    assert fp["_p"].is_monotonic_increasing                                 # urgencia, hora fija, resto


# ------------------------------------------------------------------ pruebas de rigor (profesor, 25-11)
def test_los_imprevistos_no_cambian_los_dias_de_siempre():
    """Agregar los campos de imprevistos al hospital virtual no puede cambiar los días ya generados."""
    a = generar_mundo(list(pd.bdate_range("2026-09-07", periods=2)), semilla=3)
    b = generar_mundo(list(pd.bdate_range("2026-09-07", periods=2)), semilla=3, m=Mundo(urgencias_extra=(), ventanilla_lenta=()))
    for x, y in zip(a, b):
        pd.testing.assert_frame_equal(x.registro, y.registro)


def test_un_brote_agrega_urgencias_en_su_tramo():
    import dataclasses
    from poc import rigor
    agenda, turno, m, semilla, _ = rigor.armar_dia(rigor.TIPO["normal"], 0)
    base = rigor.vivir(agenda, turno, m, semilla).registro
    brote = rigor.vivir(agenda, turno, dataclasses.replace(m, urgencias_extra=((60, 120, 30.0),)), semilla).registro
    extra = brote["urgencia"].sum() - base["urgencia"].sum()
    assert extra >= 15
    nuevas = brote[brote["urgencia"]]["llegada"]
    assert ((nuevas >= 60) & (nuevas < 120)).sum() >= extra


def test_mismo_dia_con_otra_dotacion_no_cambia_lo_ya_ocurrido():
    """Sin y con la herramienta viven los mismos pacientes; cambiar la dotación desde las 10:00 no cambia la mañana."""
    from poc import rigor
    agenda, turno, m, semilla, _ = rigor.armar_dia(rigor.TIPO["normal"], 1)
    a = rigor.vivir(agenda, turno, m, semilla).registro
    pp = turno.puestos_por_franja(); pp[4:] = [7] * (len(pp) - 4)
    b = rigor.vivir(agenda, rigor.con_plan(turno, pp, turno.ventanillas_por_franja()), m, semilla).registro
    assert list(a["id_visita"]) == list(b["id_visita"])
    antes = a["llamado1"] < 110
    np.testing.assert_allclose(a.loc[antes, "llamado1"], b.loc[antes, "llamado1"])


def test_detector_avisa_un_accidente_y_no_un_dia_comun(modelo, mundo):
    from poc import rigor
    d = mundo[-1]
    ref = rigor.referencia(modelo, d.agenda, d.servicio, replicas=150)
    assert not [x for s, x in rigor.detectar(d.registro, 150, ref, modelo) if s == "sobrecarga"]
    r = d.registro.copy()
    extra = r[r["urgencia"]].head(1)
    extra = pd.concat([extra] * 20, ignore_index=True)
    extra["llegada"] = np.linspace(100, 145, 20)
    extra["id_visita"] = np.arange(10_000, 10_020)
    senales = rigor.detectar(pd.concat([r, extra], ignore_index=True), 150, ref, modelo)
    assert any(s == "sobrecarga" and "urgencias" in x for s, x in senales)


def test_dotacion_con_tope_y_sala(modelo, mundo):
    d = mundo[-1]
    dot = dotacion_necesaria(modelo, d.agenda, d.servicio, replicas=4, tope_puestos=5, sala_max=modelo.ocupacion.umbral)
    assert max(dot.puestos) <= 5


def test_medir_compara_hora_anunciada_y_quien_sale(mundo):
    from poc import rigor
    d = mundo[-1]
    fila, pac, pers = rigor.medir(d, d.servicio, None, 27.0)
    ag = ~pac["urgencia"]
    assert np.allclose(pac.loc[ag, "anunciado"], pac.loc[ag, "cita"], equal_nan=True)
    assert len(pers) >= 510 and fila["Salieron y volvieron"] == 0
    # si un paciente sale de la sala, la sala tiene una persona menos mientras no está
    x = d.registro.loc[(d.registro["llamado1"] - d.registro["confirmacion"]).idxmax()]
    assert x["llamado1"] - x["confirmacion"] > 5
    anun = pd.DataFrame([{"id_visita": x["id_visita"], "sale": x["confirmacion"] + 1, "vuelve": x["llamado1"] - 2,
                          "anunciado": x["llamado1"], "mediana": x["llamado1"]}])
    _, pac2, pers2 = rigor.medir(d, d.servicio, anun, 27.0)
    minuto = int(x["confirmacion"] + 3)
    assert pers2[minuto] == pytest.approx(pers[minuto] - 1 - d.acompanantes[d.registro.index.get_loc(x.name)], abs=1e-6)


def test_metricas_de_error():
    """MAE, MSE y RMSE con un caso calculable a mano: errores -2, 0 y 4."""
    from poc.validacion import metricas_error
    m = metricas_error([-2, 0, 4, np.nan])
    assert m["N"] == 3
    assert m["MAE"] == pytest.approx(2.0)
    assert m["MSE"] == pytest.approx(20 / 3)
    assert m["RMSE"] == pytest.approx(np.sqrt(20 / 3))
    assert m["Sesgo"] == pytest.approx(2 / 3)
    assert m["RMSE"] >= m["MAE"]
