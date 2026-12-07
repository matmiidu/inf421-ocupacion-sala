"""Parámetros del servicio, catálogo de exámenes y grupos de pacientes.

Convención de tiempo: minutos desde las 8:00 (0 = 8:00, 510 = 16:30).

No hay datos reales del laboratorio. Por eso el modelo parte de lo único que se sabe y se
calibra solo con el registro que se va acumulando día a día. Hay tres familias de valores y el
código nunca las mezcla:

- DECLARADO: lo que informó el servicio en el levantamiento (7 puestos, 14 sillas,
  jornada 8:00 a 16:30, punción de 5 a 10 minutos, peak de 8:00 a 10:00, ayuno de 12 horas).
- PRIOR: el valor con que parte el modelo el primer día. Sale de lo declarado o, si no hay
  dato, de un supuesto explícito (los del informe 2 cuando existen). Cada prior tiene un peso:
  vale como si se hubieran observado unos pocos datos, y el registro real lo va desplazando.
- MUNDO: los valores "verdaderos" del hospital virtual que genera los pacientes de la
  demostración. El modelo NO los ve. Son distintos del prior a propósito, para demostrar que
  la calibración corrige los supuestos iniciales.
"""
from __future__ import annotations

from dataclasses import dataclass, field

HORA_INICIO = 8 * 60
JORNADA_MIN = 510            # DECLARADO: 8:00 a 16:30
ULTIMA_HORA_AGENDA = 480     # se agenda hasta las 16:00
DURACION_FRANJA = 30
N_FRANJAS = JORNADA_MIN // DURACION_FRANJA   # 17 franjas
HORIZONTE_MIN = 600          # la simulación sigue hasta despachar a todos (tope 18:00)

SILLAS = 14                  # DECLARADO
PUESTOS_MAX = 7              # DECLARADO

GRUPOS = ["Niño (0-14)", "Adulto (15-64)", "Adulto mayor (65+)"]
TIPOS = ["Sangre", "Sangre en ayuno", "Curva de glucosa"]
NIVELES = ["normal", "llena", "colapsada"]   # marcas del personal
# Programa de origen (informe 2, sección 2.3). Oncología y Trasplante son inmunodeprimidos:
# no conviene que esperen en una sala llena.
PROGRAMAS = ["Oncología", "Trasplante", "Lista de espera"]
INMUNODEPRIMIDOS = {"Oncología", "Trasplante"}

# Metas que usa el panel para recomendar (se pueden cambiar en el panel).
ESPERA_ACEPTABLE = 15        # minutos hasta el puesto que no debería superar 9 de cada 10 pacientes
ESPERA_VENTANILLA_ACEPTABLE = 8
SATURACION_PUESTOS = 0.85    # marco metodológico: sobre 85 % de uso los puestos están saturados
CAPACIDAD_OCIOSA = 0.50      # bajo 50 % de uso hay capacidad ociosa

# Restricción clínica para correr citas: los exámenes en ayuno no pueden pasar a la tarde
# (DECLARADO: ayuno máximo de 12 horas). La curva requiere dos tomas separadas por 2 horas.
HORA_LIMITE_TIPO = {"Sangre": ULTIMA_HORA_AGENDA, "Sangre en ayuno": 150, "Curva de glucosa": 90}
ESPERA_CURVA_MIN = 120


def a_hora(minutos: float) -> str:
    total = int(round(HORA_INICIO + minutos))
    return f"{total // 60:02d}:{total % 60:02d}"


def de_hora(texto: str) -> float:
    h, m = str(texto).strip().split(":")[:2]
    return int(h) * 60 + int(m) - HORA_INICIO


def etiqueta_franja(k: int) -> str:
    return f"{a_hora(k * DURACION_FRANJA)}-{a_hora((k + 1) * DURACION_FRANJA)}"


@dataclass(frozen=True)
class Servicio:
    """Lo que el hospital fija cada día y conoce de antemano: el turno."""
    puestos_manana: int = 7          # DECLARADO
    puestos_tarde: int = 5           # supuesto del informe 2 (baja la dotación desde las 10:00)
    cambio_dotacion_min: int = 120
    n_ventanillas: int = 2           # supuesto del informe 2
    # Funcionaria TENS (Técnico en Enfermería de Nivel Superior) en cada puesto, del 1 al 7.
    # Lo conoce la jefatura por el turno.
    funcionarias: tuple = ("TENS-01", "TENS-02", "TENS-03", "TENS-04", "TENS-05", "TENS-06", "TENS-07")

    # Plan por franja (17 valores) cuando la jefatura cambia la dotación durante el día, por
    # ejemplo al seguir una recomendación del panel. Si es None se usa la regla mañana/tarde.
    plan_puestos: tuple | None = None
    plan_ventanillas: tuple | None = None
    # Si el personal sigue los avisos de pacientes que no deberían seguir esperando (pruebas de las
    # correcciones del informe): llama primero a los inmunodeprimidos cuando la sala está llena y a
    # quien viene en ayuno cuando lleva más de limite_ayuno minutos desde su hora.
    prioriza_avisos: bool = False
    limite_ayuno: float = 25.0
    solo_ayuno: bool = False         # True: los inmunodeprimidos no pasan primero

    def puestos_por_franja(self) -> list[int]:
        if self.plan_puestos is not None:
            return list(self.plan_puestos)
        return [self.puestos_manana if k * DURACION_FRANJA < self.cambio_dotacion_min
                else self.puestos_tarde for k in range(N_FRANJAS)]

    def ventanillas_por_franja(self) -> list[int]:
        if self.plan_ventanillas is not None:
            return list(self.plan_ventanillas)
        return [self.n_ventanillas] * N_FRANJAS


@dataclass
class Prior:
    """Con qué parte el modelo el primer día, sin ningún registro."""
    asistencia: float = 0.85                     # supuesto: 15% de inasistencia
    adelanto_media: float = -5.0                 # supuesto: llegan 5 min antes de su hora
    adelanto_desv: float = 8.0
    urgencias_por_hora: float = 2.0              # supuesto
    box_media: float = 7.5                       # DECLARADO: punción de 5 a 10 min, se toma la media
    box_desv: float = 1.5
    ventanilla_media: float = 3.0                # supuesto del informe 2 (recepción calibrada en 3 min)
    ventanilla_desv: float = 1.0
    # Acompañantes por grupo: el informe 2 supuso 0,5 por paciente; los menores de edad
    # siempre vienen con un adulto responsable. El tipo de examen parte sin efecto.
    acompanantes_grupo: dict = field(default_factory=lambda: {
        "Niño (0-14)": 1.0, "Adulto (15-64)": 0.5, "Adulto mayor (65+)": 0.5})
    umbral_colapso: float = SILLAS * 1.5         # supuesto: 14 sentados y 7 de pie


# Cuánto pesa cada prior, medido en datos equivalentes. Con pocos días manda el prior; con
# muchos, el registro.
PESO_PRIOR = {"asistencia": 20, "adelanto": 15, "box": 20, "ventanilla": 20, "urgencias": 3,
              "acompanantes": 0.5, "umbral": 6.0}


# ---------------------------------------------------------------- mundo virtual
@dataclass(frozen=True)
class Mundo:
    """Valores verdaderos de los pacientes virtuales. El modelo no los ve."""
    asistencia: dict = field(default_factory=lambda: {
        "Niño (0-14)": 0.87, "Adulto (15-64)": 0.78, "Adulto mayor (65+)": 0.93})
    asistencia_tipo: dict = field(default_factory=lambda: {
        "Sangre": 0.0, "Sangre en ayuno": -0.04, "Curva de glucosa": 0.04})
    # Minutos respecto de la hora agendada (negativo = antes). Los mayores llegan muy temprano
    # y quien viene en ayuno llega antes para terminar luego.
    adelanto: dict = field(default_factory=lambda: {
        "Niño (0-14)": (-4.0, 7.0), "Adulto (15-64)": (-7.0, 9.0), "Adulto mayor (65+)": (-20.0, 11.0)})
    adelanto_tipo: dict = field(default_factory=lambda: {
        "Sangre": 0.0, "Sangre en ayuno": -6.0, "Curva de glucosa": -3.0})
    mezcla_grupos: tuple = (0.10, 0.55, 0.35)
    mezcla_programas: tuple = (0.35, 0.15, 0.50)
    # Las urgencias son de Oncología y Trasplante (marco metodológico, etapa 2).
    mezcla_programas_urgencia: tuple = (0.65, 0.35, 0.0)
    mezcla_tipos: tuple = (0.55, 0.35, 0.10)
    box: dict = field(default_factory=lambda: {
        "Sangre": (7.0, 1.5), "Sangre en ayuno": (8.0, 1.8), "Curva de glucosa": (5.5, 1.0)})
    # Velocidad de cada funcionaria: 1 = promedio, 1,2 = se demora 20% más.
    velocidad_func: dict = field(default_factory=lambda: {
        "TENS-01": 0.85, "TENS-02": 0.90, "TENS-03": 0.95, "TENS-04": 1.00, "TENS-05": 1.00,
        "TENS-06": 1.05, "TENS-07": 1.10, "TENS-08": 1.15, "TENS-09": 1.20, "TENS-10": 1.30})
    # Recepción es la etapa más lenta (declarado). Valor inventado para la demostración: la sala
    # colapsa en el peak casi todos los días, como describe el problema del informe.
    ventanilla: tuple = (2.75, 0.9)
    # Acompañantes medios por grupo y tipo: quien se saca sangre en ayuno o se hace la curva
    # suele venir acompañado (mareo); los niños siempre vienen con alguien.
    acompanantes: dict = field(default_factory=lambda: {
        ("Niño (0-14)", "Sangre"): 1.3, ("Niño (0-14)", "Sangre en ayuno"): 1.4,
        ("Niño (0-14)", "Curva de glucosa"): 1.5,
        ("Adulto (15-64)", "Sangre"): 0.35, ("Adulto (15-64)", "Sangre en ayuno"): 0.6,
        ("Adulto (15-64)", "Curva de glucosa"): 0.8,
        ("Adulto mayor (65+)", "Sangre"): 0.9, ("Adulto mayor (65+)", "Sangre en ayuno"): 1.1,
        ("Adulto mayor (65+)", "Curva de glucosa"): 1.2})
    urgencias_por_hora: float = 2.5
    umbral_colapso: float = 27.0     # el personal siente la sala colapsada sobre ~27 personas
    ruido_marca: float = 1.5         # cuánto se equivoca el personal al juzgar la sala
    # Pacientes agendados por hora (8:00, 9:00, ..., 15:00): peak de 8:00 a 10:00 (DECLARADO).
    agenda_por_hora: tuple = (44, 40, 28, 20, 14, 12, 12, 10)
    prob_falta_personal: float = 0.15   # días con un puesto menos en la mañana
    conteos_por_dia: int = 2            # conteos rápidos opcionales (o lecturas de un sensor)
    # Recepción anota los acompañantes solo cuando alcanza a verlos; el resto lo estima el modelo.
    prob_anota_acompanantes: float = 0.3

    # Imprevistos para las pruebas de rigor (sugerencia del profesor del 25-11). Con los valores
    # por defecto no cambian nada: los días de siempre salen idénticos.
    urgencias_extra: tuple = ()        # ((desde, hasta, urgencias por hora), ...): un brote o un accidente
    ventanilla_lenta: tuple = ()       # (desde, hasta, factor): el sistema de la ventanilla anda lento
    asistencia_delta: float = 0.0      # cambio en la probabilidad de llegar (lluvia, paro)
    adelanto_delta: float = 0.0        # minutos que se suman a la llegada (negativo = más temprano)


CATEGORIAS = [(g, t) for g in GRUPOS for t in TIPOS]


# Ficha de cada parámetro: valor inicial, de dónde sale y cómo se calibra. La usa el panel.
FICHA = [
    ("Puestos de punción", "7", "Declarado", "Fijo (capacidad física)"),
    ("Sillas de la sala de espera", "14", "Declarado", "Fijo (capacidad física)"),
    ("Jornada", "8:00 a 16:30", "Declarado", "Fijo"),
    ("Puestos desde las 10:00", "5", "Supuesto del informe 2", "Lo fija la jefatura en el turno de cada día"),
    ("Ventanillas", "2", "Supuesto del informe 2", "Lo fija la jefatura en el turno de cada día"),
    ("Funcionaria en cada puesto", "Según el turno", "Turno del día", "Lo fija la jefatura en el turno de cada día"),
    ("Agendados que llegan", "85 %", "Supuesto", "Citas de la agenda contra llegadas del tótem, por edad y examen"),
    ("Minutos de anticipación", "5 (±8)", "Supuesto", "Llegada del tótem menos hora de la cita, por edad y examen"),
    ("Urgencias por hora", "2", "Supuesto", "Urgencias registradas en cada franja"),
    ("Minutos en el puesto", "7,5 (±1,5)", "Declarado (5 a 10 min)", "Llamado y término de cada toma, por examen"),
    ("Velocidad de cada funcionaria", "Igual para todos", "Supuesto", "Tiempos de cada toma según quién la hizo"),
    ("Minutos en ventanilla", "3 (±1)", "Supuesto del informe 2", "Llamado del número a ventanilla y confirmación"),
    ("Acompañantes por paciente", "0,5 (1 los niños)", "Supuesto del informe 2",
     "Los que anota recepción cuando los ve, marcas de sala llena y conteos opcionales"),
    ("Umbral de colapso", "21 personas", "Supuesto (14 sentados y 7 de pie)", "Marcas de sala colapsada del personal"),
]
