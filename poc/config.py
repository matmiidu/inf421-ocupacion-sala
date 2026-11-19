"""Parámetros del servicio, catálogo de exámenes y grupos de pacientes.

Convención de tiempo: minutos desde las 8:00 (0 = 8:00, 510 = 16:30).

Hay tres familias de valores y el código nunca las mezcla:

- DECLARADO: lo que informó el servicio en el levantamiento (7 puestos, 14 sillas,
  jornada 8:00 a 16:30, punción de 5 a 10 minutos, peak de 8:00 a 10:00).
- PRIOR: el valor con que parte el modelo antes de ver datos. Sale de lo declarado o,
  si no hay dato, de un supuesto explícito (por ejemplo 0,5 acompañantes por paciente,
  el mismo supuesto del informe 2).
- MUNDO: los valores "verdaderos" con que se generan los pacientes virtuales. El modelo
  NO los conoce; los tiene que aprender del registro. Son distintos del prior a propósito,
  para poder demostrar que el reentrenamiento corrige los supuestos iniciales.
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

# Restricción clínica para reprogramar: los exámenes en ayuno no pueden correrse a la tarde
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
    """Lo que el hospital conoce y fija cada día: dotación y ventanillas."""
    puestos_manana: int = 7          # DECLARADO
    puestos_tarde: int = 5           # supuesto del informe 2 (baja la dotación desde las 10:00)
    cambio_dotacion_min: int = 120
    n_ventanillas: int = 2           # supuesto del informe 2
    ventanilla_media: float = 2.5    # supuesto: con 2,5 min la espera media queda en ~5 min (el servicio declaró 8)

    def puestos_por_franja(self) -> list[int]:
        return [self.puestos_manana if k * DURACION_FRANJA < self.cambio_dotacion_min
                else self.puestos_tarde for k in range(N_FRANJAS)]


@dataclass
class Prior:
    """Con qué parte el modelo antes de tener registros."""
    asistencia: float = 0.85                     # supuesto: 15% de inasistencia
    adelanto_media: float = -5.0                 # supuesto: llegan 5 min antes de su hora
    adelanto_desv: float = 8.0
    urgencias_por_hora: float = 2.0              # supuesto
    # DECLARADO: punción de 5 a 10 minutos, se toma la media 7,5 para todos los tipos.
    box_media: dict = field(default_factory=lambda: {t: 7.5 for t in TIPOS})
    box_desv: dict = field(default_factory=lambda: {t: 1.5 for t in TIPOS})
    acompanantes: float = 0.5                    # supuesto del informe 2 (sección 4.3)
    umbral_colapso: float = SILLAS * 1.5         # supuesto: 14 sentados y 7 de pie


# ---------------------------------------------------------------- mundo virtual
@dataclass(frozen=True)
class Mundo:
    """Valores verdaderos de los pacientes virtuales. El modelo no los ve."""
    asistencia: dict = field(default_factory=lambda: {
        "Niño (0-14)": 0.87, "Adulto (15-64)": 0.78, "Adulto mayor (65+)": 0.93})
    # Minutos respecto de la hora agendada (negativo = antes). Los mayores llegan muy temprano.
    adelanto: dict = field(default_factory=lambda: {
        "Niño (0-14)": (-4.0, 7.0), "Adulto (15-64)": (-7.0, 9.0), "Adulto mayor (65+)": (-20.0, 11.0)})
    mezcla_grupos: tuple = (0.10, 0.55, 0.35)
    mezcla_tipos: tuple = (0.55, 0.35, 0.10)
    box: dict = field(default_factory=lambda: {
        "Sangre": (7.0, 1.5), "Sangre en ayuno": (8.0, 1.8), "Curva de glucosa": (5.5, 1.0)})
    # Acompañantes medios por grupo y tipo: quien se saca sangre suele venir acompañado
    # (mareo), los niños siempre vienen con alguien.
    acompanantes: dict = field(default_factory=lambda: {
        ("Niño (0-14)", "Sangre"): 1.3, ("Niño (0-14)", "Sangre en ayuno"): 1.4,
        ("Niño (0-14)", "Curva de glucosa"): 1.5,
        ("Adulto (15-64)", "Sangre"): 0.35, ("Adulto (15-64)", "Sangre en ayuno"): 0.6,
        ("Adulto (15-64)", "Curva de glucosa"): 0.8,
        ("Adulto mayor (65+)", "Sangre"): 0.9, ("Adulto mayor (65+)", "Sangre en ayuno"): 1.1,
        ("Adulto mayor (65+)", "Curva de glucosa"): 1.2})
    urgencias_por_hora: float = 2.5
    umbral_colapso: float = 27.0     # el personal siente la sala colapsada sobre ~27 personas
    ruido_colapso: float = 1.5
    # Pacientes agendados por hora (8:00, 9:00, ..., 15:00): peak de 8:00 a 10:00 (DECLARADO).
    agenda_por_hora: tuple = (44, 40, 28, 20, 14, 12, 12, 10)
    prob_falta_personal: float = 0.15   # días con un puesto menos en la mañana


CATEGORIAS = [(g, t) for g in GRUPOS for t in TIPOS]
