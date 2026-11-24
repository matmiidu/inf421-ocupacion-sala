# Prueba de concepto: tiempos de atención en la sala de toma de muestras

Módulo Integrador de Licenciatura INF-421. Estima los tiempos de cada paciente, agendado o de urgencia: a qué
hora lo llamarán y cuánto esperará. Le dice al personal cuándo se libera cada puesto y cuántos pacientes alcanza a
atender en 30 o 60 minutos. Además pronostica cuánta gente habrá en la sala de espera y avisa antes de que colapse.
También compara qué recurso conviene usar: abrir otra ventanilla, habilitar un puesto o correr citas.

No hay datos reales del laboratorio. Por eso el modelo **parte con supuestos** (lo declarado por el servicio y lo
supuesto en el informe 2) y **se calibra solo** con cada día que se registra. Todos los pacientes de la prueba
son virtuales.

## De dónde salen las ideas

De la retroalimentación del profesor (transcripciones en la carpeta `unidad 3`):

| Lo que dijo | Dónde está |
|---|---|
| Definir de forma tajante entradas y salidas (28-10) | Página "Supuestos, entradas y salidas" y cada submodelo en `poc/submodelos.py` |
| Separar el modelo en submodelos: despacho, ocupación física y llegadas (28-10) | Los tres submodelos |
| Despacho según tipo de examen, personal del turno y tiempo de cada especialista (28-10) | Submodelo 2: minutos por examen y velocidad de cada tecnólogo |
| Acompañantes según tipo de examen y edad, sin preguntarle al paciente (28-10) | Submodelo 3 |
| Cuántos agendados llegan y a qué hora, porque unos llegan antes (28-10) | Submodelo 1 |
| Usar datos físicos medibles: sillas, cantidad crítica que percibe el personal (28-10) | "Sala llena" = 14 sillas; "colapsada" = umbral que se calibra |
| La cañería: flujo de entrada, bloqueo, estanque (28-10) | `poc/des.py` y `poc/pronostico.py` |
| Correr horas para reaccionar antes del colapso (28-10) | `poc/recomendacion.py` |
| Comprobar la hipótesis modelando cada elemento (28-10) | Validación por submodelo |
| Modelo estadístico que se reentrena con lo que marca el personal (18-11) | Calibración con el toque "normal / llena / colapsada" |
| Sensores de ocupación volumétrica si hay recursos (18-11) | Entrada opcional "conteos o sensor" |
| Prueba de concepto para la exposición final (18-11) | Este panel |

## Cómo se usa

Requiere Python 3.11 o superior.

```bash
pip install -r requirements.txt
python -m poc.preparar        # crea datos/poc.db, valida y calcula la calibración (unos 3 minutos)
streamlit run app.py          # abre la web en http://localhost:8501
python -m pytest              # pruebas automatizadas (16)
```

## Estructura

| Archivo | Qué hace |
|---|---|
| `poc/config.py` | Valores declarados, supuestos iniciales con su peso, verdad del hospital virtual y ficha de cada parámetro |
| `poc/des.py` | Motor de colas: ventanilla y puestos, velocidad de cada tecnólogo, curva de glucosa que vuelve a las 2 horas |
| `poc/mundo.py` | Hospital virtual: agenda, turnos, registro, marcas del personal y conteos opcionales |
| `poc/submodelos.py` | Llegadas, despacho y ocupación física, con su calibración |
| `poc/pronostico.py` | Modelo general: tiempos de cada paciente, puestos, atenciones por plazo, personas en la sala |
| `poc/recomendacion.py` | Compara acciones: ventanilla, puesto o correr citas (máximo 10) |
| `poc/validacion.py` | Validación por submodelo, del modelo completo y calibración en el tiempo |
| `poc/vivo.py` | Registro en vivo de un día de demostración |
| `poc/db.py`, `poc/preparar.py` | Base SQLite y preparación |
| `app.py` | Panel web (Streamlit y Plotly) |

## El registro: sin preguntarle nada al paciente

| Evento | Lo captura |
|---|---|
| Llegada | El tótem que entrega el número |
| Llamado a ventanilla y confirmación | La pantalla de números y admisión |
| Llamado al puesto, puesto y tecnólogo | El sistema de llamado por pantalla y altavoz |
| Término de cada toma | La tecnóloga al cerrar la atención |
| Estado de la sala | Un toque por media hora del personal: normal, llena (sin sillas libres) o colapsada |
| Conteo de personas (opcional) | Un conteo rápido o un sensor de ocupación |

La clave para aprender los acompañantes sin preguntarlos es que "llena" significa 14 sillas ocupadas, un número
físico conocido. Con eso el modelo deduce cuántas personas trae cada paciente según su edad y su examen.

## Guion para la demostración

1. **Supuestos, entradas y salidas.** El modelo separado en tres submodelos, de dónde sale cada valor y los
   objetivos específicos sugeridos.
2. **Calibración en el tiempo.** Con el control de la barra lateral en 0 días, el modelo solo tiene supuestos.
   Al subirlo, cada parámetro se acerca a la verdad del hospital virtual.
3. **Planificación del día.** Lunes 23-11: pacientes del día, franja pico, dónde se forma la espera, tiempos de
   cada cita y "Comparar acciones".
4. **Para el personal (en vivo).** "Avanzar 1 hora": cuándo se libera cada puesto, cuánto esperaría quien llega
   ahora (agendado o urgencia), cuántos se atienden en 30 y 60 minutos y a qué hora llamarán a cada paciente.
5. **Validación.** Cada submodelo por separado y el modelo completo, con días que el modelo no vio.

Para repetir la demostración, usa "Reiniciar el día".

## Resultados de la validación

Se calibró con 30 días y se probó con otros 10 que el modelo no vio:

| Medida | Solo supuestos | Calibrado |
|---|---|---|
| Error en la hora de llamado de cada paciente, a las 9:00 | 12,2 min | 7,0 min |
| Atenciones de los próximos 30 y 60 min dentro del rango | 40 % | 80 % |
| Error por atención en ventanilla | 1,08 min | 0,53 min |
| Error por toma en el puesto | 1,46 min | 1,20 min |
| Error en acompañantes por paciente | 0,38 | 0,13 |
| Error en personas en la sala, antes del día | 2,9 | 2,4 |

## Alcances

- El hospital virtual usa la misma estructura de colas que el modelo: la validación demuestra que el modelo se
  calibra bien solo, no que la estructura represente a la sala real. Eso se comprueba con el registro del
  hospital, que tiene el mismo formato.
- El total de pacientes del día no se puede acertar mejor que unos ±5: quién falta y cuántas urgencias llegan es azar.
- Los valores del hospital virtual (agenda por hora, asistencia, velocidades, acompañantes) son inventados para
  la demostración. Ninguno debe presentarse como dato del laboratorio.
