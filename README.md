# Prueba de concepto: ocupación de la sala de toma de muestras

Módulo Integrador de Licenciatura INF-421. Pronostica cuántas personas habrá en la sala de espera del
laboratorio minuto a minuto, avisa antes de que colapse y propone qué citas correr para evitarlo.

Sigue la retroalimentación del profesor sobre la presentación del informe 2 (28-10-2026) y la del
informe completo (18-11-2026). Las dos transcripciones están en la carpeta `unidad 3`.

- Definir de forma tajante qué entra y qué sale del modelo.
- Separar el modelo general en submodelos más abordables: qué tan rápido se despacha a los pacientes,
  cuánto espacio ocupan en la sala y cuántos de los agendados llegan y a qué hora.
- No pedirle datos al paciente: usar lo que el hospital ya registra.
- Reentrenar el modelo con lo que el personal va marcando ("la sala estaba colapsada").

Todos los datos son de pacientes virtuales. No hay datos de pacientes reales.

## Cómo se usa

Requiere Python 3.11 o superior.

```bash
pip install -r requirements.txt
python -m poc.preparar        # crea datos/poc.db y corre la validación (1 a 2 minutos)
streamlit run app.py          # abre la web en http://localhost:8501
python -m pytest              # pruebas automatizadas
```

Si `datos/poc.db` no existe, la web la crea sola, aunque sin la validación. Para tenerla, corre antes
`python -m poc.preparar`.

## Estructura

| Archivo | Qué hace |
|---|---|
| `poc/config.py` | Valores declarados por el servicio, supuestos iniciales del modelo y valores verdaderos del hospital virtual |
| `poc/des.py` | Motor de colas (la cañería): ventanilla y puestos, con la curva de glucosa que vuelve a las 2 horas |
| `poc/mundo.py` | Hospital virtual: agenda, registro, conteos rápidos y marcas del personal |
| `poc/submodelos.py` | Los tres submodelos: llegadas, despacho y ocupación física, con su reentrenamiento |
| `poc/pronostico.py` | Modelo general: junta los submodelos y simula el día cientos de veces |
| `poc/recomendacion.py` | Propone qué citas correr si alguna franja tiene colapso probable |
| `poc/vivo.py` | Registro en vivo de un día de demostración |
| `poc/validacion.py` | Contraste de la hipótesis con días que el modelo no vio |
| `poc/db.py` | Base SQLite |
| `app.py` | Panel web (Streamlit y Plotly) |

## Los tres submodelos

| Submodelo | Entradas | Salidas |
|---|---|---|
| 1. Llegadas | Agenda (hora, grupo etario, tipo de examen) e historial de llegadas | Probabilidad de que llegue cada paciente, a qué hora respecto de su cita, urgencias por franja |
| 2. Despacho | Hora de llamado y término de cada toma, tipo de examen, dotación del turno | Minutos en el puesto por tipo de examen, capacidad de despacho por franja, espera esperada |
| 3. Ocupación física | Pacientes presentes por grupo y tipo, conteos rápidos, marcas de sala colapsada | Acompañantes por grupo y tipo, personas en la sala, umbral y probabilidad de colapso |

El modelo general junta los tres. Los pacientes entran según el submodelo de llegadas y salen por los
puestos según el de despacho. Lo que se acumula entre la entrada y la salida es la sala de espera, y el
submodelo de ocupación física convierte esos pacientes en personas.

**Decisión de diseño:** el registro no guarda acompañantes. Ningún sistema del hospital los conoce, y
preguntarle al paciente es justo lo que el profesor desaconsejó. Se estiman con unos seis conteos rápidos
al día. Un sensor de ocupación volumétrica en la sala reemplazaría esos conteos.

## Guion para la demostración

1. **Entradas y salidas.** Muestra el modelo separado en tres submodelos y de dónde sale cada dato.
2. **Pronóstico del día.** Elige el lunes 23-11 (día cargado, con un puesto menos en la mañana). El modelo
   marca colapso probable en el peak. Activa "Mostrar lo que pasó en el mundo virtual" para comparar, y
   usa "Proponer citas a correr".
3. **Recepción en vivo.** En el mismo día, pulsa "Avanzar 1 hora". A las 9:00 aparece la alerta con la
   franja que va a colapsar y las citas que todavía se pueden correr. Abre "Registrar a mano" para
   mostrar que cada evento es un clic o lo captura un sistema que ya existe.
4. **Aprendizaje del modelo.** Cada supuesto inicial frente a lo aprendido y frente a la verdad del
   hospital virtual. "Cerrar el día" y "Reentrenar" suman ese día al entrenamiento.
5. **Validación de la hipótesis.** Resultados con 10 días que el modelo no vio.

Para repetir la demostración, usa "Reiniciar el día" en Recepción en vivo.

## Resultados de la validación

Se entrenó con 30 días y se probó con otros 10 que el modelo no vio:

| Momento | Error medio con los supuestos iniciales | Error medio reentrenado |
|---|---|---|
| Antes del día (todo el día) | 3,5 personas | 2,5 personas |
| A las 8:30 (hora siguiente) | 6,2 personas | 4,4 personas |
| A las 9:00 (hora siguiente) | 7,7 personas | 4,1 personas |

A las 9:00, de 12 franjas que colapsaron en la hora siguiente, 10 tenían aviso de riesgo y 6 aparecían
como colapso probable. Lo real quedó dentro del rango esperable del 80% el 88% del tiempo.

## Alcances

- El hospital virtual usa la misma estructura de colas que el modelo. Por eso la validación demuestra que
  el modelo aprende bien sus parámetros, pero no que la estructura represente bien la sala real. Eso se
  comprueba con el registro del hospital, que tiene el mismo formato.
- Con la agenda calibrada, la espera media del hospital virtual es de unos 5 minutos; el servicio declaró 8.
  Subirla a 8 exigía una sala mucho más llena de lo creíble para 14 sillas.
- Correr citas no alcanza en los días muy cargados. El panel lo dice, y ahí lo que corresponde es reforzar
  la dotación o bajar los cupos de agenda.
