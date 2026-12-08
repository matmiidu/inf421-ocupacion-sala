# Prueba de concepto: panel de la sala de toma de muestras

Módulo Integrador de Licenciatura INF-421.

Es un panel para el personal. La ventanilla anota a cada persona que llega y a qué viene. Con eso, el sistema le dice
a qué hora lo van a llamar y a qué hora saldrá. También avisa en palabras qué hacer, por ejemplo: "hará falta 1
persona más en recepción desde las 8:30 y hasta las 9:30" o "entre las 11:00 y las 12:30 bastan 4 puestos". Cada
aviso explica qué significa cada número.

No hay datos reales del laboratorio. Los pacientes son virtuales y el modelo parte con supuestos que va
corrigiendo con cada día registrado.

## Herramientas

Son las comprometidas en el marco metodológico (Tabla 6): Python, SimPy (simulación de eventos discretos), SQLite,
pandas y NumPy, Streamlit con Plotly, SciPy, pytest y Git.

## Cómo se usa

Requiere Python 3.11 o superior.

```bash
pip install -r requirements.txt
python -m poc.preparar        # crea datos/poc.db y precalcula escenarios, verificación, validación y pruebas de rigor (unos 15 minutos)
python -m poc.rigor           # vuelve a correr solo las pruebas de rigor (usa todos los núcleos del computador)
streamlit run app.py          # abre el panel en http://localhost:8501
python -m pytest              # 37 pruebas automatizadas
```

## Páginas

| Página | Para quién | Qué responde | Objetivo |
|---|---|---|---|
| Simulación | Demostración | Lo mismo que Ventanilla, pero con pacientes virtuales y un reloj que avanza solo (5 minutos del día cada 15 segundos; al terminar, el día vuelve a empezar) | OE1 y sugerencias del profesor |
| Ventanilla (uso real) | Personal | Tótem, ventanilla y puestos con personas reales y la hora del computador; filas con quién sigue; a qué hora llaman y sale cada uno; qué hacer ahora. Turno y agenda del día (planilla CSV opcional). Registro aparte de la simulación; al cerrar el día, el modelo aprende de él | OE1 y sugerencias del profesor |
| Plan del día | Jefatura | Cuántas personas hacen falta en recepción y en los puestos en cada franja; mapa de calor; espera por etapa; citas que conviene correr; patrón histórico | OE3 |
| Escenarios | Informe | 81 escenarios con 30 réplicas; contraste de la hipótesis de diagnóstico; sensibilidad; probar un escenario | OE2 y OE4 |
| Verificación | Informe | Las tres pruebas: estado verdadero, condiciones extremas y calidad de datos, y validez aparente | OE5 |
| El modelo que aprende | Informe | Los tres submodelos del profesor (llegadas, despacho y ocupación física), cómo aprenden y su validación con MAE, RMSE y una referencia sin modelo | Sugerencia del profesor |
| Pruebas de rigor | Informe | Cada día de prueba vivido sin y con la herramienta con los mismos pacientes; 10 tipos de día (de un día común a extremos impensables) clasificados como "como lo espera", "a medias" o "fuera de lugar"; detector de imprevistos con modo por defecto; prueba de estrés hasta x2,5 la demanda; frases para el informe | Sugerencia del profesor del 25-11 |
| Cómo funciona | Todos | Qué dijo el profesor y cómo quedó, alineación con el informe 2, qué significa cada número y alcances | |

## Guion para la demostración (unos 6 minutos)

1. **Simulación a las 8:00.** Se deja correr sola o se aprieta "+1 hora". La sala se llena y aparecen los avisos: falta una persona en
   recepción, hay riesgo de colapso y hay pacientes de Oncología o Trasplante esperando con la sala llena.
2. **Llega una urgencia.** En el tótem, "Número de urgencia": queda en la fila de la ventanilla, primero por ser
   urgencia, sin que nadie sepa todavía a qué viene. En la ventanilla, "Llamar número" (si las ventanillas están
   ocupadas, primero "Confirmar" a quien está en ellas). Se anota lo que dice la orden (examen, edad, programa) y
   "Confirmar": pasa a la fila de los puestos y la tarjeta dice a qué hora lo llaman, a qué hora sale y qué decirle.
3. **Aplicar la dotación recomendada** y avanzar 30 minutos: los pacientes virtuales responden al cambio y la
   espera baja.
4. **Ventanilla (uso real).** Anotar a un compañero como paciente real: tótem, ventanilla, confirmar y puesto. Si la
   presentación es fuera del horario (8:00 a 16:30), usar "Probar a otra hora". Al terminar, "Borrar lo de hoy".
5. **Plan del día.** La dotación recomendada para todo el día y dónde sobra personal.
6. **Escenarios y Verificación.** La hipótesis del informe 2 y las tres pruebas de verificación aprobadas.
7. **Imprevisto en vivo.** De vuelta en la Simulación, "Provocar un imprevisto" (accidente o brote) y avanzar el
   reloj: el detector avisa que el día se sale de lo aprendido y ofrece el modo por defecto.
8. **Pruebas de rigor.** Sin y con la herramienta en días comunes, la tabla de tipos de día, el detector y dónde se
   quiebra el modelo en la prueba de estrés.
9. **Cómo funciona.** Cómo se generan los pacientes virtuales y cada sugerencia del profesor, con la hora del audio.

Para repetir la demostración, usar "Reiniciar".

## Cómo calcula

- **Recepción en tres pasos.** El tótem entrega un número correlativo y solo registra la hora y si es urgencia. La
  ventanilla llama al siguiente (urgencias primero, después por llegada), anota a qué viene según la orden y
  confirma. Los puestos llaman al siguiente de su fila: urgencias, después la segunda toma de la curva (tiene hora
  fija), después cada agendado según la hora de su cita (o la de confirmación, si llegó atrasado). Quien llega antes
  de su hora pasa antes solo si hay un puesto libre sin nadie a quien ya le toque. En la ventanilla no se puede
  ordenar por cita: antes de la ventanilla nadie sabe quién tiene hora (el profesor advirtió que no se puede contar
  con que el paciente ingrese sus datos en el tótem; la cita se busca por RUT en la ventanilla). Mientras alguien no pasa por ventanilla, el modelo supone lo más probable:
  la cita pendiente más cercana a su llegada, o un examen de sangre si es urgencia.
- **Motor de colas (SimPy).** La ventanilla y los puestos son dos colas en serie. Cuántas personas atienden en
  cada una cambia por franja, las urgencias pasan primero y la curva de glucosa vuelve a las dos horas.
- **Tiempos de cada paciente.** El sistema parte de lo anotado hasta ahora y de la agenda, y simula el resto del
  día 30 veces. La hora más probable es la mediana de esas simulaciones, y el rango cubre 8 de cada 10.
- **Personas necesarias.** Es la menor cantidad de personas en recepción y en los puestos con la que 9 de cada 10
  pacientes esperan menos que la meta (8 minutos hasta la ventanilla y 7 hasta el puesto, ajustables).
- **Detector de imprevistos.** Cada media hora compara las llegadas de la última hora (con hora y de urgencia) con
  lo que el modelo considera posible para la agenda del día, la duración de las tomas y de la ventanilla con lo
  aprendido, y si a los últimos pacientes los llamaron más de 15 minutos después de lo anunciado. Si ve sobrecarga,
  recomienda el modo por defecto: abrir todo lo disponible y dar la hora más tardía del rango.
- **Dotación que cuida la sala.** Además de la meta de espera, los puestos deben lograr que en 9 de cada 10
  simulaciones la sala no pase el umbral de colapso. Lo descubrió la prueba de rigor: sin esa condición, la
  recomendación ahorraba personal a costa de llenar la sala.
- **El modelo que aprende.** Cada supuesto inicial vale como unos pocos datos, y el registro lo va desplazando día
  a día. Los acompañantes se aprenden de los que anota recepción cuando los ve y del toque "sala llena" (14 sillas).
  Nunca se le pregunta al paciente.

## Alcances

- Los valores del hospital virtual (citas por hora, asistencia, velocidades, acompañantes) son inventados para la
  demostración. Ninguno debe presentarse como dato del laboratorio.
- El hospital virtual usa la misma estructura de colas que el modelo. La prueba muestra que la herramienta calcula
  bien y que el modelo aprende. Que la estructura represente a la sala real se comprueba con el protocolo de
  validación con datos reales (OE5).
- Las recomendaciones son un apoyo: decidir la dotación y las citas es tarea de la jefatura.
