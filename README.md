# Prueba de concepto: panel de la sala de toma de muestras

Módulo Integrador de Licenciatura INF-421.

Es un panel para el personal. Recepción anota a cada persona que llega y a qué viene. Con eso, el sistema le dice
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
python -m poc.preparar        # crea datos/poc.db y precalcula escenarios, verificación y validación (unos 4 minutos)
streamlit run app.py          # abre el panel en http://localhost:8501
python -m pytest              # 29 pruebas automatizadas
```

## Páginas

| Página | Para quién | Qué responde | Objetivo |
|---|---|---|---|
| Recepción | Personal | Tótem, ventanilla y puestos; filas con quién sigue; a qué hora llaman y sale cada uno; cuándo se libera cada puesto; qué hacer ahora | OE1 y sugerencias del profesor |
| Plan del día | Jefatura | Cuántas personas hacen falta en recepción y en los puestos en cada franja; mapa de calor; espera por etapa; citas que conviene correr; patrón histórico | OE3 |
| Escenarios | Informe | 81 escenarios con 30 réplicas; contraste de la hipótesis de diagnóstico; sensibilidad; probar un escenario | OE2 y OE4 |
| Verificación | Informe | Las cinco pruebas: estado verdadero, ley de Little, Erlang C, condiciones extremas y validez aparente | OE5 |
| El modelo que aprende | Informe | Los tres submodelos del profesor (llegadas, despacho y ocupación física), cómo aprenden y su validación | Sugerencia del profesor |
| Cómo funciona | Todos | Qué dijo el profesor y cómo quedó, alineación con el informe 2, qué significa cada número y alcances | |

## Guion para la demostración (unos 6 minutos)

1. **Recepción a las 8:00.** Botón "+1 hora". La sala se llena y aparecen los avisos: falta una persona en
   recepción, hay riesgo de colapso y hay pacientes de Oncología o Trasplante esperando con la sala llena.
2. **Llega una urgencia.** En el tótem, "Número de urgencia": queda en la fila de la ventanilla, primero por ser
   urgencia, sin que nadie sepa todavía a qué viene. En la ventanilla, "Llamar número" (si las ventanillas están
   ocupadas, primero "Confirmar" a quien está en ellas). Se anota lo que dice la orden (examen, edad, programa) y
   "Confirmar": pasa a la fila de los puestos y la tarjeta dice a qué hora lo llaman, a qué hora sale y qué decirle.
3. **Aplicar la dotación recomendada** y avanzar 30 minutos: los pacientes virtuales responden al cambio y la
   espera baja.
4. **Plan del día.** La dotación recomendada para todo el día y dónde sobra personal.
5. **Escenarios y Verificación.** La hipótesis del informe 2 y las cinco pruebas aprobadas.
6. **Cómo funciona.** Cada sugerencia del profesor, con la hora del audio, y dónde quedó en el panel.

Para repetir la demostración, usar "Reiniciar".

## Cómo calcula

- **Recepción en tres pasos.** El tótem entrega un número correlativo y solo registra la hora y si es urgencia. La
  ventanilla llama al siguiente (urgencias primero, después por llegada), anota a qué viene según la orden y
  confirma. Los puestos llaman al siguiente de su fila: urgencias, después la segunda toma de la curva (tiene hora
  fija), después por orden de confirmación. Mientras alguien no pasa por ventanilla, el modelo supone lo más probable:
  la cita pendiente más cercana a su llegada, o un examen de sangre si es urgencia.
- **Motor de colas (SimPy).** La ventanilla y los puestos son dos colas en serie. Cuántas personas atienden en
  cada una cambia por franja, las urgencias pasan primero y la curva de glucosa vuelve a las dos horas.
- **Tiempos de cada paciente.** El sistema parte de lo anotado hasta ahora y de la agenda, y simula el resto del
  día 30 veces. La hora más probable es la mediana de esas simulaciones, y el rango cubre 8 de cada 10.
- **Personas necesarias.** Es la menor cantidad de personas en recepción y en los puestos con la que 9 de cada 10
  pacientes esperan menos que la meta (8 minutos hasta la ventanilla y 7 hasta el puesto, ajustables).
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
