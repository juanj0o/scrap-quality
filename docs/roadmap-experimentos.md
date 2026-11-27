# Roadmap de experimentos

**Estado:** propuesta de trabajo, sin resultados medidos. Las seis variantes de modelos se congelarán antes de entrenar, una vez auditados los datos y el presupuesto de cómputo.

## Pregunta central

¿Clasificar recortes y agregar sus predicciones mejora la clasificación del grado de una pila frente a clasificar directamente la foto completa?

DOES tendrá dos unidades de evaluación separadas: **recorte** y **foto original de la pila**. El resultado por recorte permitirá una comparación con el artículo solo cuando coincidan clases, fondo, partición y unidad de evaluación. La predicción por foto será el resultado principal del proyecto. SteelDS será una extensión independiente sobre detección o segmentación de cobre visible; sus métricas no se mezclarán con las de DOES.

## Secuencia y criterios de salida

| Etapa | Trabajo | Entregable y condición para avanzar |
| --- | --- | --- |
| 0. Auditoría de DOES | Descargar la versión oficial, registrar checksum/licencia, inspeccionar estructura, clases, fotos, recortes, fondo y metadatos de captura. Verificar el vínculo entre cada recorte y su foto; comprobar si existe test oficial. | Manifiestos por foto y por recorte, tabla de conteos y reglas documentadas. Ningún grupo de una foto puede cruzar particiones. El test queda reservado para la evaluación final. |
| 1. Referencias | Entrenar una referencia sencilla por recorte y otra por foto completa. Obtener una predicción por foto agregando los recortes con una regla simple fijada en validación. | Tres resultados trazables: recorte, foto completa y agregación por foto. Misma partición para las comparaciones por foto. |
| 2. Modelos y desbalance | Cerrar las seis variantes de la cátedra y ejecutar comparaciones controladas. Evaluar al menos entrenamiento estándar, pesos por clase y muestreo balanceado o focal loss. | Tabla de validación con configuración, semillas, macro F1, accuracy, recall y soporte por clase. Elegir finalistas sin consultar test. |
| 3. Resultado por pila | Evaluar los finalistas de foto completa y agregación sobre las mismas fotos de test. | Macro F1, accuracy, matriz de confusión, métricas por clase e intervalos de incertidumbre remuestreando fotos o grupos, nunca recortes individuales. Conclusión explícita sobre la pregunta central. |
| 4. Incertidumbre y errores | Calibrar confianza y fijar un umbral de abstención solo con validación. Revisar ejemplos correctos y erróneos predefinidos por clase y mapas explicativos apropiados para cada arquitectura. | Curvas cobertura–desempeño, abstención por clase y catálogo de errores. Los mapas se describen como evidencia visual descriptiva, no como prueba causal. |
| 5. SteelDS | Auditar secuencias y anotaciones; separar por secuencia antes de extraer fotogramas. Entrenar una referencia de detección o segmentación de cobre visible. | Métricas propias de detección/segmentación, incluidos falsos negativos de cobre, y análisis separado de DOES. |

## Propuesta inicial para las seis variantes de DOES

Esta matriz es **provisional**. Se cerrará después de la etapa 0 y antes de entrenar. T1–T5 usan exactamente los mismos recortes y particiones; las comparaciones indicadas cambian una sola decisión principal. T6 explora otra familia de representación y se informa como comparación de sistemas, no como ablación de una variable.

| ID | Modelo | Inicialización | Desbalance | Comparación que permite |
| --- | --- | --- | --- | --- |
| T1 | CNN propia pequeña | Aleatoria | Estándar | Referencia de capacidad básica. |
| T2 | ResNet18 | Aleatoria | Estándar | Arquitectura frente a T1. |
| T3 | ResNet18 | Preentrenada | Estándar | Efecto del preentrenamiento frente a T2. |
| T4 | ResNet18 | Preentrenada | Pesos por clase | Efecto de ponderar la pérdida frente a T3. |
| T5 | ResNet18 | Preentrenada | Muestreo balanceado | Efecto del muestreo frente a T3 y T4. |
| T6 | Encoder visual tipo DINO congelado y clasificador lineal | Preentrenada | Estándar | Comparación exploratoria de otra familia frente a T3. |

La comparación por pila reutilizará los modelos de recortes seleccionados y añadirá modelos entrenados directamente con fotos completas. No se contará cada combinación de agregación como una nueva variante de las seis. Si la consigna de la cátedra define otra interpretación de «variante», se ajustará esta matriz antes de las corridas.

## Reglas comunes de evaluación

- Declarar la lista exacta de etiquetas y el tratamiento de fondo en cada tarea. Para la pregunta por pila, la salida corresponde a los grados de chatarra, no a un voto independiente por recorte.
- Seleccionar arquitectura, hiperparámetros, checkpoint, calibración y umbrales con validación. Usar test una vez para los finalistas congelados.
- Mantener el mismo preprocesamiento, resolución y presupuesto de entrenamiento cuando se interprete una diferencia como efecto de una sola variable. Registrar las excepciones.
- Informar macro F1 como métrica principal, junto con accuracy, precisión, recall, F1 y soporte por clase; incluir distribución por partición y matriz de confusión.
- Registrar semilla, arquitectura, origen de pesos, versiones, dispositivo, dtype, costo y criterios de parada. Repetir con varias semillas los finalistas si el presupuesto lo permite y reportar dispersión.
- Guardar cada corrida en `experiments/<run_id>/` con configuración, métricas y predicciones por `sample_id`, siguiendo el contrato del [README](../README.md). Las conclusiones del póster deben remitir a corridas verificables.

## Dependencias y prioridades

La auditoría y la partición son el bloqueo inicial de todas las comparaciones. El núcleo mínimo publicable es **etapas 0–3**; incertidumbre y explicabilidad enriquecen su interpretación. SteelDS puede avanzar en paralelo después de definir sus secuencias, pero no debe retrasar el resultado principal de DOES. Ninguna etapa presupone acceso al laboratorio UdeSA: si se usa, se verificará su política y capacidad al iniciar esa sesión.

**Fuentes:** [DOES en Zenodo](https://zenodo.org/records/8219163), [artículo DOES](https://www.nature.com/articles/s41597-023-02662-6), [artículo SteelDS](https://arxiv.org/abs/2605.26682).
