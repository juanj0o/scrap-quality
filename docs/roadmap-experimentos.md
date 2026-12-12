# Roadmap de experimentos

**Orden acordado:** primero reproducir los experimentos de validación del [artículo DOES](https://pmc.ncbi.nlm.nih.gov/articles/PMC10632433/); después intentar mejorarlos. La clasificación por foto completa y la detección de cobre siguen en el proyecto, pero no sustituyen esa primera meta. **Estado:** el [Experimento I](resultados/experimento-i.md) tiene resultados verificados. La reproducción II–V sigue pendiente. La [receta de ConvNeXt Tiny](convnext-tiny.md) está preparada como variante sobre recortes.

## Preguntas, en orden

1. **Reproducción:** ¿podemos reconstruir las condiciones y los resultados de los experimentos I–V del artículo con la versión oficial de DOES?
2. **Mejora comparable:** sobre el mismo test de recortes, ¿qué cambios mejoran el resultado reproducido y el desempeño de los grados menos frecuentes?
3. **Extensión por foto:** ¿qué desempeño se obtiene al producir una sola predicción por foto, mediante un modelo de imagen completa o agregación de recortes? Esta unidad se evalúa por separado.
4. **Extensión SteelDS:** ¿podemos detectar o segmentar cobre visible en video? Es otra tarea y otra distribución.

## Referencia publicada que debemos reproducir

La [Tabla 5 del artículo](https://pmc.ncbi.nlm.nih.gov/articles/PMC10632433/) define cinco experimentos. Todos usan 50 épocas y batch size 32; I–III usan pesos por clase y IV–V no. El modelo entrenado en imágenes `raw` se evalúa dos veces, en II y III. La Tabla 6 informa accuracy sobre el test correspondiente. Estos números son **del artículo**, no resultados de este repo.

| Experimento | Modelo | Entrenamiento | Test | Accuracy publicada |
| --- | --- | --- | --- | --- |
| I | PreActResNet18, con pesos por clase | recortes | recortes | 68,09% |
| II | PreActResNet18, con pesos por clase | imágenes `raw` | recortes | 28,93% |
| III | mismo modelo de II | imágenes `raw` | imágenes `raw` | 43,18% |
| IV | PreActResNet18, sin pesos por clase | recortes | recortes | 64,57% |
| V | ResNet50 preentrenada, sin pesos por clase | recortes | recortes | 59,20% |

La Tabla 4 declara 6.020 imágenes `raw` y 105.523 recortes de entrenamiento, y 176 imágenes `raw` y 8.131 recortes de test. Hay ocho grados de chatarra y una clase BG: 1.951 recortes BG en entrenamiento y ninguno en test. Debemos comprobar estos conteos contra el ZIP, el mapeo de etiquetas y cómo se usa BG en la salida y la métrica antes de afirmar comparabilidad.

El artículo dice que conservó el mejor checkpoint, pero no especifica todo el protocolo de selección. El [código del modelo de validación no fue publicado](https://pmc.ncbi.nlm.nih.gov/articles/PMC10632433/). Por eso, la meta es una **reimplementación reproducible del protocolo publicado**, con una tabla de coincidencias y diferencias; no una reproducción bit a bit ni un porcentaje garantizado. Si una decisión no está documentada, se fija antes de entrenar y se informa. Para evitar elegir modelos con el test, nuestra selección se hará en validación creada a partir del entrenamiento, agrupada por captura cuando se pueda verificar su procedencia; el test oficial se reserva para la evaluación final. Esa posible diferencia metodológica frente al artículo se documentará.

## Secuencia y criterios de salida

| Etapa | Trabajo | Entregable y condición para avanzar |
| --- | --- | --- |
| 0. Auditoría de fuente y datos | Extraer del artículo y de `does-utils` los detalles publicados; descargar DOES y registrar versión, checksum y licencia. Inspeccionar carpetas, clases, conteos, particiones, resolución, fotos `raw`, recortes y su procedencia. Seguir el [paso a paso de la etapa 0](roadmap-etapa-0.md). | Ficha de protocolo con campos **confirmado / no especificado / decisión nuestra**, inventario contrastado con la Tabla 4 y manifiestos `raw`/recortes. No inventar relaciones entre archivos. |
| 1. Reproducción I | Reimplementar PreActResNet18 y entrenarlo sobre recortes con pesos por clase, 50 épocas y batch size 32. Fijar en validación las decisiones no publicadas. | Corrida verificable con accuracy y matriz de confusión del test oficial de recortes; comparación con 68,09% y diferencias de protocolo explícitas. |
| 2. Reproducción II–V | Entrenar el modelo `raw` para II/III; repetir recortes sin pesos para IV y con ResNet50 preentrenada para V. Mantener las condiciones de la Tabla 5 que se puedan reconstruir. | Tabla propia I–V, con accuracy y métricas por clase sobre la misma unidad y test de cada experimento publicado. Analizar divergencias antes de proponer mejoras. |
| 3. Mejoras sobre recortes | Tras cerrar la reproducción, fijar las variantes nuevas de la cátedra y comprobar si las corridas I–V cuentan para el requisito de seis variantes. Cambiar una decisión principal por comparación: arquitectura, preentrenamiento, desbalance u otra hipótesis justificada. | Comparaciones sobre el test oficial de recortes contra nuestra reproducción, con macro F1, accuracy y recall por clase. Separar las corridas de reproducción de las variantes nuevas. |
| 4. Predicción por foto | Comparar modelo entrenado con imágenes `raw` y agregación de recortes en las mismas fotos. Verificar la relación recorte–foto antes de agregar. | Una predicción por foto, métricas e incertidumbre a nivel foto/grupo; nunca comparar directamente su accuracy con el 68,09% por recorte. |
| 5. Incertidumbre y errores | Calibrar y fijar abstención en validación; revisar errores y mapas explicativos en ejemplos predefinidos. | Cobertura–desempeño, abstención por clase y catálogo de errores. Los mapas son descriptivos. |
| 6. SteelDS | Auditar anotaciones y separar secuencias antes de extraer fotogramas; entrenar una referencia de detección o segmentación de cobre visible. | Métricas propias de detección/segmentación, incluidos falsos negativos; análisis separado de DOES. |

## Corridas pendientes

El inventario del repositorio confirma resultados y mapas para el Experimento I. Para los siguientes experimentos aún faltan resultados verificables:

| Trabajo | Qué falta |
| --- | --- |
| II y III | Entrenar una sola PreActResNet18 con imágenes `raw` y pesos por clase. Ya existe el manifiesto `raw`. Falta adaptar el flujo para evaluar ese mismo checkpoint sobre el test de recortes (II) y el test `raw` (III) y registrar cada unidad. |
| IV | Entrenar PreActResNet18 por recorte sin pesos por clase. Es el control directo del Experimento I. |
| V | Entrenar ResNet50 con pesos iniciales de ImageNet por recorte y sin pesos por clase. |
| Variantes por recorte | ConvNeXt Tiny, focal loss, aumentación dirigida a E40 y E5H, la misma aumentación con sobremuestreo, y las corridas de CNN de texturas y ResNet18 con transferencia que se elijan para la matriz del TP. |

La predicción por foto, calibración y abstención, y SteelDS siguen como etapas posteriores. Las corridas o análisis hechos fuera del repositorio pueden incorporarse al inventario cuando se publiquen sus artefactos.

## Reglas de comparación

- La **accuracy del test oficial** es la métrica primaria para contrastar con la Tabla 6. Macro F1, precisión, recall, F1, soporte por clase y matriz de confusión son análisis complementarios; el artículo no publica todos ellos como puntuaciones globales.
- Declarar para cada corrida las etiquetas, la clase BG, unidad (`tile` o `raw`/foto), partición, número de ejemplos, resolución, preprocesamiento, arquitectura, origen de pesos, loss, pesos por clase, semilla, entorno, dispositivo, dtype y criterio de checkpoint.
- Conservar separadas una corrida **fiel a lo publicado** y una **adaptación metodológica** cuando falte información o cambiemos la selección de checkpoints. No atribuir una diferencia de accuracy a una sola causa si cambiaron varias condiciones.
- Guardar configuración, métricas y predicciones por `sample_id` en `experiments/<run_id>/`, según el [README](../README.md). Las conclusiones del póster deben remitir a corridas verificables.
- Para la extensión por foto, todos los recortes de una misma captura deben permanecer en la misma partición. La incertidumbre por foto se estima remuestreando fotos o grupos, no recortes de la misma foto como observaciones independientes.

## Dependencias y prioridades

El primer hito es la **ficha de reproducción** y la auditoría del ZIP. Los experimentos I–V preceden cualquier afirmación de mejora. Las etapas por foto y SteelDS pueden prepararse sin interferir con esa evaluación, pero sus resultados no se mezclan con la referencia publicada. Si se usa el laboratorio UdeSA, se verificará su política y capacidad al iniciar esa sesión.

**Fuentes:** [artículo DOES, texto completo](https://pmc.ncbi.nlm.nih.gov/articles/PMC10632433/), [DOES en Zenodo](https://zenodo.org/records/8219163), [utilidades publicadas por los autores](https://github.com/micschaefer/does-utils), [artículo SteelDS](https://arxiv.org/abs/2605.26682).
