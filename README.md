# Clasificación visual de chatarra para acero de menor huella de carbono

Proyecto de Visión Artificial para estudiar si una foto permite clasificar el grado de chatarra de DOES. Trabajamos en **dos líneas paralelas**: predicción por recorte, comparable con el protocolo publicado cuando se reproduzcan sus condiciones, y predicción por foto completa de la pila, que responde a una unidad de decisión más cercana al uso. Una tercera línea, independiente, explora detección de cobre con SteelDS.

**Estado:** repo inicial con protocolo, estructura y métricas básicas. No contiene datasets, modelos entrenados, seis variantes, mapas de explicación ni resultados medidos. El número de accuracy mencionado en la propuesta no es un resultado de este repo y debe verificarse contra la tabla y el protocolo exactos del artículo antes de usarlo como referencia.

## Fuentes

- [DOES, dataset en Zenodo](https://zenodo.org/records/8219163)
- [Artículo de DOES, Scientific Data (2023)](https://www.nature.com/articles/s41597-023-02662-6)
- [SteelDS, artículo en arXiv (2026)](https://arxiv.org/abs/2605.26682)

DOES contiene categorías de grado europeo y una categoría de fondo. La clasificación de ocho grados debe especificar qué se hace con fondo en cada experimento. SteelDS contiene video anotado de chatarra E40 triturada y cobre en cinta; es otra distribución y otra tarea. Detectar cobre visible **no** equivale a estimar su concentración en una colada ni a garantizar la calidad metalúrgica.

## Mapa del repo

```text
data/                  Datos locales ignorados por Git
src/scrap_quality/     Contratos y utilidades compartidas
configs/tiles/         Experimentos por recorte
configs/piles/         Experimentos por foto completa
configs/copper/        Extensión SteelDS
experiments/           Corridas locales ignoradas por Git
demo/                  Futuro prototipo para el póster
docs/                  Diseño, protocolo y decisiones versionadas
tests/                 Pruebas del código compartido
```

## Preparación local

Desde la carpeta del repo:

```bash
cd /Users/juanjo/Desktop/faq/VISION/scrap-quality
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python -m pytest -q
```

Descargar los datos desde sus fuentes oficiales a `data/` y leer las condiciones de uso de cada versión. No subir imágenes, recortes, videos, pesos, caches ni secretos a Git. Registrar checksums y versión de descarga en cada corrida. El repo todavía no incluye un descargador ni un parser: hay que inspeccionar el archivo real antes de escribirlos.

## Protocolo de datos y evaluación

1. **Inventario:** contar fotos originales, recortes, grados, fondo y grupos disponibles; identificar qué recorte proviene de qué foto. No inferir ese vínculo solo por similitud de nombres sin comprobarlo.
2. **Partición común:** respetar el test oficial de DOES si existe en la versión descargada. Separar entrenamiento y validación por foto original (y por sesión o lote si hay identificador fiable). Todos los recortes de una foto quedan en la misma partición. No entrenar ni elegir hiperparámetros con test.
3. **Manifiesto versionado:** guardar un CSV liviano con `sample_id`, `parent_image_id`, `grade`, `split`, `relative_path` y, cuando exista, `capture_group`. Guardar por separado el manifiesto por foto y el de recortes; documentar procedencia y reglas de generación. Las rutas no deben apuntar a directorios personales absolutos.
4. **Recortes:** entrenar y evaluar sobre recortes. Informar accuracy, macro F1, precisión/recall/F1 y soporte por clase, matriz de confusión y tamaño de test. Comparar con el artículo solo si coinciden clases, fondo, test y unidad de evaluación; de otro modo describirlo como referencia contextual.
5. **Pilas:** producir una predicción por foto original, tanto para modelo de imagen completa como para agregación de recortes. Evaluar a nivel foto. Usar un baseline sencillo de agregación antes de modelos más complejos; no contar cada recorte como voto estadísticamente independiente para intervalos de confianza.
6. **Desbalance:** informar distribución por clase en cada split. Comparar al menos entrenamiento estándar, pesos por clase y muestreo balanceado o focal loss. Seleccionar con validación. La métrica de selección propuesta es macro F1; acompañarla de accuracy y recall por clase.
7. **Incertidumbre:** calibrar y fijar un umbral de abstención solo en validación. Reportar cobertura, accuracy/macro F1 sobre casos aceptados y tasa de abstención por clase. Una puntuación softmax alta no se interpreta automáticamente como probabilidad calibrada.
8. **Explicabilidad:** ejemplos predefinidos correctos y erróneos por clase. Grad-CAM o LayerCAM para CNN; attention rollout para transformers compatibles. Conservar imagen, predicción, verdad, confianza, capa/método y mapa. Estos mapas son descriptivos; revisar estabilidad y posibles atajos (fondo, iluminación, contenedores).
9. **SteelDS:** definir split por secuencia de video antes de extraer fotogramas, para evitar fuga entre frames vecinos. Medir detección o segmentación de cobre con métricas de la tarea y reportar falsos negativos. No mezclar sus métricas con macro F1 de los ocho grados de DOES.

Para cada comparación, fijar semillas, preprocesamiento, pesos iniciales, versión de librerías, dispositivo, resolución, criterio de checkpoint y presupuesto de entrenamiento. Reportar media y dispersión si se hacen varias semillas. La incertidumbre de una métrica por pila se estima remuestreando fotos/grupos, nunca recortes de la misma foto como observaciones independientes.

## Líneas de trabajo para cuatro integrantes

| Frente | Entrega inicial | Interfaz con los demás |
|---|---|---|
| Datos y evaluación | Auditoría de DOES, manifiestos, splits, métricas y baseline de pila | Publica identificadores, clases y particiones congeladas |
| CNNs | CNN propia, transfer learning, variantes acordadas y Grad-CAM/LayerCAM | Exporta predicciones por `sample_id` y configuración completa |
| Transformers e incertidumbre | DINO u otro encoder definido, calibración, abstención y attention rollout | Usa los mismos splits y exporta predicciones comparables |
| Cobre y demo | Auditoría de SteelDS, detección/segmentación, integración visual | Mantiene evaluación separada y consume resultados registrados |

Las **seis variantes** del trabajo de cátedra se enumerarán antes de entrenar, con un cambio controlado por variante. No se deben presentar como seis resultados hasta ejecutarlas. El responsable de evaluación congela el test y publica su esquema antes de comparar modelos.

## Formato de una corrida

Crear `experiments/<run_id>/` con `config.yaml`, `metrics.json`, `predictions.csv` y notas de entorno. `predictions.csv` debe tener al menos `sample_id`, `true_label`, `pred_label`, `confidence`, `split`; para pila, `sample_id` identifica la foto. `metrics.json` debe distinguir `unit: tile|pile|object`, conjunto, número de ejemplos y lista de clases. Cada corrida registra commit, dataset/versión/checksum, semilla, arquitectura, origen de pesos, resolución, loss y manejo del desbalance. Solo se publican conclusiones que puedan rastrearse hasta una corrida y su protocolo.

## Qué sigue

La secuencia de investigación y sus criterios de salida están en el [roadmap de experimentos](docs/roadmap-experimentos.md). La primera tarea técnica es descargar e inspeccionar DOES, confirmar sus nombres y particiones reales, y construir los manifiestos sin fuga. Después se implementan los baselines de recorte y pila. El plan de la fase inicial del repo está en [docs/superpowers/plans/2026-11-27-repo-inicial.md](docs/superpowers/plans/2026-11-27-repo-inicial.md).

