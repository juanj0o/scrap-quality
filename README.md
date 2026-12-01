# Clasificación visual de chatarra para acero de menor huella de carbono

Proyecto de Visión Artificial sobre clasificación de grados de chatarra en DOES. **Primero reproducimos los experimentos I–V del artículo de DOES; después intentamos mejorar sus resultados.** A continuación evaluamos la predicción por foto completa de la pila como una unidad distinta. Una línea independiente explora detección de cobre con SteelDS.

**Estado:** repo inicial con protocolo, estructura y métricas básicas. No contiene datasets, modelos entrenados, seis variantes, mapas de explicación ni resultados medidos. La Tabla 6 del artículo informa **68,09% de accuracy** para su experimento I (PreActResNet18, entrenamiento y test por recortes); es un resultado publicado, no reproducido por este repo. El código del modelo de validación no fue liberado, así que registraremos las decisiones necesarias para reimplementarlo.

## Fuentes

- [DOES, dataset en Zenodo](https://zenodo.org/records/8219163)
- [Artículo de DOES, Scientific Data (2023)](https://www.nature.com/articles/s41597-023-02662-6)
- [Texto completo de DOES y tablas de protocolo](https://pmc.ncbi.nlm.nih.gov/articles/PMC10632433/)
- [SteelDS, artículo en arXiv (2026)](https://arxiv.org/abs/2605.26682)

DOES contiene categorías de grado europeo y una categoría de fondo. La clasificación de ocho grados debe especificar qué se hace con fondo en cada experimento. SteelDS contiene video anotado de chatarra E40 triturada y cobre en cinta; es otra distribución y otra tarea. Detectar cobre visible **no** equivale a estimar su concentración en una colada ni a garantizar la calidad metalúrgica.

## Mapa del repo

```text
data/does-v1/DOES.zip      Dataset original (17,5 GB). Lo baja cada uno; Git lo ignora
manifests/does-v1/         Qué imagen va a train, val o test, y de qué foto sale cada recorte
  tiles.csv                Una fila por recorte
  raw.csv                  Una fila por imagen raw (mitad de foto)
  meta.json                Conteos por split y clase, semilla y controles
links/                     Resultado crudo del vínculo recorte-foto, un CSV por clase y split
scripts/                   Se corren una vez para generar los datos de arriba
  link_all.py              Vincula cada recorte con su foto (template matching)
  make_manifests.py        Arma los manifiestos y la partición a partir de links/
src/scrap_quality/         Código que usa todo el grupo
  train.py                 Entrena un modelo y guarda la corrida en experiments/
  models.py                Arquitecturas disponibles (acá se suman las nuevas)
  data.py                  Lee las imágenes del ZIP según el manifiesto
  evaluation.py            Métricas: accuracy, macro F1, accuracy balanceada, matriz de confusión
  aggregate.py             Predicción por foto completa a partir de los recortes
  audit.py                 Auditoría del ZIP contra la Tabla 4 del artículo
experiments/<run_id>/      Una carpeta por corrida (Git la ignora): config, curvas, métricas, predicciones, pesos
notebooks/                 Notebook principal de resultados para el informe
docs/                      Protocolo, decisiones y guías
  como-entrenar.md         Guía para correr experimentos
  ficha-reproduccion.md    Qué dice y qué no dice el artículo sobre los experimentos I-V
  auditoria-does.md        Resultado de la auditoría del ZIP
  procedencia-recortes.md  Cómo se recuperó de qué foto sale cada recorte
configs/, demo/            Reservados para configuraciones y la demo del póster
tests/                     Pruebas del código compartido
```

## Preparación local

Desde la carpeta del repo:

```bash
cd /Users/juanjo/Desktop/faq/VISION/scrap-quality
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python -m pytest -q
```

Para entrenar y evaluar modelos, seguir [docs/como-entrenar.md](docs/como-entrenar.md). Descargar los datos desde sus fuentes oficiales a `data/` y leer las condiciones de uso de cada versión. No subir imágenes, recortes, videos, pesos, caches ni secretos a Git. Registrar checksums y versión de descarga en cada corrida. El repo todavía no incluye un descargador ni un parser: hay que inspeccionar el archivo real antes de escribirlos.

## Protocolo de datos y evaluación

1. **Inventario:** contar fotos originales, recortes, grados, fondo y grupos disponibles; identificar qué recorte proviene de qué foto. No inferir ese vínculo solo por similitud de nombres sin comprobarlo.
2. **Partición común:** respetar el test oficial de DOES si existe en la versión descargada. Separar entrenamiento y validación por foto original (y por sesión o lote si hay identificador fiable). Todos los recortes de una foto quedan en la misma partición. No entrenar ni elegir hiperparámetros con test.
3. **Manifiesto versionado:** guardar un CSV liviano con `sample_id`, `parent_image_id`, `grade`, `split`, `relative_path` y, cuando exista, `capture_group`. Guardar por separado el manifiesto por foto y el de recortes; documentar procedencia y reglas de generación. Las rutas no deben apuntar a directorios personales absolutos.
4. **Reproducción del artículo:** reconstruir primero sus experimentos I–V con los conjuntos `raw` y de recortes, el test oficial y las condiciones documentadas en la Tabla 5. Contrastar accuracy con la Tabla 6, declarar toda diferencia de implementación y seleccionar checkpoints con validación derivada del entrenamiento. No afirmar reproducción exacta cuando falten detalles del modelo original.
5. **Mejoras por recorte:** después de cerrar I–V, comparar variantes nuevas en el mismo test y unidad. Informar accuracy, macro F1, precisión/recall/F1 y soporte por clase, matriz de confusión y tamaño de test. No comparar cifras si cambian clases, fondo o partición.
6. **Pilas:** producir una predicción por foto original, tanto para modelo de imagen completa como para agregación de recortes. Evaluar a nivel foto. Usar una agregación sencilla antes de modelos más complejos; no contar cada recorte como observación independiente para intervalos de confianza ni comparar directamente con la accuracy publicada por recorte.
7. **Desbalance:** informar distribución por clase en cada split. Tras la reproducción, comparar al menos entrenamiento estándar, pesos por clase y muestreo balanceado o focal loss. Seleccionar con validación. Para mejoras, usar macro F1 como métrica de selección propuesta; acompañarla de accuracy y recall por clase.
8. **Incertidumbre:** calibrar y fijar un umbral de abstención solo en validación. Reportar cobertura, accuracy/macro F1 sobre casos aceptados y tasa de abstención por clase. Una puntuación softmax alta no se interpreta automáticamente como probabilidad calibrada.
9. **Explicabilidad:** ejemplos predefinidos correctos y erróneos por clase. Grad-CAM o LayerCAM para CNN; attention rollout para transformers compatibles. Conservar imagen, predicción, verdad, confianza, capa/método y mapa. Estos mapas son descriptivos; revisar estabilidad y posibles atajos (fondo, iluminación, contenedores).
10. **SteelDS:** definir split por secuencia de video antes de extraer fotogramas, para evitar fuga entre frames vecinos. Medir detección o segmentación de cobre con métricas de la tarea y reportar falsos negativos. No mezclar sus métricas con macro F1 de los ocho grados de DOES.

Para cada comparación, fijar semillas, preprocesamiento, pesos iniciales, versión de librerías, dispositivo, resolución, criterio de checkpoint y presupuesto de entrenamiento. Reportar media y dispersión si se hacen varias semillas. La incertidumbre de una métrica por pila se estima remuestreando fotos/grupos, nunca recortes de la misma foto como observaciones independientes.

## Líneas de trabajo para cuatro integrantes

| Frente | Entrega inicial | Interfaz con los demás |
|---|---|---|
| Datos y evaluación | Ficha del protocolo publicado, auditoría de DOES, manifiestos, splits y métricas | Publica identificadores, clases y particiones congeladas |
| CNNs | Reimplementación de I–V, después variantes acordadas y Grad-CAM/LayerCAM | Exporta predicciones por `sample_id` y configuración completa |
| Transformers e incertidumbre | DINO u otro encoder definido, calibración, abstención y attention rollout | Usa los mismos splits y exporta predicciones comparables |
| Cobre y demo | Auditoría de SteelDS, detección/segmentación, integración visual | Mantiene evaluación separada y consume resultados registrados |

La matriz de **seis variantes** del trabajo de cátedra se cerrará antes de entrenarlas, con comparaciones controladas. Después de reproducir I–V se decidirá cuáles corridas cuentan para esa consigna y cuáles son mejoras nuevas. No se deben presentar como resultados hasta ejecutarlas. El responsable de evaluación congela el test y publica su esquema antes de comparar modelos.

## Formato de una corrida

Crear `experiments/<run_id>/` con `config.yaml`, `metrics.json`, `predictions.csv` y notas de entorno. `predictions.csv` debe tener al menos `sample_id`, `true_label`, `pred_label`, `confidence`, `split`; para pila, `sample_id` identifica la foto. `metrics.json` debe distinguir `unit: tile|pile|object`, conjunto, número de ejemplos y lista de clases. Cada corrida registra commit, dataset/versión/checksum, semilla, arquitectura, origen de pesos, resolución, loss y manejo del desbalance. Solo se publican conclusiones que puedan rastrearse hasta una corrida y su protocolo.

## Qué sigue

La secuencia de investigación y sus criterios de salida están en el [roadmap de experimentos](docs/roadmap-experimentos.md). El [paso a paso de la etapa 0](docs/roadmap-etapa-0.md) cubre la ficha de reproducción y la auditoría de DOES; después se reimplementan I–V. Solo entonces se evalúan mejoras por recorte y la extensión por foto. El plan de la fase inicial del repo está en [docs/superpowers/plans/2026-11-27-repo-inicial.md](docs/superpowers/plans/2026-11-27-repo-inicial.md).

