# Etapa 0: auditoría de DOES para reproducir el artículo

**Objetivo:** dejar identificados los datos, las particiones y las decisiones metodológicas necesarias para reimplementar los experimentos I–V de [Schäfer et al. (2023)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10632433/). La etapa termina con una ficha de protocolo, un inventario contrastado con el artículo y manifiestos verificables. El entrenamiento empieza en la etapa 1 del [roadmap general](roadmap-experimentos.md).

**Lugar de trabajo:** Mac local, en `/Users/juanjo/Desktop/faq/VISION/scrap-quality`. `data/` contiene archivos grandes ignorados por Git; los informes y manifiestos livianos se versionan fuera de esa carpeta. Las rutas finales se ajustarán a la estructura observada en el ZIP.

## 0.1. Ficha del protocolo publicado

Leer las secciones *Data Records* y *Technical Validation* del [artículo completo](https://pmc.ncbi.nlm.nih.gov/articles/PMC10632433/), sus Tablas 4–6 y las [utilidades de preparación de los autores](https://github.com/micschaefer/does-utils). Registrar el commit de `does-utils` consultado. Crear una ficha en `docs/` con una fila por experimento I–V: arquitectura, origen de pesos, conjunto de entrenamiento, conjunto de test, tratamiento de BG, épocas, batch size, pesos por clase, selección de checkpoint y métrica publicada. Para cada campo indicar **confirmado por fuente**, **no especificado** o **decisión nuestra**, con enlace o sección que respalda lo confirmado.

**Control:** la ficha distingue el experimento I (recortes → recortes) del modelo `raw` evaluado dos veces (II: `raw` → recortes; III: `raw` → `raw`). El código del modelo de validación no está publicado; las decisiones que falten no se atribuyen a los autores.

## 0.2. Obtener y verificar la versión oficial

Descargar `DOES.zip` desde el [registro oficial de Zenodo](https://zenodo.org/records/8219163) a `data/does-v1/`. Registrar versión 1.0, DOI, fecha de descarga, licencia, tamaño y URL efectiva. Conservar el ZIP original. Comparar su MD5 con el publicado por Zenodo: `6dcaf015ec78b47e58d382bbd57a49e6`. Comprobar espacio disponible antes de extraer; el ZIP publicado ocupa 17,5 GB y el tamaño extraído se determinará al inspeccionarlo.

**Control:** el checksum coincide y el ZIP se puede listar y verificar. Si falla, registrar el error y recuperar una copia íntegra antes de generar inventarios.

## 0.3. Inspeccionar estructura y muestras

Listar las rutas del ZIP antes de escribir un parser. Identificar carpetas de entrenamiento/test, clases, imágenes `raw`, recortes y BG; comprobar nombres, extensiones y archivos auxiliares. Extraer el archivo en `data/does-v1/` y abrir una muestra de cada clase, tipo y partición. Medir dimensiones y detectar archivos ilegibles o rutas duplicadas.

**Control:** un esquema del árbol real y ejemplos documentados permiten asignar a cada archivo una clase, una partición y una unidad (`raw` o recorte) sin depender de suposiciones sobre nombres.

## 0.4. Inventario contra la Tabla 4

Contar por clase, partición y unidad. Contrastar con los totales publicados: **6.020 `raw` y 105.523 recortes de entrenamiento; 176 `raw` y 8.131 recortes de test**. La Tabla 4 informa **1.951 recortes BG en entrenamiento y ninguno en test**. Revisar cualquier diferencia por archivos ocultos, extensiones, clases, particiones o interpretación de las carpetas. Inspeccionar también el tamaño por clase y la presencia de imágenes casi duplicadas entre particiones cuando se pueda identificar su origen.

**Control:** cada total coincide con el artículo o tiene una discrepancia explicada y localizada. El informe conserva los conteos observados, sin alterar archivos para forzar coincidencias.

## 0.5. Verificar procedencia de recortes

Buscar en metadatos, nombres, estructura y `does-utils` una regla que vincule cada recorte con su imagen `raw` y, si existe, con una captura o secuencia más amplia. Probar la regla con casos de varias clases y particiones, incluidos BG y ejemplos de test. Separar vínculos **verificados**, **ambiguos** y **sin evidencia**. No inferir `parent_image_id` solo por parecido de nombres.

**Control:** informar la cobertura y los casos ambiguos de la relación recorte–imagen. La validación agrupada y la futura agregación por foto usarán únicamente relaciones justificadas; cualquier cobertura insuficiente queda como decisión pendiente antes de esas tareas.

## 0.6. Construir manifiestos y validación

Generar un manifiesto de imágenes `raw` y otro de recortes, propuestos en `manifests/does-v1/raw.csv` y `manifests/does-v1/tiles.csv` para que Git pueda versionarlos. Cada fila tendrá `sample_id`, `grade`, `split` y `relative_path`; los recortes tendrán `parent_image_id` cuando esté verificado y `capture_group` si existe evidencia. Guardar aparte el método exacto de generación y la versión/checksum del ZIP. Mantener la partición oficial de test. Definir validación dentro del entrenamiento agrupando por captura o imagen cuando la procedencia lo permita y registrar semilla y distribución por clase.

**Controles automáticos:** IDs y rutas únicos, archivos existentes, etiquetas declaradas, conteos coherentes con el inventario, test oficial intacto y ningún grupo conocido compartido entre entrenamiento y validación. Una relación desconocida se representa como desconocida, no como un identificador fabricado.

## 0.7. Cerrar la ficha de reproducción

Con los datos inspeccionados, fijar por escrito la lista de etiquetas, el tratamiento de BG, el significado de `raw`, el preprocesamiento, las particiones y el criterio de checkpoint que usaremos. Separar las condiciones **iguales al artículo** de las **adaptaciones documentadas**, especialmente la selección mediante validación propia cuando el protocolo original no sea reconstruible. Preparar la tabla vacía que luego comparará nuestras corridas I–V con la Tabla 6; la accuracy del test oficial será la métrica primaria de esa comparación.

**Criterio de salida de la etapa:** ficha completa, ZIP verificado, inventario contrastado, manifiestos y controles aprobados, diferencias de protocolo declaradas. El primer punto de revisión con el equipo será la ficha del artículo junto con el listado del ZIP; se revisará la interpretación antes de generar manifiestos definitivos.
