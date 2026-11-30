# Ficha de reproducción: experimentos I–V de DOES

Paso 0.1 de la [etapa 0](roadmap-etapa-0.md). Resume lo que el artículo y el código publicado permiten reconstruir de los experimentos de validación de [Schäfer, Faltings y Glaser (2023)](https://doi.org/10.1038/s41597-023-02662-6).

**Fuentes consultadas (2026-11-29):**

- Texto completo del artículo, versión XML de Europe PMC (`PMC10632433`), licencia CC BY 4.0.
- [`micschaefer/does-utils`](https://github.com/micschaefer/does-utils), commit `5d6ecc48a41d2ffd5cf45197806f7b69a6e38d59` (2023-07-23).
- Metadatos de [Zenodo 8219163](https://zenodo.org/records/8219163): versión 1.0, DOI `10.5281/zenodo.8219163`, licencia CC BY 4.0, `DOES.zip` de 17.480.359.463 bytes, MD5 `6dcaf015ec78b47e58d382bbd57a49e6`.

**Estados:** **confirmado** (con la sección que lo respalda), **no especificado** (el artículo no lo dice) o **decisión nuestra** (pendiente de fijar, o fijada por el equipo). Según *Code availability*, el código del modelo de validación pertenece a Saarstahl AG y no se publicó.

## Clases

Ocho grados europeos más fondo (Tabla 1): E1, E2, E3, E5H, E6, E8, E40, EHRB y BG.

| Clase | Descripción (Tabla 1) | `raw` train | Recortes train | `raw` test | Recortes test |
| --- | --- | ---: | ---: | ---: | ---: |
| BG | Fondo | 0 | 1.951 | 0 | 0 |
| E1 | Chatarra vieja fina, espesor < 6 mm | 1.026 | 18.236 | 36 | 1.628 |
| E2 | Chatarra nueva gruesa, espesor ≥ 3 mm | 232 | 10.175 | 14 | 642 |
| E3 | Chatarra vieja gruesa, espesor ≥ 6 mm | 1.358 | 21.254 | 38 | 1.833 |
| E5H | Virutas homogéneas de acero al carbono | 16 | 856 | 14 | 717 |
| E6 | Chatarra nueva fina, compactada o enfardada | 1.170 | 8.841 | 26 | 1.069 |
| E8 | Chatarra nueva fina, espesor < 3 mm | 1.466 | 39.496 | 20 | 927 |
| E40 | Chatarra triturada | 6 | 317 | 14 | 680 |
| EHRB | Barras y redondos de construcción | 746 | 4.397 | 14 | 635 |
| **Total** | | **6.020** | **105.523** | **176** | **8.131** |

Conteos de la Tabla 4. E40 y E5H tienen apenas 6 y 16 imágenes `raw` en entrenamiento, pero en test son una porción grande: 680 y 717 recortes, cerca del 17% del total.

## Generación de los datos

| Aspecto | Qué dice la fuente | Estado |
| --- | --- | --- |
| Origen | Chatarrerías de Dillinger y Saarstahl, más depósitos locales de transbordo, durante varios meses (*Methods, Dataset*). | confirmado |
| Cámaras | Celulares de 4032×3024, 4624×3468 y 4000×3000 px, y un dron con video Full HD a 30 fps (*Methods, Dataset*). | confirmado |
| Frames de dron | Se extraen 5 frames por segundo y se borran a mano los casi duplicados (*Extracting frames from the videos*; `framescrapper.py`). | confirmado |
| `raw` | Cada foto 4:3 o 16:9 se parte en dos cuadrados del lado menor, izquierdo y derecho y con algo de solapamiento, que se redimensionan a 256×256 (*Sorting out backgrounds…*; `image_crop.py` genera los sufijos `_l` y `_r`, `resizer.py` redimensiona con LANCZOS). | confirmado |
| Unidad que cuenta la Tabla 4 | No dice si un `raw` es la foto original o cada mitad cuadrada. | no especificado: verificar en el ZIP |
| Recortes | Cuadrados de 720 px de lado, elegidos con expertos (Tabla 2). Luego se redimensionan a 256×256. | confirmado |
| Desplazamiento entre recortes | El artículo calcula **339 px de solapamiento** (Tabla 3). En cambio, `tilecrop.py` usa `step = 339` como **paso**, lo que da 381 px de solapamiento y queda fuera del rango [240, 360] que declara el artículo. | discrepancia: verificar contando recortes por foto |
| ¿Recortes desde la foto original o desde las mitades? | `tilecrop.py` lee `<clase>/raw` y recorta en 720 px, cosa que solo tiene sentido a resolución completa. | no especificado |
| Borde | `range(0, alto - 720, 339)` deja afuera la última posición posible. | confirmado en el código |
| Nombre de los recortes | `tilecrop.py` guarda `<nombre_raw>_<índice>.jpg`. Hay que comprobarlo en el ZIP y tener en cuenta que `renamedoes.py` renombra con un contador. | pista para 0.5, no verificada |
| BG | Recortes sin chatarra, separados a mano de los recortes de todas las clases. No hay `raw` de BG (*Data Records*). | confirmado |
| Test | Fotos tomadas en otro momento que las de entrenamiento, en interiores y exteriores, con el mismo preprocesamiento (*Methods, Dataset*; *Data Records*). | confirmado |
| Estructura del ZIP | Carpetas por clase, cada una con `raw` y recortes, más carpetas de fondo y de test (Fig. 5). | confirmado en el texto: ver el árbol real en 0.3 |

## Experimentos I–V

Los datos fijos salen de las Tablas 5 y 6 y de *Evaluation of the dataset*.

| Campo | I | II | III | IV | V |
| --- | --- | --- | --- | --- | --- |
| Modelo | 1 | 2 | 2, el mismo de II | 3 | 4 |
| Arquitectura | PreActResNet18 [He et al. 2016, *Identity mappings*] | PreActResNet18 | PreActResNet18 | PreActResNet18 | ResNet50 |
| Pesos iniciales | aleatorios | aleatorios | aleatorios | aleatorios, “not pretrained” | ImageNet |
| Entrenamiento | recortes | `raw` | `raw` | recortes | recortes |
| Test | recortes (8.131) | recortes | `raw` (176) | recortes | recortes |
| Pesos por clase | sí | sí | sí | no | no |
| Épocas / batch | 50 / 32 | 50 / 32 | 50 / 32 | 50 / 32 | 50 / 32 |
| Mejor época informada | 10 | 35 | 35 | 19 | 9 |
| Accuracy publicada | 68,09% | 28,93% | 43,18% | 64,57% | 59,20% |

Todos los campos de la tabla están **confirmados**. Que I–IV arrancan de pesos aleatorios se deduce de *Impact of pretraining*.

Accuracy por clase de la Tabla 6, que probablemente equivale al recall por clase:

| Exp. | E1 | E2 | E3 | E40 | E5H | E6 | E8 | EHRB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| I | 0,58 | 0,32 | 0,89 | 0,49 | 0,48 | 0,82 | 0,87 | 0,62 |
| II | 0,09 | 0,07 | 0,52 | 0,00 | 0,01 | 0,33 | 0,62 | 0,42 |
| III | 0,19 | 0,21 | 0,66 | 0,14 | 0,07 | 0,65 | 0,90 | 0,21 |
| IV | 0,47 | 0,33 | 0,86 | 0,39 | 0,60 | 0,78 | 0,84 | 0,60 |
| V | 0,40 | 0,23 | 0,86 | 0,46 | 0,37 | 0,69 | 0,80 | 0,62 |

## Detalles que no están publicados

| Campo | Estado | Propuesta |
| --- | --- | --- |
| Selección del checkpoint | **Probablemente con el test.** Las Figs. 6–8 grafican “accuracy on test set” durante el entrenamiento y se conserva “the best model”. No hay mención de un conjunto de validación. | decisión nuestra: validación agrupada, separada del entrenamiento. Además, informar aparte una corrida “oráculo”, eligiendo con el test, solo para estimar cuánto infla los números del artículo. |
| BG como salida | Las matrices de confusión (Tablas 7–11) tienen fila y columna BG. El test no tiene BG. | probable salida de 9 clases: confirmar con la definición de las tablas. decisión nuestra para la métrica sobre 8 grados. |
| ¿BG se usa al entrenar con `raw`? | No hay `raw` de BG. | no especificado |
| Fórmula de pesos por clase | No dice cuál. | decisión nuestra: inversa de la frecuencia, normalizada |
| Optimizador, learning rate, scheduler, weight decay | No dice. | decisión nuestra, fijada con validación |
| Aumentación de datos | No dice. | decisión nuestra: ninguna para la corrida fiel, flips y rotaciones de 90° como variante |
| Resolución de entrada y normalización | Los datos vienen a 256×256 y no dice nada más. | decisión nuestra: 256, con estadísticas del entrenamiento (ImageNet para V) |
| Variante de PreActResNet18 | Cita a He et al. 2016, pero no aclara si el stem es el de CIFAR (conv 3×3) o el de ImageNet (conv 7×7 con maxpool). Compara con Tiny ImageNet. | decisión nuestra |
| Semillas y repeticiones | Corrida única; no informa dispersión. | decisión nuestra: al menos 3 semillas para I |
| Hardware, versión de PyTorch y dtype | Solo dice que usa PyTorch. | registrarlo en cada corrida |

## Consecuencias para el plan

1. **El 68,09% probablemente se eligió mirando el test.** Si seleccionamos con una validación honesta, es esperable sacar menos. Hay que decirlo al comparar y no presentarlo como un fracaso de la reproducción.
2. **Las clases E40 y E5H casi no tienen fotos de entrenamiento** (6 y 16), pero pesan mucho en el test. Para el desbalance, el análisis de esas clases es la parte más interesante.
3. **Fuga entre entrenamiento y validación:** los recortes se superponen dentro de una foto, las mitades `_l` y `_r` comparten píxeles y los frames de dron son casi idénticos. La validación tiene que agruparse por foto original o, mejor, por video o sesión.
4. **El vínculo recorte–foto parece recuperable por nombre** (`<raw>_<n>`), pero `renamedoes.py` puede haberlo roto. Queda para verificar en 0.5.
5. Hay que **definir la métrica con o sin BG**, porque las matrices incluyen BG y el test no tiene ejemplos de esa clase.

## Próximos pasos

- 0.2: comparar el MD5 del ZIP descargado.
- 0.3–0.4: mirar el árbol real y revisar la unidad `raw`, los nombres de los recortes y los conteos contra la Tabla 4.
- Revisar esta ficha con el equipo antes de generar los manifiestos definitivos.
