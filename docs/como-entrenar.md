# Cómo entrenar

Base común para todas las corridas: mismos manifiestos, misma evaluación y misma salida. Cada integrante solo agrega su modelo o su loss.

## 1. Preparar el entorno

Python 3.10 o más nuevo.

```bash
pip install -e '.[dev,train]'
python -m pytest -q
```

## 2. Conseguir los datos

El código lee las imágenes directamente de `DOES.zip`, sin descomprimir. Ruta por defecto: `data/does-v1/DOES.zip` (carpeta ignorada por Git).

En Colab, en las máquinas de la facultad o en cualquier servidor, conviene bajarlo directo de Zenodo (17,5 GB). El comando se puede repetir si se corta, y sigue desde donde quedó:

```bash
mkdir -p data/does-v1
until curl -L -C - -o data/does-v1/DOES.zip "https://zenodo.org/records/8219163/files/DOES.zip?download=1"; do sleep 5; done
md5sum data/does-v1/DOES.zip   # 6dcaf015ec78b47e58d382bbd57a49e6
```

Si leer del ZIP resulta lento, se puede descomprimir y pasar `--data` con la carpeta que contiene `DOES/`.

## 3. Entrenar

Prueba rápida con una época y hasta 50 recortes por clase de entrenamiento y validación.

```bash
python -m scrap_quality.train --run-id prueba --max-per-class 50 --epochs 1 --workers 0 --skip-test
```

Con `--skip-test`, las métricas y predicciones finales corresponden a validación. En el laboratorio, usá `--device cuda --class-weights inverse` para probar la configuración del experimento I.

Experimento I del artículo (PreActResNet18 desde cero, recortes, pesos por clase, 50 épocas, batch 32):

```bash
python -m scrap_quality.train --run-id exp-I-s0 --model preact_resnet18 --class-weights inverse
```

Mejora para el desbalance: la misma configuración con focal loss ([Lin et al., 2017](https://arxiv.org/abs/1708.02002)). Los pesos por clase cumplen el papel de alpha:

```bash
python -m scrap_quality.train --run-id focal-g2-s0 --model preact_resnet18 --class-weights inverse --loss focal --focal-gamma 2 --select-by macro_f1_present
```

Para que la comparación sea justa, la línea de base con cross-entropy tiene que usar el mismo `--select-by macro_f1_present`: si no, cambian dos cosas a la vez.

Data augmentation para las clases muy desbalanceadas. En el entrenamiento hay 34.044 recortes de E8 y 211 de E40, que salen de solo 2 fotos. Hay dos herramientas, que se pueden usar juntas:

- `--augment-classes E40,E5H`: aplica la aumentación solo a esas clases; las demás se ven sin cambios. Las transformaciones son geométricas (espejos, giros de 90° y, con `flip_rot90_crop`, un zoom del 60 % al 100 % del área). El color no se toca, porque el color y el óxido distinguen un grado de otro.
- `--sampler sqrt`: sobremuestrea las clases raras. Cada recorte sale con probabilidad proporcional a 1/√n de su clase. Por época, E40 pasa de verse 211 veces a unas 1.720 (8 veces cada recorte, cada una con otra transformación) y E5H de 748 a unas 3.240. `--sampler balanced` iguala todas las clases, pero cada recorte de E40 se repetiría unas 49 veces por época: riesgo alto de memorizarlos. La época dura lo mismo que sin sobremuestreo.

`scripts/pedidos_profe.sh` entrena las dos variantes de abajo, genera sus mapas y los empaqueta en `resultados-pedidos-profe.tar.gz`. Pasá la carpeta del Experimento I como segundo argumento para incluir sus mapas. Cada corrida aporta sus propias confusiones y ejemplos, así que los mapas describen cada modelo y pueden corresponder a recortes distintos.

```bash
bash scripts/pedidos_profe.sh data/does-v1/DOES.zip experiments/does-i-full-cuda-s0-7fbf039
```

Al repetir el comando, el script reutiliza las corridas completas registradas con los mismos argumentos. Las que quedaron cortadas siguen desde su última época completa. Si hay una corrida completa de otra configuración en esa carpeta, usá otro `OUT`. Para una prueba con `EXTRA`, elegí un `OUT` específico, como `OUT=experiments/prueba-pedidos`. Los mapas necesitan predicciones de test. Para validar solo el entrenamiento, usá `scrap_quality.train --skip-test` como en la prueba rápida. En el laboratorio, planificá el tiempo de GPU dentro de la sesión supervisada.

Las dos corridas que comparamos contra el experimento I (cada una tarda alrededor de una hora en la GPU del laboratorio):

```bash
# 1. igual que el experimento I, más aumentación solo en E40 y E5H (cambia una sola cosa)
python -m scrap_quality.train --run-id does-i-augrare-s0 \
  --data data/does-v1/DOES.zip --manifest manifests/does-v1/tiles.csv \
  --model preact_resnet18 --labels with_bg --img-size 256 --batch-size 32 \
  --epochs 50 --device cuda --workers 4 --seed 0 --optimizer adam --lr 0.001 \
  --weight-decay 0 --loss ce --class-weights inverse --select-by accuracy \
  --augment flip_rot90_crop --augment-classes E40,E5H

# 2. sobremuestreo con aumentación en lugar de pesos en la loss
python -m scrap_quality.train --run-id does-i-augrare-sqrt-s0 \
  --data data/does-v1/DOES.zip --manifest manifests/does-v1/tiles.csv \
  --model preact_resnet18 --labels with_bg --img-size 256 --batch-size 32 \
  --epochs 50 --device cuda --workers 4 --seed 0 --optimizer adam --lr 0.001 \
  --weight-decay 0 --loss ce --class-weights none --select-by accuracy \
  --augment flip_rot90_crop --augment-classes E40,E5H --sampler sqrt
```

En la corrida 2 los pesos por clase van en `none`: sobremuestrear y además pesar la loss corrige el desbalance dos veces (el script avisa si se combinan). `config.json` guarda en `train_draws_per_epoch` cuántos recortes de cada clase se esperan por época. Lo que hay que mirar es el recall de E40 y E5H y la matriz de confusión, no solo la accuracy. Como E40 tiene solo 2 fotos de origen, la aumentación no agrega fotos nuevas: si E40 no mejora, también es un resultado para reportar.
La CNN propia se entrena desde cero con la misma configuración que el experimento I, para que la comparación cambie solo la arquitectura:

```bash
# CNN moderna: bloques de ConvNeXt (depthwise 7x7, LayerNorm, GELU, atajo), anchos 32 a 256, 2,2 M de parámetros
python -m scrap_quality.train --run-id mini-convnext-s0 --model mini_convnext --class-weights inverse
```

`mini_convnext` usa el diseño de ConvNeXt a escala chica: tallo *patchify* de 4×4 con stride 4, etapas de 2, 2, 6 y 2 bloques con 32, 64, 128 y 256 canales y una reducción 2×2 entre etapas. Un recorte de 256 termina en 256×8×8, como ResNet, así que los mapas de Grad-CAM tienen la misma resolución. Cuesta unos 0,46 GMAC por recorte, la quinta parte que ResNet18. Usa LayerNorm en lugar de BatchNorm, así que no depende de las estadísticas del lote. Es la ConvNeXt de torchvision con estos anchos y sin layer scale (un test lo verifica con los mismos pesos).

Transfer learning desde ImageNet. Con `--frozen-epochs` se elige cuántas épocas iniciales se entrena solo la capa de clasificación, con la red base congelada:

```bash
# extracción de características: la red base queda congelada todo el entrenamiento
python -m scrap_quality.train --run-id resnet18-frozen-s0 --model resnet18 --pretrained --frozen-epochs 50 --epochs 50
# fine-tuning en dos etapas: 5 épocas solo la capa nueva, después toda la red con learning rate 10 veces menor
python -m scrap_quality.train --run-id resnet18-ft-s0 --model resnet18 --pretrained --frozen-epochs 5 --epochs 50
```

Con la red base congelada, BatchNorm usa las estadísticas de ImageNet y no las actualiza, y el dropout queda apagado: la red base funciona como un extractor de características fijo. Al descongelar, el learning rate se multiplica por `--finetune-lr-factor` (0,1 por defecto) para no destruir lo aprendido en ImageNet con pasos grandes. La columna `stage` de `history.csv` indica qué épocas fueron congeladas.

Opciones principales (`python -m scrap_quality.train --help` para todas):

| Opción | Valores | Para qué |
| --- | --- | --- |
| `--model` | `preact_resnet18`, `preact_resnet18_cifar`, `texture_cnn`, `mini_convnext`, `resnet18`, `resnet50`, `convnext_tiny`, `regnet_y_400mf`, `vit_b_16` | Arquitectura |
| `--pretrained` | | Pesos de ImageNet (modelos de torchvision) y normalización de ImageNet |
| `--frozen-epochs` | 0 por defecto | Épocas iniciales con la red base congelada. Igual a `--epochs`: extracción de características |
| `--finetune-lr-factor` | 0,1 por defecto | Factor del learning rate al descongelar la red base |
| `--class-weights` | `none`, `inverse` | Pesos por clase en la loss |
| `--loss` | `ce`, `focal` | Loss (las nuevas se agregan en `build_loss`) |
| `--focal-gamma` | 2 por defecto | Cuánto se reduce el peso de los ejemplos fáciles en la focal loss; 0 equivale a cross-entropy |
| `--augment` | `none`, `flip_rot90`, `flip_rot90_crop` | Aumentación geométrica, sin cambios de color |
| `--augment-classes` | p. ej. `E40,E5H` | Aumentar solo esas clases (por defecto, todas) |
| `--sampler` | `shuffle`, `sqrt`, `balanced` | Sobremuestrear las clases raras en entrenamiento |
| `--labels` | `with_bg`, `grades` | 9 salidas con fondo, como el artículo, u 8 grados sin recortes BG |
| `--select-by` | `accuracy`, `macro_f1_present`, `loss` | Métrica de validación para elegir la mejor época |
| `--img-size` | 256 por defecto | `vit_b_16` necesita 224 |
| `--seed` | | Repetir con varias semillas |

La mejor época se elige siempre con **validación**, nunca con test.

## 4. Qué deja cada corrida

En `experiments/<run_id>/` (ignorada por Git):

- `config.json`: todos los argumentos, normalización, pesos por clase, cantidad de ejemplos, commit, versión de torch, hostname, dispositivo y tipo numérico.
- `history.csv`: por época, loss y accuracy de train y validación, más macro F1 y accuracy balanceada de validación. `train_seconds` y `val_seconds` miden cada pasada por separado, incluida la carga de datos. De acá salen las curvas que pide la consigna.
- `metrics.json`: mejor época, métricas de validación y test (accuracy, macro F1, accuracy balanceada, precisión/recall/F1 por clase, matriz de confusión) y latencia en ms por imagen.
- `predictions.csv`: una fila por recorte de validación y test, con la clase real, la predicha, la confianza y la probabilidad de cada clase.
- `best.pt`: pesos de la mejor época (para Grad-CAM, t-SNE, etc.).
- `last.pt`, solo mientras entrena: pesos, optimizador y estado del azar de la última época completa. Al terminar bien se borra.

### Si la corrida se corta

Si se apaga la máquina, cierran el laboratorio o se cae la sesión, relanzá **el mismo comando** con `--resume`. Sigue desde la última época completa de `last.pt` y termina igual que una corrida sin cortes, con los mismos pesos y el mismo historial. Se puede cambiar `--data`, `--manifest`, `--out`, `--device` y `--workers`, así que se puede retomar en otra máquina. Si cambia cualquier otra opción, se niega a seguir. `config.json` anota en `resumed` desde qué época y en qué máquina se retomó.

Sin `--resume`, el entrenador no pisa una corrida a medias: pide `--resume` u otro `--run-id`. `--resume` sin `last.pt` empieza de cero, así que se puede dejar siempre puesto. `scripts/pedidos_profe.sh` ya lo usa.

Sobre las métricas: el test no tiene recortes BG, así que `macro_f1_present` y `balanced_accuracy` promedian solo sobre las clases con ejemplos. `accuracy` es la que se compara con la Tabla 6 del artículo.

## 5. Predicción por foto completa

```bash
python -m scrap_quality.aggregate experiments/exp-I-s0
```

Combina los recortes de cada foto del test por promedio de probabilidades y por voto mayoritario. Deja `pile_metrics.json` y `pile_predictions.csv`. No es comparable directamente con la accuracy por recorte.

## 6. Composición por foto

La etiqueta de DOES es una por foto, pero una pila puede estar mezclada. Juntando las predicciones de los recortes de cada foto se obtiene qué fracción de la foto el modelo asigna a cada clase y un mapa por zonas: una segmentación gruesa, sin etiquetas por píxel.

Una sola vez, con el ZIP, se ubica cada recorte de validación y test dentro de su foto (unos minutos). Se usa el mismo template matching de `links/`, sobre la foto armada con sus dos mitades raw. Se prueban las mitades lado a lado y una arriba de otra, porque algunas fotos están giradas por EXIF.

```bash
pip install -e '.[analysis]'
python -m scrap_quality.positions --data data/does-v1/DOES.zip
```

Deja `links/positions.csv` (conviene subirlo al repo) e imprime el score mediano: tiene que dar más de 0,9, con pocos recortes por debajo de 0,85. Después, para cada corrida:

```bash
python -m scrap_quality.composition experiments/<run_id>
```

- `composition.csv`: por foto, la clase real, la dominante, la fracción de recortes de cada clase predicha, la homogeneidad (fracción de la clase dominante), la entropía normalizada y la accuracy de sus recortes.
- `composition_summary.json`: lo mismo por clase real, y la correlación entre homogeneidad y accuracy de cada foto.
- `composition_maps.png`: cada foto con un color por clase predicha en cada zona. Por clase, la foto más homogénea y la menos homogénea (regla fija). Con `--photos` se eligen fotos puntuales, por ejemplo las que fallan.

## 7. Test-time augmentation

```bash
python -m scrap_quality.tta experiments/<run_id>
```

Evalúa el mismo `best.pt` en validación y test promediando las probabilidades de las 8 simetrías de cada recorte (giros de 90° con y sin espejo), sin volver a entrenar. En la misma pasada guarda la predicción sin TTA, así la comparación es exacta, y cuenta cuántos recortes pasan de error a acierto y al revés. Deja `experiments/<run_id>/tta/` con el formato de una corrida, así que `python -m scrap_quality.aggregate experiments/<run_id>/tta` da la predicción por foto con TTA. Como los modelos se entrenaron sin giros, la TTA puede empeorar: se adopta solo si mejora la validación, una regla fijada antes de mirar el test.

## 8. Ensamble de semillas

```bash
python -m scrap_quality.ensemble experiments/ensemble-convnext-ft <corrida_s0> <corrida_s1> <corrida_s2>
```

Promedia las probabilidades de las corridas para cada recorte y predice la clase de mayor probabilidad. Solo usa los `predictions.csv`, sin GPU ni imágenes. En `metrics.json` deja las métricas del ensamble, la accuracy de cada corrida y su media ± desvío, que es lo que se informa como variación entre semillas. La salida tiene el formato de una corrida, así que `python -m scrap_quality.aggregate` funciona sobre ella.

## 9. Proyección de las características (PCA y t-SNE)

```bash
python -m scrap_quality.embeddings experiments/<run_id>
```

Toma el vector que la red pasa a la capa de clasificación para hasta 400 recortes de test por clase (muestra fija), lo normaliza y lo proyecta con PCA y t-SNE (perplejidad 30). Deja `embeddings.png`, `embeddings.csv` y `embeddings_summary.json` con la pureza de vecinos por clase: la fracción de los 10 vecinos más cercanos de otras fotos que son de la misma clase. Los vecinos de la misma foto no cuentan, porque los recortes de una foto se parecen entre sí por la luz y la pila. En t-SNE no tienen significado ni las distancias entre grupos lejanos ni el tamaño de los grupos.

## 10. Mapas de explicación (Grad-CAM / LayerCAM)

```bash
python -m scrap_quality.explain experiments/exp-I-s0 --method gradcam --per-class 2
python -m scrap_quality.explain experiments/exp-I-s0 --method layercam --per-class 2
```

Usa `best.pt`, `config.json` y `predictions.csv` de la corrida, y necesita el ZIP (por defecto, el de `config.json`; si no, `--data`). Corre bien en CPU. Deja en `experiments/<run_id>/explain/`:

- `examples.csv`: los ejemplos elegidos. La regla es fija y se aplica antes de calcular los mapas: por cada clase del test, los `--per-class` aciertos y errores de mayor confianza.
- `<método>_grid.png`: una fila por clase, con los aciertos a la izquierda y los errores a la derecha. Es la figura para el informe y el póster.
- `<método>/<sample>.png`: cada ejemplo por separado, con la imagen original y el mapa.

La capa por defecto es la última convolucional (`layers.-1` en PreActResNet, `layer4.-1` en ResNet). A 256 px da mapas de 8×8 celdas. Para más detalle espacial se puede usar una capa anterior, por ejemplo `--layer layers.-3` o `--layer layer3.-1`. Para `vit_b_16` corresponde attention rollout, que no está implementado.

### Qué mira cuando se confunde

```bash
python -m scrap_quality.explain experiments/does-i-full-cuda-s0-7fbf039 --method gradcam --confusions --top-pairs 6
python -m scrap_quality.explain experiments/does-i-full-cuda-s0-7fbf039 --method layercam --confusions --top-pairs 6
```

Toma los 6 pares real → predicha con más errores del test. En el experimento I son E1→E3 (785), E2→E3 (277), E40→E5H (239), E5H→E8 (184), E40→E6 (108) y EHRB→E3 (104). Para elegir pares a mano: `--pairs E1:E3,E40:E5H`. Para cada par toma los `--per-pair` errores de mayor confianza (2 por defecto) y dibuja dos mapas sobre la misma imagen: el de la clase que dijo (qué la empujó al error) y el de la clase real (qué evidencia de la clase correcta encontró). Al principio de cada fila va el acierto más confiado de la clase predicha, como referencia de cómo mira esa clase cuando acierta. Deja:

- `<método>_confusiones.png`: una fila por par. Es la figura para el informe.
- `<método>_confusiones/<sample>.png`: cada error por separado: la imagen, el mapa de la clase dicha y el de la clase real.
- `<método>_confusions.csv`: los ejemplos, con la probabilidad que le dio a la clase real (`prob_true`) y la correlación entre los dos mapas (`map_correlation`). Una correlación cercana a 1 indica patrones espaciales de intensidad similares entre ambos mapas normalizados. Una correlación baja indica menor similitud espacial.

Los mapas muestran qué zonas suben el puntaje de la clase predicha. Sirven para detectar atajos (fondo, contenedor, iluminación), pero no prueban causalidad.

## 11. Sumar un modelo o una loss

- **Modelo nuevo:** agregar una entrada en `MODELS` de `src/scrap_quality/models.py`. Recibe `(num_classes, pretrained)` y devuelve un `nn.Module` que da logits.
- **Loss nueva** (focal, class-balanced): agregar una rama en `build_loss` de `src/scrap_quality/train.py` y usarla con `--loss`.
- Cada corrida que vaya al informe se anota en la planilla del grupo con su `run_id`.
