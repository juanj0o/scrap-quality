# Registro de corridas para el informe de DOES

Para ConvNeXt Tiny y ResNet18 con fine-tuning, la referencia del informe es la [campaña verificada del slot 2](does-lab-20261211-215313/README.md). Conservamos una fila por configuración de la comparación principal. La selección se basa en la disponibilidad local de predicciones, pesos y checksums.

## Tabla 1. Reimplementación I–V

| Exp. | Entrenamiento → test | n de test | Accuracy publicada | Accuracy propia | Diferencia | Evidencia |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| I | PreActResNet18, CE con pesos inversos, recortes → recortes | 8.131 | 68,09 % | 68,22 % | +0,13 pp | Predicciones verificadas |
| II | PreActResNet18, CE con pesos inversos, raw → recortes | 8.131 | 28,93 % | 35,40 % | +6,47 pp | Predicciones verificadas |
| III | Mismo checkpoint de II, raw → raw | 176 | 43,18 % | 71,59 % | +28,41 pp | Predicciones verificadas |
| IV | PreActResNet18, CE sin pesos, recortes → recortes | 8.131 | 64,57 % | 72,88 % | +8,31 pp | Predicciones verificadas |
| V | ResNet50 ImageNet, CE sin pesos, recortes → recortes | 8.131 | 59,20 % | 75,14 % | +15,94 pp | Predicciones verificadas |

Las referencias publicadas son las de la [ficha de reproducción](../ficha-reproduccion.md#experimentos-iv). Comparamos con nuestro split de validación y selección del checkpoint por accuracy. Los pesos inversos son una decisión de implementación. El modelo de II/III tiene ocho salidas porque el entrenamiento raw carece de ejemplos de fondo. La ResNet50 de V se entrenó con toda la red entrenable desde la primera época. La unidad raw de III corresponde a mitades de foto.

## Tabla 2. Comparación por recorte

Todas las filas tienen semilla 0 y reportan resultados sobre el test oficial de 8.131 recortes. Macro F1 y accuracy balanceada promedian los ocho grados presentes en test.

| Configuración | Accuracy | Macro F1 | Accuracy balanceada | Evidencia |
| --- | ---: | ---: | ---: | --- |
| PreActResNet18, referencia I | 68,22 % | 65,52 % | 65,12 % | Predicciones verificadas |
| CNN propia, desde cero | 72,62 % | 71,85 % | 70,21 % | Predicciones verificadas |
| ResNet18, ImageNet + fine-tuning | 78,03 % | 76,49 % | 75,77 % | Predicciones verificadas |
| **ConvNeXt Tiny, ImageNet + fine-tuning** | **88,18 %** | **89,13 %** | **88,52 %** | Predicciones verificadas |
| PreActResNet18, focal loss con pesos inversos | 67,88 % | 65,26 % | 64,73 % | Predicciones verificadas |
| PreActResNet18, aumentación E40/E5H con pesos inversos | 66,87 % | 62,83 % | 63,37 % | Predicciones verificadas |
| PreActResNet18, aumentación E40/E5H con muestreo raíz y sin pesos | 72,54 % | 69,15 % | 69,35 % | Predicciones verificadas |

Esta tabla recoge las variantes elegidas para el análisis. El cómputo de las seis variantes de la consigna depende de cómo se cuenten las referencias del artículo. Para la comparación central, ResNet18 y ConvNeXt comparten campaña, semilla, preentrenamiento en ImageNet y protocolo de fine-tuning. Las comparaciones con la CNN propia también cambian el dispositivo.

## Procedencia de las corridas

En cada directorio, `best.pt` corresponde a la época elegida por accuracy de validación. Para recortes usamos `manifests/does-v1/tiles.csv`. II/III agrega `manifests/does-v1/raw.csv`; las métricas `test_tiles` son II y `test` son III.

| Fila | Campaña o procedencia | ID de corrida | Commit de ejecución | Mejor época |
| --- | --- | --- | --- | ---: |
| I | [Registro I](experimento-i.md) | `does-i-full-cuda-s0-7fbf039` | `7fbf039` | 34 |
| II y III | [Federico · does-faltantes](https://github.com/juanj0o/scrap-quality/tree/98f947c4c71bbe77b1c44f038c38a30a185895de/docs/resultados/lab-1212/does-ii-iii-raw-s0) | `does-ii-iii-raw-s0` | `be9a438` | 49 |
| IV | [Federico · does-lab-20261212-005237](https://github.com/juanj0o/scrap-quality/tree/98f947c4c71bbe77b1c44f038c38a30a185895de/docs/resultados/lab-1212/does-iv-s0) | `does-iv-s0` | `be9a438` | 45 |
| V | [Federico · does-lab-20261212-005237](https://github.com/juanj0o/scrap-quality/tree/98f947c4c71bbe77b1c44f038c38a30a185895de/docs/resultados/lab-1212/does-v-resnet50-s0) | `does-v-resnet50-s0` | `be9a438` | 42 |
| CNN propia | Mac · MPS | `does-texture-cnn-mps-s0` | `195ac21` | 48 |
| ResNet18 | [does-lab-20261211-215313](does-lab-20261211-215313/README.md) | `does-resnet18-ft-s0` | `86c6e50` | 46 |
| ConvNeXt Tiny | [does-lab-20261211-215313](does-lab-20261211-215313/README.md) | `does-convnext-tiny-full-s0` | `86c6e50` | 10 |
| Focal loss | [Federico · does-faltantes](https://github.com/juanj0o/scrap-quality/tree/98f947c4c71bbe77b1c44f038c38a30a185895de/docs/resultados/lab-1212/does-focal-g2-s0) | `does-focal-g2-s0` | `be9a438` | 43 |
| Aumentación | `does-augment-full-s0-71cd504` | `does-i-augrare-s0` | `71cd504` según el archivo de procedencia del paquete | 50 |
| Aumentación + muestreo raíz | `does-augment-full-s0-71cd504` | `does-i-augrare-sqrt-s0` | `71cd504` según el archivo de procedencia del paquete | 43 |

**Respaldo local.** Las corridas de referencia están en `experiments/`. Las dos variantes de aumentación están en `~/scrap-quality-results/does-augment-full-s0-71cd504/resultados-pedidos-profe/`. Las predicciones verificadas se cotejaron con los IDs y etiquetas del manifiesto y se recalcularon las métricas por recorte.

**Artefactos de Federico.** Los archivos de `corridas-informe.zip` están en `experiments/does-faltantes/` (II/III y focal) y `experiments/does-lab-20261212-005237/` (IV y V). Cada subcarpeta reúne las predicciones y el checkpoint del ZIP con el `config.json`, `history.csv` y `metrics.json` versionados. Focal se retomó después de la época 19, según su configuración.

**Verificación del ZIP.** Se cotejaron los IDs y las etiquetas de todas las predicciones de validación y de test con los manifiestos de cada split. Las matrices de confusión, accuracy, macro F1 y accuracy balanceada recalculadas coinciden con las métricas versionadas. Se cargaron los cuatro checkpoints en CPU y se repitió la inferencia en 16 ejemplos por corrida y split (144 en total). Las clases predichas coincidieron en toda la muestra. La diferencia máxima de probabilidad frente a los CSV fue de 0,0032. [Checksums y métricas verificadas](verificacion-corridas-federico.json)
