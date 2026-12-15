# Clasificación por foto en el test de DOES

La comparación usa las cuatro [corridas seleccionadas para el informe](registro-informe-does.md) y las mismas **88 fotos** del test oficial. Se vincularon sus **8.131 recortes** a las fotos mediante `capture_group` del manifiesto. Para cada modelo se comprobó la correspondencia de IDs, etiquetas y número de recortes por foto.

Se aplicó el [agregador del repositorio](../../src/scrap_quality/aggregate.py). El promedio de probabilidades asigna la clase con mayor probabilidad media de todos los recortes de la foto. El voto mayoritario elige la clase más predicha entre esos recortes, con el orden del CSV como desempate. Cada foto cuenta una vez. Macro F1 y accuracy balanceada se calculan sobre los ocho grados presentes.

| Modelo | Agregación | Aciertos | Accuracy por foto | Macro F1 | Accuracy balanceada |
| --- | --- | ---: | ---: | ---: | ---: |
| PreActResNet18 (I) | Promedio de probabilidades | 65/88 | 73,86 % | 71,87 % | 71,76 % |
| PreActResNet18 (I) | Voto mayoritario | 66/88 | 75,00 % | 73,53 % | 73,54 % |
| CNN propia | Promedio de probabilidades | 72/88 | 81,82 % | 81,23 % | 80,16 % |
| CNN propia | Voto mayoritario | 72/88 | 81,82 % | 81,23 % | 80,16 % |
| ResNet18 fine-tuned | Promedio de probabilidades | 78/88 | 88,64 % | 86,87 % | 86,31 % |
| ResNet18 fine-tuned | Voto mayoritario | 77/88 | 87,50 % | 85,81 % | 85,66 % |
| ConvNeXt Tiny fine-tuned | Promedio de probabilidades | 87/88 | 98,86 % | 99,32 % | 99,34 % |
| ConvNeXt Tiny fine-tuned | Voto mayoritario | 87/88 | 98,86 % | 99,32 % | 99,34 % |

ConvNeXt acertó **87 de 88 fotos** con ambos métodos. Frente a ResNet18 recuperó **9 fotos** con promedio de probabilidades y **10** con voto mayoritario, y conservó todos sus aciertos. El único error de ConvNeXt fue la captura `TEST/E3/8`, clasificada como E1 también por ResNet18. El voto no produjo empates por el primer lugar en ninguna de las cuatro corridas.

## Grados raros

| Modelo | Agregación | E40 correctas | E5H correctas |
| --- | --- | ---: | ---: |
| PreActResNet18 (I) | Promedio de probabilidades | 2/7 | 5/7 |
| PreActResNet18 (I) | Voto mayoritario | 2/7 | 5/7 |
| CNN propia | Promedio de probabilidades | 3/7 | 6/7 |
| CNN propia | Voto mayoritario | 3/7 | 6/7 |
| ResNet18 fine-tuned | Promedio de probabilidades | 4/7 | 6/7 |
| ResNet18 fine-tuned | Voto mayoritario | 4/7 | 6/7 |
| ConvNeXt Tiny fine-tuned | Promedio de probabilidades | 7/7 | 7/7 |
| ConvNeXt Tiny fine-tuned | Voto mayoritario | 7/7 | 7/7 |

La unidad de esta tabla es la **foto agrupada**. El experimento III usa 176 imágenes raw que corresponden a mitades de foto. Las métricas y las predicciones por foto quedan en `pile_metrics.json` y `pile_predictions.csv` dentro de cada carpeta de corrida bajo `experiments/`.
