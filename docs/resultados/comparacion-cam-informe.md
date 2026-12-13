# Grad-CAM y LayerCAM sobre errores pareados

Se usaron los checkpoints de la [campaña del slot 2](does-lab-20261211-215313/README.md), verificados por SHA-256. Los dos modelos reciben el mismo recorte y se explica el logit del grado real: E40 o E3. Para Grad-CAM y LayerCAM se usó la última etapa convolucional de cada arquitectura (ResNet18: `layer4.-1`; ConvNeXt Tiny: `features.-1`). Las imágenes se leen del ZIP oficial de DOES. La inferencia local en CPU reprodujo las predicciones registradas en los cinco casos para ambos modelos. Las probabilidades mostradas se calcularon en esa inferencia local. La diferencia absoluta máxima frente a las probabilidades exportadas fue de 0,000385.

En cada patrón se eligió el primer ID en orden lexicográfico antes de generar los mapas. Para E3 se restringió la selección a recortes de la captura `TEST/E3/8`.

| Caso | Recorte | Captura | Objetivo | ResNet18 | ConvNeXt Tiny | Candidatos |
| --- | --- | --- | --- | --- | --- | ---: |
| E40 recuperado | `test/tiles/E40/E40_100` | `TEST/E40/1` | E40 | E5H | E40 | 180 |
| Confusión compartida | `test/tiles/E40/E40_1` | `TEST/E40/1` | E40 | E6 | E6 | 14 |
| Error nuevo de ConvNeXt | `test/tiles/E40/E40_17` | `TEST/E40/1` | E40 | E40 | E6 | 19 |
| Confusión compartida | `test/tiles/E3/E3_703` | `TEST/E3/8` | E3 | E1 | E1 | 32 |
| Error nuevo de ConvNeXt | `test/tiles/E3/E3_702` | `TEST/E3/8` | E3 | E3 | E1 | 15 |

![Grad-CAM y LayerCAM para los cinco recortes pareados](comparacion-cam-informe.png)

Recortes de Michael Schäfer y Ulrike Faltings, DOES v1.0, con superposiciones de Grad-CAM y LayerCAM añadidas. [DOES v1.0, DOI 10.5281/zenodo.8219163](https://zenodo.org/records/8219163) · [Licencia CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

Los mapas están normalizados por panel. Permiten comparar la ubicación de las activaciones positivas que contribuyen al score del grado real. La intensidad se interpreta dentro de cada panel, y los mapas son descriptivos. La figura explica recortes seleccionados de `TEST/E3/8`; la predicción por foto se obtuvo agregando sus 70 recortes, como se documenta en la [evaluación por foto](evaluacion-por-foto-informe.md).

[Grad-CAM, Selvaraju et al.](https://arxiv.org/abs/1610.02391) · [LayerCAM, Jiang et al.](https://doi.org/10.1109/TIP.2021.3089943)
