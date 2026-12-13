# Auditoría de las particiones de DOES

Se revisaron `manifests/does-v1/tiles.csv`, `manifests/does-v1/raw.csv`, el inventario del ZIP local y los historiales de las cuatro corridas principales del [registro del informe](registro-informe-does.md). La auditoría usa las particiones y los modelos existentes.

## Cobertura de los manifiestos

| Partición | Recortes | Recortes con grupo | Grupos presentes en recortes | Imágenes raw | Grupos presentes en raw |
| --- | ---: | ---: | ---: | ---: | ---: |
| Entrenamiento | 92.821 | 77.496 | 1.162 | 5.708 | 2.854 |
| Validación | 12.702 | 12.702 | 156 | 312 | 156 |
| Test oficial | 8.131 | 8.131 | 88 | 176 | 88 |

- Los conjuntos de `capture_group` registrados tienen **intersección vacía** para train/val, train/test y val/test, también al combinar ambos manifiestos. Cada manifiesto tiene IDs y rutas únicas.
- Los **8.307 PNG del test oficial del ZIP** están representados en los manifiestos, con correspondencia exacta de rutas. Los 176 raw corresponden a 88 grupos de dos mitades.
- Al agrupar las entradas del ZIP por **tamaño descomprimido y CRC-32**, se encontraron **cero candidatos a PNG idénticos entre particiones**. Un archivo idéntico necesariamente tendría el mismo par tamaño–CRC. Este control cubre duplicados byte a byte. Las recodificaciones, los recortes visualmente casi idénticos y los vínculos faltantes requieren evidencia adicional.
- **15.325 recortes de entrenamiento (16,51 %)** carecen de grupo, incluyendo 1.951 de fondo. La auditoría por identificador cubre los vínculos registrados. El documento de [procedencia](../procedencia-recortes.md) detalla la separación por captura y el uso de fotos de celular para construir validación.

## Soporte por grado

| Grado | Recortes train | Recortes val | Capturas val | Recortes test | Capturas test |
| --- | ---: | ---: | ---: | ---: | ---: |
| E1 | 16.011 | 2.225 | 26 | 1.628 | 18 |
| E2 | 8.732 | 1.443 | 17 | 642 | 7 |
| E3 | 18.748 | 2.506 | 34 | 1.833 | 19 |
| E40 | 211 | 106 | **1** | 680 | 7 |
| E5H | 748 | 108 | **1** | 717 | 7 |
| E6 | 8.195 | 646 | 10 | 1.069 | 13 |
| E8 | 34.044 | 5.452 | 65 | 927 | 10 |
| EHRB | 4.181 | 216 | **2** | 635 | 7 |
| BG | 1.951 | 0 | 0 | 0 | 0 |

E40 y E5H aportan más de cien recortes cada una a validación, pero cada grado queda representado por una sola captura. En cambio, E8 aporta 65 capturas y el 42,9 % de los recortes de validación. La accuracy de validación pondera cada recorte por igual, por lo que refleja con mayor peso los grados y las capturas que aportan más recortes.

## Selección de checkpoints y brecha de accuracy

Verifiqué que los cuatro historiales abarcan las 50 épocas, que sus configuraciones registran los mismos tamaños de partición y el manifiesto de recortes, y que la mejor época indicada coincide con el máximo de accuracy de validación guardado en cada historial. La brecha está calculada como accuracy de validación menos accuracy del test, en puntos porcentuales.

| Modelo | Época elegida | Validación | Test oficial | Brecha |
| --- | ---: | ---: | ---: | ---: |
| PreActResNet18 (I) | 34 | 94,80 % | 68,22 % | 26,58 pp |
| CNN propia | 48 | 95,76 % | 72,62 % | 23,13 pp |
| ResNet18 fine-tuned | 46 | 98,05 % | 78,03 % | 20,01 pp |
| ConvNeXt Tiny fine-tuned | 10 | 98,83 % | 88,18 % | 10,65 pp |

La brecha se calculó con métricas sin redondear. Los cuatro modelos rindieron menos en el test oficial que en validación. ConvNeXt mostró la brecha menor entre estas corridas. La selección del checkpoint y las diferencias de composición y captura entre conjuntos pueden influir en esa brecha. El análisis documenta la diferencia observada y el alcance de los controles de partición.

![Curvas de loss y accuracy por época. Las estrellas indican los checkpoints seleccionados.](curvas-aprendizaje-informe.png)
