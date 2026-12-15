# Resultados del laboratorio · 11 y 12 de diciembre

Corridas en el laboratorio S004 (RTX 4090) con el commit `be9a438` de la rama `exp/does-lab-queues`. Los archivos de cada corrida (`config.json`, `history.csv`, `metrics.json`) están en `docs/resultados/lab-1212/<run_id>/`. El experimento I es la corrida anterior `does-i-full-cuda-s0-7fbf039` ([detalle](experimento-i.md)).

Protocolo común: 50 épocas, batch 32, recortes de 256 × 256, Adam con LR 0,001, weight decay 0, semilla 0, sin aumentación. La mejor época se elige por accuracy de validación y se evalúa una sola vez en el test oficial de recortes (8.131 recortes). En los modelos preentrenados en ImageNet se entrenan 5 épocas solo la capa nueva y después toda la red con LR 0,0001.

## Resultados principales (test oficial de recortes)

| Experimento | Modelo | Accuracy | Artículo (Tabla 6) | Macro F1 | Accuracy balanceada |
| --- | --- | ---: | ---: | ---: | ---: |
| I | PreActResNet18 desde cero, CE con pesos inversos | 68,22 % | 68,09 % | 65,52 % | 65,12 % |
| IV | PreActResNet18 desde cero, CE sin pesos | 72,88 % | 64,57 % | 71,80 % | 70,49 % |
| V | ResNet50 ImageNet, CE sin pesos | 75,14 % | 59,20 % | 74,52 % | 73,26 % |
| Mejora | ResNet18 ImageNet, fine-tuning, CE con pesos inversos | 77,75 % | — | 76,31 % | 74,88 % |
| Mejora | **ConvNeXt-Tiny ImageNet, fine-tuning, CE con pesos inversos** | **88,43 %** | — | **89,03 %** | **87,88 %** |

Macro F1 y accuracy balanceada promedian los 8 grados presentes en el test (el test no tiene recortes BG).

## Recall por grado (test)

| Modelo | E1 | E2 | E3 | E40 | E5H | E6 | E8 | EHRB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| I · PreActResNet18 con pesos | 42,1 | 53,6 | 92,4 | 22,4 | 48,8 | 90,9 | 90,9 | 79,8 |
| IV · PreActResNet18 sin pesos | 57,8 | 57,2 | 85,7 | 45,0 | 56,9 | 92,2 | 93,6 | 75,4 |
| V · ResNet50 ImageNet | 58,2 | 76,5 | 88,7 | 35,3 | 56,2 | 93,5 | 94,4 | 83,5 |
| ResNet18 ImageNet ft | 73,7 | 68,1 | 84,5 | 36,2 | 61,9 | 96,2 | 97,6 | 80,9 |
| ConvNeXt-Tiny ImageNet ft | 85,8 | 82,4 | 89,8 | 75,6 | 84,9 | 93,0 | 97,6 | 93,9 |

E40 (la clase más rara, 211 recortes de 2 fotos en entrenamiento) es la que más mejora con ConvNeXt-Tiny: de 22,4 % a 75,6 % de recall.

## Detalle de cada corrida

| run_id | Mejor época | Accuracy de validación | Tiempo de entrenamiento | Latencia (ms/imagen, batch 1) |
| --- | ---: | ---: | ---: | ---: |
| `does-i-full-cuda-s0-7fbf039` | 34 | 94,80 % | 59 min | 0,48 |
| `does-iv-s0` | 45 | 95,80 % | 58 min | 0,48 |
| `does-v-resnet50-s0` | 42 | 97,50 % | 2 h 26 min | 1,24 |
| `does-resnet18-ft-s0` | 20 | 97,65 % | 1 h 1 min | 0,52 |
| `does-convnext-tiny-full-s0` | 41 | 98,54 % | 3 h 24 min | 1,37 |

`does-convnext-tiny-smoke-s0` es solo una prueba de humo (8 recortes por clase, 2 épocas, sin test): no va al póster.

## Cuidado al interpretar

- **Validación vs. test.** La validación da entre 95 % y 99 %, y el test entre 68 % y 88 %. La validación sale del mismo conjunto de entrenamiento y puede compartir capturas con él, así que es optimista. Las comparaciones se hacen solo con el test.
- **IV y V superan al artículo** por más de 8 y 15 puntos. La selección de checkpoint y el split de validación son decisiones nuestras (el artículo no las publica), así que la diferencia no se puede atribuir a una sola causa.
- **ConvNeXt-Tiny cambia dos cosas a la vez** respecto de I: arquitectura y preentrenamiento. ResNet18 ImageNet (77,75 %) sirve para separar el efecto del preentrenamiento del de la arquitectura.
- Todas las corridas tienen una sola semilla (0).

## Pendientes

- `does-focal-g2-s0` (focal loss con γ = 2) y `does-ii-iii-raw-s0` (experimentos II y III: un entrenamiento sobre imágenes `raw`, evaluado en `raw` y en recortes). La primera vez se cortaron porque se cayó la máquina labo-s004-05. Se relanzaron en labo-s004-21, pero el aula quedó reservada hasta las 16:00, así que su estado se revisa después de esa hora.

## Predicción por foto completa (test)

Se combinan los recortes de cada foto del test (88 fotos) con `python -m scrap_quality.aggregate`. Archivos: `pile_metrics.json` y `pile_predictions.csv` en cada carpeta de `lab-1212/`.

| Modelo | Accuracy (promedio de probabilidades) | Accuracy balanceada | Accuracy (voto mayoritario) |
| --- | ---: | ---: | ---: |
| ConvNeXt-Tiny ImageNet ft | 96,59 % | 96,86 % | 96,59 % |
| IV · PreActResNet18 sin pesos | 86,36 % | 82,94 % | 86,36 % |
| ResNet18 ImageNet ft | 85,23 % | 80,96 % | 85,23 % |
| V · ResNet50 ImageNet | 81,82 % | 83,24 % | 82,95 % |

Con 88 fotos, cada foto vale 1,1 puntos: las diferencias entre IV, ResNet18 y V son de 3 o 4 fotos. No es comparable con el experimento III del artículo (otro modelo, entrenado en `raw`, 176 imágenes).

## Focal loss y experimentos II y III (12/12)

| Corrida | Accuracy test | Macro F1 | Paper |
|---|---:|---:|---:|
| I + focal loss (γ=2) | 67,88 % | 65,26 % | — |
| II (entrena con imágenes completas, evalúa en recortes) | 35,40 % | — | 28,93 % |
| III (entrena y evalúa con imágenes completas, n=176) | 71,59 % | — | 43,18 % |

La focal loss no mejora al experimento I (68,22 %).

## Tanda final (12 y 13/12) · test oficial de recortes (8.131)

Receta común: 50 épocas, batch 32, 256 px, Adam 1e-3, se elige la mejor época por accuracy de validación. Semilla 0 salvo que se indique otra.

| Corrida | Qué cambia | Accuracy | Macro F1 | Acc. balanceada |
|---|---|---:|---:|---:|
| `does-texture-cnn-s0` | CNN propia clásica (391k parámetros), receta de I | 72,80 % | 70,40 % | 70,17 % |
| `does-mini-convnext-s0` | CNN propia tipo ConvNeXt (2,2M parámetros) | 57,55 % | 54,38 % | 53,50 % |
| `does-resnet18-scratch-s0` | ResNet18 desde cero | 71,26 % | 68,71 % | 68,57 % |
| `does-resnet18-frozen-s0` | ResNet18 ImageNet, red base congelada | 76,89 % | 73,26 % | 74,93 % |
| `does-convnext-tiny-frozen-s0` | ConvNeXt-T ImageNet, red base congelada | 86,53 % | 87,46 % | 87,03 % |
| `does-convnext-tiny-ft-noweights-s0` | ConvNeXt-T ft sin pesos por clase | 86,32 % | 86,56 % | 85,40 % |
| `does-convnext-tiny-ft-aug-s0` | ConvNeXt-T ft + espejos y giros 90° | 84,55 % | 86,30 % | 85,13 % |
| `does-convnext-tiny-ft-s1` | ConvNeXt-T ft, **semilla 1** | 85,82 % | 84,83 % | 83,46 % |
| `does-aug-s0` | I + espejos y giros en todas las clases | 67,31 % | 65,87 % | 64,30 % |
| `does-sqrt-s0` | I con muestreo raíz en vez de pesos | 70,05 % | 67,98 % | 67,84 % |
| `does-i-augrare-s0` | I + aumentación solo en E40 y E5H | 65,67 % | 61,59 % | 62,28 % |
| `does-i-augrare-sqrt-s0` | I + aumentación en raras + muestreo raíz | 69,92 % | 67,46 % | 66,94 % |

Referencias de las corridas del 11/12: I 68,22 %, ResNet18 ImageNet ft 77,75 %, ConvNeXt-T ImageNet ft (semilla 0) 88,43 %.

### Lectura

- **Variación entre semillas:** el mismo ConvNeXt-T ft dio 88,43 % (s0) y 85,82 % (s1), 2,6 puntos de diferencia. Con una sola semilla por configuración, las diferencias de 1 a 3 puntos no son concluyentes.
- **Lo que sí es claro:** el preentrenamiento en ImageNet aporta entre 15 y 20 puntos. ConvNeXt con la red base congelada (86,5 %) ya queda dentro del rango del ajuste fino completo.
- **CNN propias:** la CNN clásica chica (72,8 %) queda por encima del PreActResNet18 del experimento I (68,2 %). La mini ConvNeXt desde cero rinde mal (57,6 %).
- **Desbalance:** ninguna variante (aumentación, muestreo raíz, focal, aumentación en clases raras) mejora de forma clara al experimento I. Las diferencias quedan dentro del ruido de semilla.
- La validación (93–99 %) sigue muy por encima del test, como en las corridas anteriores.

Los pesos (`best.pt`) y las predicciones completas no están en Git.

## Modelo final: ensamble y TTA (14/12)

Regla fijada antes de mirar el test: cada agregado se adopta solo si mejora la accuracy de validación. Ninguno vuelve a entrenar. Se calcularon en la Mac a partir de `best.pt` y `predictions.csv`.

| Variante | Validación | Test (8.131 recortes) | ¿Se adopta? |
|---|---:|---:|---|
| ConvNeXt-T ft semilla 0 (`does-convnext-tiny-full-s0`) | 98,53 % | 88,43 % | referencia |
| ConvNeXt-T ft semilla 1 (`does-convnext-tiny-ft-s1`) | 98,72 % | 85,82 % | — |
| Media de las 2 semillas | 98,63 % ± 0,13 | 87,12 % ± 1,84 | — |
| **Ensamble de las 2 semillas** (promedio de probabilidades) | **98,86 %** | **89,01 %** | **sí** |
| Semilla 0 + TTA (8 simetrías) | 97,09 % | 88,29 % | no |

- **Ensamble:** en validación supera a las dos semillas, así que se adopta. En test da 89,01 %.
- **TTA:** en validación corrige 48 recortes y rompe 230, así que se descarta. En test corrige 244 y rompe 255. Los modelos se entrenaron sin giros.
- **Por foto (88 fotos, promedio de probabilidades):** el ensamble da 93,18 % (accuracy balanceada 92,33 %), contra 96,59 % de la semilla 0 sola. Son 3 fotos de diferencia. Con 88 fotos no es una diferencia confiable. La decisión se tomó por recorte, que es la unidad de la regla.
- El desvío entre semillas se estimó con solo 2 corridas.

## Tanda de semillas (14 y 15/12)

Misma receta que la semilla 0. Solo cambia `--seed`. Accuracy en el test oficial de 8.131 recortes. Desvío muestral (n−1). El slot 2 (ConvNeXt semilla 2 y ConvNeXt congelada con semillas 1 y 2) no se corrió porque la máquina estaba ocupada.

| Configuración | Semilla 0 | Semilla 1 | Semilla 2 | Media ± desvío |
|---|---:|---:|---:|---:|
| I (PreActResNet18, pesos inversos) | 68,22 % | 70,29 % | 65,04 % | 67,85 % ± 2,64 |
| IV (PreActResNet18, sin pesos) | 72,88 % | 70,93 % | 72,18 % | 72,00 % ± 0,99 |
| CNN propia (`texture_cnn`, pesos inversos) | 72,80 % | 67,53 % | 70,05 % | 70,13 % ± 2,64 |
| ConvNeXt-T ImageNet ft (2 semillas) | 88,43 % | 85,82 % | — | 87,12 % ± 1,84 |

Semilla 0 de I: corrida de referencia `does-i-full-cuda-s0-7fbf039`. Semillas 1 y 2: `does-i-s1`, `does-i-s2`, `does-iv-s1`, `does-iv-s2`, `does-texture-cnn-s1`, `does-texture-cnn-s2`.

### Lectura

- **IV − I (pareado por semilla):** +4,66, +0,64 y +7,14 puntos (media +4,15). IV gana en las 3 semillas: quitar los pesos por clase mejora la accuracy global. No dice nada del recall de E40 y E5H.
- **CNN propia − I:** +4,58, −2,76 y +5,01 puntos (media +2,28). No es concluyente: el signo cambia entre semillas y la media es menor que el desvío. La CNN propia (391k parámetros) rinde al menos como PreActResNet18 (11M).
- **ConvNeXt-T ft** queda unos 15 puntos por encima de las demás. La diferencia es mucho mayor que la variación entre semillas (1 a 2,6 puntos).
- Con una sola semilla, las diferencias de 1 a 3 puntos no son concluyentes.
