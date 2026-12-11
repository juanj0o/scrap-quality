# Experimento I de DOES · PreActResNet18 por recorte

La corrida `does-i-full-cuda-s0-7fbf039` obtuvo **68,22 % de accuracy** en 8.131 recortes del test oficial, **0,13 puntos porcentuales** por encima del 68,09 % publicado en la Tabla 6. El macro F1 de los ocho grados fue **65,52 %**. La comparación corresponde a una corrida con semilla 0 y selección del checkpoint en la validación del equipo. [Artículo de DOES](https://pmc.ncbi.nlm.nih.gov/articles/PMC10632433/)

## Protocolo

Se entrenó PreActResNet18 desde pesos aleatorios con recortes RGB de 256 × 256, nueve salidas (ocho grados y BG), 50 épocas, batch de 32 y semilla 0. Se usó Adam con LR 0,001, entropía cruzada con pesos inversos a la frecuencia y sin aumentación. El split tiene 92.821 recortes de entrenamiento, 12.702 de validación y 8.131 de test. La mejor accuracy de validación fue **94,80 %**, en la época **34**. Se evaluó ese checkpoint en el test al terminar el entrenamiento. [Manifiestos](../../manifests/does-v1/meta.json)

La corrida usó el commit de ejecución `7fbf03994c5ad2d2c1dd5bc2930a75bb805dde3b`, PyTorch 2.15.0+cu132 y una RTX 4090 en FP32. Entrenamiento y evaluación tardaron 59 min 21 s. La fuente fue el ZIP oficial de DOES v1.0, MD5 `6dcaf015ec78b47e58d382bbd57a49e6`. [Dataset](https://zenodo.org/records/8219163)

Desde la raíz de la copia del repositorio, con el entorno de entrenamiento instalado y el ZIP en la ruta indicada:

```bash
python -m scrap_quality.train --run-id does-i-full-cuda-s0-7fbf039 \
  --data data/does-v1/DOES.zip --manifest manifests/does-v1/tiles.csv \
  --model preact_resnet18 --labels with_bg --img-size 256 --batch-size 32 \
  --epochs 50 --device cuda --workers 4 --seed 0 --optimizer adam --lr 0.001 \
  --weight-decay 0 --loss ce --class-weights inverse --augment none --select-by accuracy
```

## Test oficial

| Grado | Recall | Recortes |
| --- | ---: | ---: |
| E1 | 42,14 % | 1.628 |
| E2 | 53,58 % | 642 |
| E3 | 92,36 % | 1.833 |
| E5H | 48,81 % | 717 |
| E6 | 90,93 % | 1.069 |
| E8 | 90,94 % | 927 |
| E40 | 22,35 % | 680 |
| EHRB | 79,84 % | 635 |

BG tiene una columna de predicción y cero ejemplos reales en test. Se verificó una predicción por cada recorte oficial y se volvió a cargar el checkpoint.

- [Configuración](does-i-full-cuda-s0-7fbf039/config.json) e [historial de las 50 épocas](does-i-full-cuda-s0-7fbf039/history.csv).
- [Métricas](does-i-full-cuda-s0-7fbf039/metrics.json), [matriz de confusión](does-i-full-cuda-s0-7fbf039/confusion-matrix.csv) y [verificación](does-i-full-cuda-s0-7fbf039/full-verification.json).

Los pesos y las predicciones por recorte están en el paquete de la corrida fuera de Git. El SHA-256 de `best.pt` es `9a3df1a7a1198d9c59861aab12feeb34b66d601f14b7ab59310a039a3a926ced`.
