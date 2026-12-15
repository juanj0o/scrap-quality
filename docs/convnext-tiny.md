# ConvNeXt Tiny en DOES

Esta variante evalúa ConvNeXt Tiny con pesos de ImageNet sobre los recortes del [Experimento I](resultados/experimento-i.md). Usa los mismos manifiestos, resolución de 256 × 256, nueve salidas, batch de 32, entropía cruzada con pesos inversos por clase y semilla 0. El entrenador selecciona el mejor checkpoint por accuracy de validación. Mantiene la normalización de ImageNet y el redimensionado del entrenador, sin aumentación.

La corrida completa entrena la capa de clasificación durante 5 épocas con Adam y LR 0,001. Después descongela toda la red durante 45 épocas con LR 0,0001. El LR de ambas etapas y la duración son decisiones de esta receta. La comparación con PreActResNet18 desde cero mide el cambio conjunto de arquitectura, inicialización y ajuste.

## Ejecutar desde la raíz del repositorio

1. Activá un entorno con las [dependencias de entrenamiento](como-entrenar.md#1-preparar-el-entorno). Para el laboratorio, ubicá el entorno, el ZIP oficial, la caché de Torch y las salidas en scratch. El ZIP de DOES v1.0 debe tener MD5 `6dcaf015ec78b47e58d382bbd57a49e6`. El entrenador pide los pesos `DEFAULT` de Torchvision y los descarga si faltan en la caché. Registrá con la corrida la versión y el nombre de esos pesos con `python -c 'import torchvision as tv; print(tv.__version__, tv.models.ConvNeXt_Tiny_Weights.DEFAULT.name)'`.
2. Ejecutá la prueba corta. Usa hasta 8 recortes por clase y split, entrena una época congelada y otra completa, y evalúa solo validación.

   ```bash
   TORCH_HOME="$HOME/scratch/work/cache/torch" bash configs/tiles/convnext-tiny.sh smoke \
     "$HOME/scratch/work/datasets/DOES.zip" "$HOME/scratch/work/scrap-quality/experiments"
   ```

3. Revisá `config.json` (modelo, `pretrained: true`, dispositivo y número de ejemplos), `history.csv` (etapas `frozen` y `full`) y `metrics.json` (solo `val`). La prueba carga datos en el proceso principal y la corrida completa usa cuatro workers. Confirmá la memoria disponible y el tiempo de la sesión antes de iniciar la corrida completa. Ajustá las rutas del ejemplo a las de tu entorno.

   ```bash
   TORCH_HOME="$HOME/scratch/work/cache/torch" bash configs/tiles/convnext-tiny.sh full \
     "$HOME/scratch/work/datasets/DOES.zip" "$HOME/scratch/work/scrap-quality/experiments"
   ```

El script usa CUDA por defecto. Podés seleccionar otro dispositivo con `DEVICE` y un intérprete con `PYTHON`. Los modos crean carpetas separadas, `does-convnext-tiny-smoke-s0` y `does-convnext-tiny-full-s0`. Para repetir un intento, elegí otra carpeta de salida y conservá los archivos del intento anterior.

## Evaluación

En el test oficial de 8.131 recortes, las referencias del Experimento I son 68,22 % de accuracy y 65,52 % de macro F1 sobre los ocho grados presentes (`test.macro_f1_present`). Revisá el recall de E40 y E5H y la matriz de confusión. Para comparar tiempos o latencia, usá el mismo dispositivo y protocolo de medición.
