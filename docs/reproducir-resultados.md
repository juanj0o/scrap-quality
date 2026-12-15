# Reproducir los resultados de DOES

El informe y sus figuras se pueden revisar directamente en GitHub. Los CSV, la configuración y los pesos de las diez corridas de referencia están en Google Drive, con acceso para el equipo. El dataset se obtiene por separado de la fuente oficial. [Informe de DOES](informe-does.md) · [Registro de corridas](resultados/registro-informe-does.md) · [DOES v1.0](https://zenodo.org/records/8219163)

## Recalcular las tablas sin entrenar

1. Durante la revisión, usá `git clone --branch exp/does-lab-queues https://github.com/juanj0o/scrap-quality.git`. Después del merge, el clon por defecto incluye los resultados.
2. Descargá [`does-resultados-v1.zip`](https://drive.google.com/file/d/1mUwIZ3jqiVpSuSPeGeBlg6hgoVjHNxNr/view?usp=drivesdk) y guardalo en la raíz del clon. Incluye `config.json`, `history.csv`, `metrics.json` y `predictions.csv` por corrida. II y III reutilizan la misma carpeta.
3. Desde la raíz del clon, verificá el archivo y extraelo. El comando de agregación usa solo Python y los CSV.

```bash
printf '%s\n' '89774535da6358273850d9cf2939d10799105c62efc0a1064c6ce92a0817463d  does-resultados-v1.zip' | shasum -a 256 -c
unzip -n does-resultados-v1.zip
PYTHONPATH=src python3 -m scrap_quality.aggregate experiments/does-convnext-tiny-full-s0
```

La última línea debe informar 88 fotos y accuracy 0,9886 con promedio de probabilidades y con voto mayoritario. Se escriben `pile_metrics.json` y `pile_predictions.csv` en la carpeta de la corrida.

El [notebook](../notebooks/TPF_resultados.ipynb) muestra la tabla I–V y las métricas de los cuatro modelos, y recalcula la agregación a partir de los CSV. Para correrlo localmente, instalá `python -m pip install -e '.[notebook]'` en el entorno del proyecto y elegí ese kernel. En Colab, subí el paquete a `/content/does-resultados-v1.zip` y usá `BRANCH = "exp/does-lab-queues"` mientras el PR siga en revisión.

## Recuperar los checkpoints

Descargá las cinco partes del paquete de pesos. [Parte 1](https://drive.google.com/file/d/1TDPTp71-efbMiZdyPe0tAA_PMDPnxgSc/view?usp=drivesdk) · [Parte 2](https://drive.google.com/file/d/1hFwVgTgpGmEpGUy7uvhLNZHoNGd0kZcB/view?usp=drivesdk) · [Parte 3](https://drive.google.com/file/d/1XoonEe5YoMtmxAW8N8AU_fES9dcyNKMH/view?usp=drivesdk) · [Parte 4](https://drive.google.com/file/d/10DJ7nzfaaIjkDWAOk4ugHEGuJRJJ5DJn/view?usp=drivesdk) · [Parte 5](https://drive.google.com/file/d/14LFeXWlQlhzZx65HoljRrITFemsfIYbG/view?usp=drivesdk)

Guardá las cinco partes en la raíz del clon. Unilas en orden, verificá el SHA-256 y extraé los archivos en las mismas carpetas que los CSV.

```bash
cat does-checkpoints-v1.zip.00[1-5] > does-checkpoints-v1.zip
printf '%s\n' '426610f63b63961c97341b0508c5d4bec2651947900674aade96e1e373eaf265  does-checkpoints-v1.zip' | shasum -a 256 -c
unzip -n does-checkpoints-v1.zip
```

El ZIP contiene los diez `best.pt` de la selección del informe. Para volver a calcular mapas sobre imágenes, ubicá el ZIP oficial en `data/does-v1/DOES.zip`, instalá las dependencias de entrenamiento y seguí la guía de explicabilidad. Los archivos publicados del informe documentan por separado la selección de casos CAM, las proyecciones y el protocolo de latencia. [Guía de entrenamiento](como-entrenar.md) · [Casos CAM](resultados/comparacion-cam-informe.md)
