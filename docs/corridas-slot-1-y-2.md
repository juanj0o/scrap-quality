# Corridas de DOES en los dos slots

| Slot | Cola |
| --- | --- |
| 1 | IV, V, focal y II/III |
| 2 | Smoke de ConvNeXt Tiny, ConvNeXt Tiny completo y ResNet18 fine-tuned |

II y III entrenan una sola PreActResNet18, con ocho clases porque el conjunto `raw` carece de ejemplos BG. `metrics.json` identifica el test `raw` como `test` (III) y el test por recortes como `test_tiles` (II). Ambos salen del mismo `best.pt`. Esta elección de ocho salidas queda registrada en la configuración.

## Iniciar desde el Mac

Conectá la VPN, asegurate de que hay lugar para las conexiones de coordinación y situate en la raíz de `scrap-quality`. El coordinador requiere Python 3.12 o superior. Pasá en `--until` el fin real de la sesión supervisada, en hora argentina. El ejemplo usa una sesión que termina a las 21:30.

```bash
python3 scripts/does_lab_queues.py --data "$HOME/Downloads/DOES.zip" --until '2026-12-11 21:30' --preflight
```

La consulta confirma los hostnames, GPU, procesos de GPU, CPU, RAM y scratch. Con ambos slots disponibles, ejecutá en el Mac:

```bash
caffeinate -is python3 scripts/does_lab_queues.py --data "$HOME/Downloads/DOES.zip" --until '2026-12-11 21:30'
```

El coordinador transfiere el commit exacto, comprueba el ZIP en cada slot e intenta descargarlo de Zenodo si falta. Reutiliza el entorno CUDA de DOES cuando está disponible. Si el slot carece de acceso a Zenodo, la transferencia del ZIP se prepara antes de arrancar su cola. Con `--slots 2` se puede iniciar solo el slot 2, y con `--weights` se puede aprovisionar una caché local de pesos de ImageNet. En cada host inicia una sesión tmux con una cola secuencial. Consulta los slots y transfiere las corridas de a una para no sumar conexiones paralelas. Cada trabajador necesita contacto reciente con el coordinador y tiene un límite de ejecución 15 minutos antes de la hora indicada. Si una corrida no entra en la ventana, queda registrada como pospuesta.

Los resultados llegan corrida por corrida a `experiments/does-lab-<fecha>/<run_id>/`. Cada carpeta incluye `config.json`, `history.csv`, `metrics.json`, `predictions.csv`, `best.pt`, el log y los checksums. La campaña deja también el commit y los hostnames. Mantené el coordinador abierto mientras supervisás la sesión. Los resultados grandes quedan en `experiments/`, fuera de Git, listos para extraer un resumen versionado.
