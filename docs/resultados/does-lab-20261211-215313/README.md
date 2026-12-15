# Campaña DOES del slot 2 · 11–12 de diciembre

Campaña desacoplada `does-lab-20261211-215313`, ejecutada en una RTX 4090 con el commit `86c6e50`. ConvNeXt Tiny y ResNet18 se inicializaron con ImageNet. Con semilla 0, ambos entrenaron 5 épocas con la base congelada y 45 con fine-tuning. La mejor época se eligió por accuracy de validación.

| Modelo | Mejor época | Accuracy | Macro F1 (8 grados) | Recall E40 | Recall E5H |
| --- | ---: | ---: | ---: | ---: | ---: |
| [ConvNeXt Tiny](does-convnext-tiny-full-s0/metrics.json) | 10 | 88,18 % | 89,13 % | 73,97 % | 86,33 % |
| [ResNet18](does-resnet18-ft-s0/metrics.json) | 46 | 78,03 % | 76,49 % | 41,76 % | 67,78 % |

La cola finalizó con código 0. Se verificaron los SHA-256 de los paquetes recuperados y se recalcularon las métricas con una predicción por cada uno de los 8.131 recortes oficiales. Los pesos, logs y predicciones por recorte se conservan fuera de Git. Cada archivo `SHA256SUMS` describe el paquete original, incluidos los artefactos externos.

La rama [`docs/resultados-lab-1212`](https://github.com/juanj0o/scrap-quality/tree/docs/resultados-lab-1212) reporta otra ejecución con los mismos IDs de corrida. Para atribuir una métrica, usar el identificador de campaña además del ID de corrida.
