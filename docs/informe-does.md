# Clasificación visual de grados de chatarra en DOES

**Visión Artificial · Universidad de San Andrés**

Justina Decunto, Federico Bignone, Julia Pantin y Juan José Sánches

## Resumen

Evaluamos la clasificación supervisada de ocho grados de chatarra en DOES, primero reproduciendo las cinco condiciones del artículo y luego comparando arquitecturas, transferencia y estrategias contra el desbalance. Sobre los mismos 8.131 recortes oficiales, ConvNeXt Tiny ajustada desde ImageNet obtuvo **88,18 % de accuracy** y **89,13 % de macro F1**, frente a **78,03 %** y **76,49 %** de ResNet18 adaptada con la misma receta. El análisis pareado muestra que ConvNeXt recuperó 1.084 aciertos y perdió 259 respecto de ResNet18. Ambas formas de agregar sus predicciones dieron **87 de 88 fotos correctas**. Esta evaluación usa una semilla por configuración principal y el conjunto oficial de DOES.

## 1. Pregunta y datos

Estudiamos si adaptar una arquitectura preentrenada mejora la clasificación por recorte, particularmente en los grados poco representados E40 y E5H, y si esa mejora se mantiene al decidir el grado de una foto. El test oficial de DOES contiene ocho grados de chatarra. El fondo (BG) aparece en el entrenamiento de los modelos por recorte. Las imágenes `raw` son mitades de una captura y forman una unidad distinta de la foto agrupada.

| Partición | Recortes de 256 × 256 | Imágenes raw |
| --- | ---: | ---: |
| Entrenamiento | 92.821 | 5.708 |
| Validación | 12.702 | 312 |
| Test oficial | 8.131 | 176 |

Se asignaron recortes a capturas mediante correspondencia por plantillas y se formó la validación agrupando por captura. La auditoría constató que ningún grupo registrado cruza particiones y que las 8.307 rutas PNG del test coinciden con las del ZIP. La búsqueda por tamaño y CRC del ZIP tampoco encontró candidatos a duplicados byte a byte entre splits. **15.325 recortes de entrenamiento quedaron sin grupo registrado**, y E40 y E5H tienen **una sola captura de validación cada uno**. La cobertura incompleta de la procedencia limita el control de solapamiento visual. [Procedencia](procedencia-recortes.md) · [Auditoría y soporte por grado](resultados/auditoria-particiones-informe.md)

## 2. Protocolo experimental

Usamos 50 épocas, batch 32, semilla 0 y Adam con LR inicial 0,001. Elegimos el mejor checkpoint por accuracy de validación. El experimento I implementa PreActResNet18 desde cero y entropía cruzada con ponderación inversa a la frecuencia. II y III comparten un modelo entrenado en imágenes raw con ocho salidas. IV quita la ponderación y V inicializa ResNet50 con ImageNet y ajusta toda la red desde la primera época.

La comparación principal usa la misma receta de ajuste para ResNet18 y ConvNeXt Tiny: pesos de ImageNet, cinco épocas con la red base congelada, 45 con toda la red entrenable y LR de 0,0001 en la segunda etapa. Usamos los checkpoints de una sola campaña trazable para cada configuración principal. El registro documenta los modelos, las fuentes y los otros controles de focal loss, aumentación y muestreo. Reportamos macro F1 y accuracy balanceada sobre los ocho grados con soporte en el test. [ConvNeXt, Liu et al.](https://arxiv.org/abs/2201.03545) · [Ficha de reproducción](ficha-reproduccion.md) · [Registro de configuraciones y artefactos](resultados/registro-informe-does.md)

## 3. Resultados por recorte e imagen raw

### Reimplementación I–V

| Experimento | Evaluación | Artículo | Esta reimplementación |
| --- | --- | ---: | ---: |
| I | Recortes → recortes | 68,09 % | 68,22 % |
| II | Raw → recortes | 28,93 % | 35,40 % |
| III | Raw → raw | 43,18 % | 71,59 % |
| IV | Recortes → recortes, sin pesos por clase | 64,57 % | 72,88 % |
| V | ResNet50 ImageNet, recortes → recortes | 59,20 % | 75,14 % |

Son **accuracies**. La referencia publicada es la Tabla 6 del [artículo de DOES](https://pmc.ncbi.nlm.nih.gov/articles/PMC10632433/). Las diferencias de implementación, partición de validación y selección del checkpoint deben tenerse en cuenta al interpretar las diferencias con el artículo. II y III usan el mismo checkpoint y difieren en la unidad de test. [Verificación de II–V y focal](resultados/verificacion-corridas-federico.json)

### Comparación de modelos en el test oficial de recortes

Además de I–V, evaluamos seis variantes sobre el mismo test de recortes. V1 usa una CNN propia, V2 ajusta ResNet18 desde ImageNet, V3 ajusta ConvNeXt Tiny desde ImageNet, V4 usa focal loss, V5 aplica aumentación dirigida y V6 combina aumentación con muestreo raíz y pérdida sin pesos de clase. [Configuraciones y métricas](resultados/registro-informe-does.md#tabla-2-comparación-por-recorte)

| Modelo | Accuracy | Macro F1 | Accuracy balanceada | Recall E40 | Recall E5H |
| --- | ---: | ---: | ---: | ---: | ---: |
| PreActResNet18 (I) | 68,22 % | 65,52 % | 65,12 % | 22,35 % | 48,81 % |
| CNN propia | 72,62 % | 71,85 % | 70,21 % | 40,29 % | 71,27 % |
| ResNet18 fine-tuned | 78,03 % | 76,49 % | 75,77 % | 41,76 % | 67,78 % |
| **ConvNeXt Tiny fine-tuned** | **88,18 %** | **89,13 %** | **88,52 %** | **73,97 %** | **86,33 %** |

Frente a ResNet18, ConvNeXt ganó **825 aciertos netos**, equivalentes a **10,15 puntos porcentuales** de accuracy. El intervalo al 95 % por remuestreo pareado y estratificado de capturas fue **7,22 a 13,23 puntos** para la diferencia de estos checkpoints. En E40 recuperó 243 aciertos e introdujo 24 errores, principalmente recuperando E40 que la referencia enviaba a E5H. En E5H recuperó 161 aciertos e introdujo 28 errores. Las confusiones E1–E3 y E40→E6 permanecen entre los errores a examinar.

Focal loss dio 67,88 % de accuracy frente a 68,22 % de I. La aumentación dirigida a E40/E5H manteniendo pesos inversos dio 66,87 %. Su combinación con muestreo raíz sin pesos dio 72,54 % y mejoró E5H, con caída de recall de E40 a 15,88 %. El cambio conjunto de muestreo y pesos de clase limita la atribución de ese resultado a un solo componente. [Variantes completas](resultados/registro-informe-does.md) · [Conteos por recorte e intervalos](resultados/comparacion-pareada-informe.md) · [Métricas por grado](resultados/metricas-por-grado-informe.csv)

![Matrices de confusión normalizadas por grado real](resultados/matrices-confusion-informe.png)

Las accuracies de validación superaron a las del test en los cuatro modelos. La brecha fue de 26,58 puntos en I, 23,13 en la CNN propia, 20,01 en ResNet18 y 10,65 en ConvNeXt. La composición de los datos, el número de capturas y la selección por validación afectan esa comparación. [Curvas de aprendizaje](resultados/curvas-aprendizaje-informe.png)

## 4. Resultados por foto

Agregamos los mismos 8.131 recortes en 88 capturas mediante promedio de probabilidades y voto mayoritario. Cada captura cuenta una vez. Esta evaluación conserva las fotos agrupadas como unidad y se reporta por separado de las 176 imágenes raw del experimento III.

| Modelo | Promedio de probabilidades | Voto mayoritario |
| --- | ---: | ---: |
| PreActResNet18 (I) | 65/88 · 73,86 % | 66/88 · 75,00 % |
| CNN propia | 72/88 · 81,82 % | 72/88 · 81,82 % |
| ResNet18 fine-tuned | 78/88 · 88,64 % | 77/88 · 87,50 % |
| ConvNeXt Tiny fine-tuned | **87/88 · 98,86 %** | **87/88 · 98,86 %** |

ConvNeXt acertó las siete fotos E40 y las siete E5H. Su único error fue `TEST/E3/8`, clasificada como E1 por ambos modelos ajustados. Cada foto equivale a 1,14 puntos de accuracy, por lo que los conteos acompañan a los porcentajes. [Tabla por foto y métricas por método](resultados/evaluacion-por-foto-informe.md)

## 5. Interpretación de errores y representaciones

Aplicamos Grad-CAM y LayerCAM a los mismos recortes y al mismo grado objetivo en ResNet18 y ConvNeXt. Incluimos un E40 recuperado, un error compartido E40→E6, un error nuevo de ConvNeXt del mismo tipo y dos recortes de `TEST/E3/8`. Los mapas muestran dónde hay contribuciones positivas al score de la clase objetivo. La escala se normaliza por panel y la selección de casos es descriptiva. [Figura comparativa](resultados/comparacion-cam-informe.png) · [Método e IDs](resultados/comparacion-cam-informe.md)

Se extrajeron los vectores de entrada al clasificador de los dos modelos ajustados, con los mismos **768 recortes de 88 capturas** (96 por grado). Se muestreó alternando capturas dentro de cada grado, con semilla 0. Aplicamos normalización L2 y ajustamos cada proyección a dos dimensiones por modelo. Usamos PCA con SVD completa, y t-SNE con inicialización PCA, semilla 0, perplejidad 30 y 1.000 iteraciones. Cada proyección tiene sus propios ejes. [t-SNE, van der Maaten y Hinton](https://www.jmlr.org/papers/v9/vandermaaten08a.html)

La **pureza de vecinos** es la fracción de los diez vecinos coseno más cercanos de otras capturas que comparten el grado real. Se calcula en los vectores originales normalizados. En esta muestra, para **E40** subió de **87,9 % a 99,4 %** y para **E5H**, de **71,6 % a 97,0 %**, al pasar de ResNet18 a ConvNeXt. E3 mejoró de 63,0 % a 68,3 % y conserva mezcla local con E2 y E1. Estos resultados son exploratorios y condicionados a la muestra balanceada; cuantifican separación local, mientras que el desempeño predictivo se calcula sobre todo el test.

![PCA y t-SNE sobre los mismos recortes](resultados/proyecciones-representaciones-informe.png)

## 6. Costo de inferencia

Medimos el forward en el mismo **Apple M4 Max, GPU MPS, FP32**. Los tres modelos usaron los mismos 32 recortes de 256 × 256 y, en batch 1, el primero de esos recortes. Hicimos ocho pasadas de calentamiento por combinación y dos adicionales al inicio de cada ronda. Medimos 60 pasadas por combinación, sincronizando MPS y alternando el orden de los modelos en tres rondas. Las cifras son **milisegundos por imagen**, mediana e intervalo intercuartílico. Las entradas ya estaban en la GPU, así que la medida cubre el forward sincronizado.

| Modelo | Batch 1 | Batch 32 |
| --- | ---: | ---: |
| CNN propia | 1,12 [1,06–1,13] | 0,59 [0,56–0,62] |
| ResNet18 | 2,95 [2,91–3,04] | 0,64 [0,64–0,66] |
| ConvNeXt Tiny | 5,53 [5,47–5,57] | 2,87 [2,73–2,95] |

En batch 1, ConvNeXt tardó cerca de **1,9 veces** lo que ResNet18 en este equipo. La CNN propia obtuvo la menor latencia en ambos tamaños de lote. Batch 32 expresa tiempo amortizado por imagen dentro del lote. El costo operativo también depende de la lectura, el preprocesamiento y el dispositivo de despliegue.

## 7. Discusión y conclusión

En la comparación principal, ConvNeXt Tiny obtuvo mayor accuracy y macro F1 por recorte que ResNet18 bajo el mismo protocolo de ajuste y conservó la ventaja por foto. La contribución al recall de E40 y E5H es relevante para este conjunto desbalanceado. La CNN propia ofrece una referencia de menor costo para evaluar el intercambio entre calidad y latencia.

Las cifras describen los checkpoints evaluados y una semilla por configuración principal. Los intervalos de remuestreo caracterizan la sensibilidad a las capturas de este test. La incertidumbre entre entrenamientos requiere variar semillas bajo condiciones emparejadas. La cobertura incompleta de procedencia en train, las pocas capturas raras y el uso del test de DOES limitan la extrapolación a nuevas plantas o cámaras. El resultado por foto es una clasificación de grado de la pila observada.

## Anexo de verificación

- [Paquetes de corridas y pasos para repetir la evaluación](reproducir-resultados.md).
- [Registro de corridas, unidades, checkpoints y métricas](resultados/registro-informe-does.md).
- [Auditoría de particiones y selección de checkpoint](resultados/auditoria-particiones-informe.md).
- [Verificación de los archivos de Federico](resultados/verificacion-corridas-federico.json).
- [Muestra y coordenadas PCA/t-SNE](resultados/proyecciones-coordenadas.csv), [pureza de vecinos](resultados/proyecciones-vecinos-informe.json) y [mediciones de latencia](resultados/latencia-informe.json).
- [Guía para ejecutar las colas en laboratorio](corridas-slot-1-y-2.md). Los pesos y las predicciones completas se conservan en las carpetas de campaña fuera de Git.
