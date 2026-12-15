# Comparación pareada por recorte de DOES

Comparamos las cuatro [corridas fijadas para el informe](registro-informe-does.md) sobre los mismos 8.131 recortes y sus 88 capturas. Las métricas se recalcularon desde las predicciones y coincidieron con los archivos de cada corrida.

| Modelo | Accuracy | Macro F1 | Accuracy balanceada | Recall E40 | Recall E5H |
| --- | ---: | ---: | ---: | ---: | ---: |
| PreActResNet18 (I) | 68,22 % | 65,52 % | 65,12 % | 22,35 % | 48,81 % |
| CNN propia | 72,62 % | 71,85 % | 70,21 % | 40,29 % | 71,27 % |
| ResNet18 fine-tuned | 78,03 % | 76,49 % | 75,77 % | 41,76 % | 67,78 % |
| ConvNeXt Tiny fine-tuned | 88,18 % | 89,13 % | 88,52 % | 73,97 % | 86,33 % |

## Aciertos recuperados y perdidos

Un error corregido es un recorte que el modelo de referencia clasificó mal y ConvNeXt acierta. Un error introducido es un recorte que la referencia acertó y ConvNeXt falla. Restar los errores introducidos de los corregidos da el cambio neto de aciertos.

| Comparación de ConvNeXt con | Subconjunto | Corregidos | Introducidos | Ambos fallan | Cambio neto | Diferencia e IC 95 % (pp) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| PreActResNet18 (I) | Todos | 1869 | 246 | 715 | +1623 | +19,96 [+16,08; +23,55] |
| PreActResNet18 (I) | E40 | 365 | 14 | 163 | +351 | +51,62 [+25,27; +71,69] |
| PreActResNet18 (I) | E5H | 276 | 7 | 91 | +269 | +37,52 [+31,17; +43,44] |
| CNN propia | Todos | 1533 | 268 | 693 | +1265 | +15,56 [+11,76; +19,38] |
| CNN propia | E40 | 251 | 22 | 155 | +229 | +33,68 [+14,13; +51,11] |
| CNN propia | E5H | 143 | 35 | 63 | +108 | +15,06 [-1,19; +31,03] |
| ResNet18 fine-tuned | Todos | 1084 | 259 | 702 | +825 | +10,15 [+7,22; +13,23] |
| ResNet18 fine-tuned | E40 | 243 | 24 | 153 | +219 | +32,21 [+13,58; +50,00] |
| ResNet18 fine-tuned | E5H | 161 | 28 | 70 | +133 | +18,55 [+8,23; +29,60] |

Los intervalos son percentiles de 10.000 remuestreos pareados de capturas, estratificados por grado. Se conserva el número de capturas de cada grado y se incluyen todos los recortes de cada captura seleccionada. Reflejan la variación del test por captura para estos checkpoints. E40 y E5H tienen siete capturas de test cada una.

## Cambios más frecuentes sobre todo el test

| Referencia | Predicción corregida → grado real | Grado real → error introducido |
| --- | --- | --- |
| PreActResNet18 (I) | E3 → E1 (533), E3 → E2 (221), E5H → E40 (204), E8 → E5H (162) | E3 → E2 (81), E3 → E1 (77), E2 → E3 (16), E1 → E3 (14) |
| CNN propia | E3 → E1 (447), E3 → E2 (218), E5H → E40 (163), E3 → EHRB (107) | E3 → E2 (78), E3 → E1 (64), E1 → E3 (20), E2 → E3 (20) |
| ResNet18 fine-tuned | E5H → E40 (180), E3 → E2 (170), E2 → E3 (140), E3 → E1 (121) | E1 → E3 (69), E3 → E1 (49), E3 → E2 (28), E2 → E3 (22) |

## Qué confusiones cambian en E40 y E5H

En las correcciones, la flecha va de la predicción incorrecta de la referencia al grado verdadero. En los errores introducidos, va del grado verdadero a la predicción incorrecta de ConvNeXt. La tabla muestra hasta cuatro cambios frecuentes por celda.

| Referencia | Grado real | Correcciones frecuentes | Errores introducidos frecuentes |
| --- | --- | --- | --- |
| PreActResNet18 (I) | E40 | E5H → E40 (204), E6 → E40 (71), E8 → E40 (50), E3 → E40 (26) | E40 → E6 (11), E40 → E8 (2), E40 → E2 (1) |
| PreActResNet18 (I) | E5H | E8 → E5H (162), E1 → E5H (30), E6 → E5H (29), E2 → E5H (24) | E5H → E40 (4), E5H → E6 (2), E5H → E3 (1) |
| CNN propia | E40 | E5H → E40 (163), E6 → E40 (67), E3 → E40 (21) | E40 → E6 (16), E40 → E8 (4), E40 → E2 (1), E40 → E5H (1) |
| CNN propia | E5H | E8 → E5H (52), E1 → E5H (29), E6 → E5H (25), E3 → E5H (15) | E5H → E3 (20), E5H → E40 (14), E5H → E8 (1) |
| ResNet18 fine-tuned | E40 | E5H → E40 (180), E6 → E40 (51), E3 → E40 (9), E8 → E40 (3) | E40 → E6 (19), E40 → E8 (4), E40 → E2 (1) |
| ResNet18 fine-tuned | E5H | E8 → E5H (58), E1 → E5H (45), BG → E5H (30), E3 → E5H (16) | E5H → E3 (12), E5H → E40 (11), E5H → E1 (2), E5H → E6 (2) |

## Errores que aún quedan en ConvNeXt

| Grado real | Aciertos / total | Destinos de error (hasta cuatro) |
| --- | ---: | --- |
| E1 | 1326 / 1628 | E3 (284), E2 (9), E8 (5), EHRB (4) |
| E2 | 570 / 642 | E3 (72) |
| E3 | 1592 / 1833 | E2 (117), E1 (108), E8 (8), EHRB (5) |
| E5H | 619 / 717 | E1 (31), E3 (25), E8 (16), E40 (16) |
| E6 | 1045 / 1069 | E8 (24) |
| E8 | 918 / 927 | E2 (4), E3 (3), E1 (2) |
| E40 | 503 / 680 | E6 (71), E5H (42), E3 (41), E8 (15) |
| EHRB | 597 / 635 | E1 (27), E3 (7), E8 (4) |

![Matrices de confusión normalizadas por clase real](matrices-confusion-informe.png)

Las matrices incluyen BG como salida posible. El test oficial contiene ocho grados con soporte y cero ejemplos reales de BG.
