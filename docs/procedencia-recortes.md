# Procedencia de los recortes y partición

Auditoría del ZIP oficial (MD5 6dcaf015ec78b47e58d382bbd57a49e6): los conteos coinciden exactamente con la Tabla 4. Detalle en docs/auditoria-does.md.

## Hallazgos

- Los nombres de los recortes (CLASE_n.png) no indican su foto: los autores renumeraron cada carpeta con un contador propio.
- Las imágenes raw son mitades de foto: la foto k de cada carpeta son las raw 2k-1 y 2k (izquierda y derecha).
- Los recortes de una misma foto están numerados en un bloque consecutivo, ordenado alfabéticamente por el índice original (_0, _1, _10, _100...).
- Las fotos de celular dan 108 recortes (4624x3468) o 70 (4032x3024), lo que confirma que tilecrop.py usa 339 px como paso.
- Parte de las fotos está rotada 90° entre los recortes y las raw (orientación EXIF).
- El test no tiene frames de dron; el train sí, al final de varias clases. Para muchos de esos frames no hay raw correspondiente.

## Método

scripts/link_all.py busca cada recorte dentro de las raw de su clase con template matching (OpenCV, TM_CCOEFF_NORMED) a 3 escalas y 4 rotaciones, aprovechando que los bloques son consecutivos. Score mínimo para aceptar: 0,85. Resultado por grupo en links/.

## Partición (scripts/make_manifests.py)

- Test: oficial, intacto. Todos sus recortes quedan vinculados a su foto.
- Validación: 15% de las fotos de celular de train por clase (mínimo 1), con todos sus recortes y sus dos raw. Semilla 0.
- Train: el resto, incluidos frames de dron, recortes sin vínculo seguro y BG. Validación contiene solo grupos identificados. La [auditoría de particiones](resultados/auditoria-particiones-informe.md) comprueba el solapamiento entre los grupos registrados y documenta el límite de los recortes sin vínculo.
- Recortes: 96.155 vinculados con seguridad, 83 por hueco entre recortes de la misma foto, 2.091 de dron y 15.325 sin vínculo (casi todos de dron).
- Validación chica en EHRB (2 fotos), E40 (1) y E5H (1): las métricas por clase en validación son ruidosas.
