# Diseño: clasificación visual de chatarra

## Intención

Construir un repo compartido para un proyecto de cátedra que compare clasificadores visuales de grado de chatarra en DOES y explore, por separado, la detección de cobre visible en SteelDS. El resultado debe poder explicarse y auditarse en un póster.

## Enfoques considerados

- Solo recortes: facilita la comparación publicada, pero no responde directamente por una pila.
- Solo fotos completas: se acerca a la decisión industrial, pero pierde la comparación directa.
- **Elegido: líneas paralelas de recortes y fotos completas**, con datos, particiones y registro comunes. SteelDS es una extensión independiente.

## Alcance de esta fase

Repo Git local, README de uso, estructura de trabajo, contrato experimental y utilidad mínima de métricas. Los datos, entrenamientos, modelos y demo funcional requieren fases posteriores e inspección de archivos reales. No se afirman mejoras de accuracy ni capacidad de detectar contaminación química.

## Decisiones

- Unidad y métrica siempre explícitas; macro F1 principal, accuracy y desempeño por clase complementarios.
- Partición por foto/grupo, nunca por recorte aislado; test solo para evaluación final.
- Fondo y clases deben quedar declarados antes de comparar con el artículo.
- Se registran variantes de desbalance, calibración y explicabilidad sin presentarlas como resultados hasta ejecutarlas.
- Cuatro frentes comparten identificadores y formato de predicciones.

