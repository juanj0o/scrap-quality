# Diseño: clasificación visual de chatarra

## Intención

Construir un repo compartido para un proyecto de cátedra que **primero reproduzca los experimentos I–V del artículo de DOES y después intente mejorarlos**. La clasificación por foto completa es una extensión con otra unidad de evaluación; la detección de cobre visible en SteelDS es independiente. Los resultados deben poder explicarse y auditarse en un póster.

## Enfoques considerados

- Solo recortes: facilita la comparación publicada, pero no responde directamente por una pila.
- Solo fotos completas: se acerca a la decisión industrial, pero pierde la comparación directa.
- **Enfoque actualizado: reproducción I–V antes de mejoras**, seguida por clasificación de fotos completas con datos y registro comunes. SteelDS es una extensión independiente. Esta prioridad corrige el orden inicial de líneas paralelas.

## Alcance de esta fase

Repo Git local, README de uso, estructura de trabajo, contrato experimental y utilidad mínima de métricas. Los datos, entrenamientos, modelos y demo funcional requieren fases posteriores e inspección de archivos reales. No se afirman mejoras de accuracy ni capacidad de detectar contaminación química.

## Decisiones

- Unidad y métrica siempre explícitas; accuracy del test oficial para contrastar I–V con el artículo, macro F1 y desempeño por clase como análisis complementarios. En mejoras posteriores, macro F1 es la métrica de selección propuesta.
- Partición por foto/grupo, nunca por recorte aislado; test solo para evaluación final.
- Fondo y clases deben quedar declarados antes de comparar con el artículo. Su código de validación no está publicado; documentar decisiones de reimplementación y límites de fidelidad.
- Se registran variantes de desbalance, calibración y explicabilidad sin presentarlas como resultados hasta ejecutarlas.
- Cuatro frentes comparten identificadores y formato de predicciones.

