# Repo inicial Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Crear un repositorio local usable por cuatro frentes con un protocolo reproducible para recortes y pilas.

**Architecture:** Un paquete Python pequeño contiene métricas compartidas. README y documentos fijan el contrato de datos y experimentos; configuraciones separadas representan las tres tareas.

**Tech Stack:** Git, Python 3.10+, pytest, Markdown.

**Spec:** `docs/superpowers/specs/2026-11-27-scrap-quality-design.md`

## Global Constraints

- Datos y corridas grandes fuera de Git.
- No afirmar resultados sin corridas verificables.
- Separar recortes, pilas y cobre en métricas y protocolos.

## Review Focus

- Etiquetas desconocidas deben fallar explícitamente en métricas.
- Métricas deben incluir clases declaradas aunque no se predigan.
- El README debe impedir fuga de recortes de una misma foto entre splits.
- La comparación publicada debe condicionar unidad, clases y test.
- SteelDS debe mantenerse separado por tarea y secuencia.

### Task 1: Contrato y documentación

**Files:** `README.md`, `.gitignore`, `data/README.md`, `experiments/README.md`, `configs/*/README.md`, `demo/README.md`, diseño.

- [x] Documentar propósito, fuentes, estado y límites.
- [x] Documentar estructura, instalación, splits, métricas, registros y responsabilidades.
- [x] Excluir datos, pesos y corridas locales de Git.

### Task 2: Métricas compartidas mínimas

**Files:** `pyproject.toml`, `src/scrap_quality/evaluation.py`, `tests/test_evaluation.py`.

**Interface:** `classification_metrics(y_true: list[str], y_pred: list[str], labels: list[str]) -> dict`.

- [x] Probar macro F1 con clase no predicha y rechazo de etiqueta desconocida.
- [x] Implementar accuracy, macro F1 y métricas por clase.
- [x] Ejecutar la suite y comprobar resultado (`PYTHONPATH=src python3 -m pytest -q`: 2 passed).

### Task 3: Verificación del repo

**Files:** repo completo.

- [x] Comprobar tests por importación desde `src` (instalación editable pendiente de comprobar).
- [x] Revisar `git status` y archivos rastreables; comprobar reglas de ignorados para datos, corridas y pesos.

