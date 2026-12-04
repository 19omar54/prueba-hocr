"""Análisis geométrico de la página: inclinación, filas, bloques y columnas."""
from __future__ import annotations

from collections import defaultdict
from statistics import median

import numpy as np
from sklearn.cluster import DBSCAN

from .ocr_io import Word

MAX_ABS_SLOPE = 0.05  # pendientes mayores no son inclinación de escaneo sino ruido


def estimate_skew(words: list[Word]) -> float:
    """Estima la inclinación de la hoja (pendiente dy/dx).

    Para cada línea OCR con 3+ palabras ajusta una recta (mínimos cuadrados)
    entre el centro x y el centro y de sus palabras; la mediana de las
    pendientes es robusta a líneas mal segmentadas. Es el equivalente, sobre
    coordenadas, a un deskew por transformada de Hough con OpenCV.
    """
    by_line: dict[str, list[Word]] = defaultdict(list)
    for word in words:
        by_line[word.line_id].append(word)

    slopes = []
    for line_words in by_line.values():
        if len(line_words) < 3:
            continue
        xs = np.array([w.xc for w in line_words])
        ys = np.array([w.yc for w in line_words])
        if np.ptp(xs) < 1:
            continue
        slope = np.polyfit(xs, ys, 1)[0]
        if abs(slope) < MAX_ABS_SLOPE:
            slopes.append(slope)
    return float(median(slopes)) if slopes else 0.0


def apply_deskew(words: list[Word], slope: float) -> None:
    """Calcula ``y_adj``: la coordenada vertical como si la hoja estuviera derecha."""
    for word in words:
        word.y_adj = word.yc - slope * word.xc


def group_rows(words: list[Word], tolerance: float) -> list[list[Word]]:
    """Agrupa palabras en filas visuales según su centro vertical corregido.

    Recorre las palabras ordenadas por ``y_adj`` y abre una fila nueva cuando
    la distancia al promedio de la fila actual supera ``tolerance``.
    """
    rows: list[list[Word]] = []
    centers: list[float] = []
    for word in sorted(words, key=lambda w: w.y_adj):
        if rows and abs(word.y_adj - centers[-1]) <= tolerance:
            rows[-1].append(word)
            centers[-1] = float(np.mean([w.y_adj for w in rows[-1]]))
        else:
            rows.append([word])
            centers.append(word.y_adj)
    return [sorted(row, key=lambda w: w.x0) for row in rows]


def cluster_1d(values: list[float], eps: float) -> list[int]:
    """Agrupa valores 1-D con DBSCAN (no requiere conocer el número de grupos).

    Devuelve la etiqueta de grupo de cada valor, numerada de izquierda a derecha.
    """
    if not values:
        return []
    data = np.array(values, dtype=float).reshape(-1, 1)
    raw = DBSCAN(eps=eps, min_samples=1).fit_predict(data)
    order = sorted(set(raw), key=lambda label: data[raw == label].mean())
    remap = {label: rank for rank, label in enumerate(order)}
    return [remap[label] for label in raw]


def cluster_centers(values: list[float], labels: list[int]) -> list[float]:
    """Centro (media) de cada grupo devuelto por :func:`cluster_1d`."""
    groups: dict[int, list[float]] = defaultdict(list)
    for value, label in zip(values, labels):
        groups[label].append(value)
    return [float(np.mean(groups[k])) for k in sorted(groups)]
