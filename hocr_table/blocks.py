"""Detección de bloques lado a lado y de columnas de importes."""
from __future__ import annotations

import bisect

from .layout import cluster_1d, cluster_centers
from .tokens import ALPHA_RE, Token


def find_block_boundaries(rows: list[list[Token]]) -> list[float]:
    """Detecta bloques lado a lado (p. ej. Activo a la izquierda, Pasivo a la derecha).

    Hay un bloque nuevo cuando aparecen conceptos (texto) a la derecha de una
    columna de importes. Funciona para cualquier número de bloques.

    Returns:
        Coordenadas x donde empieza cada bloque después del primero.
    """
    amounts = [t for r in rows for t in r if t.kind == "amount"]
    words = [t for r in rows for t in r if t.kind == "text" and ALPHA_RE.search(t.text)]
    boundaries: list[float] = []
    while True:
        last = boundaries[-1] if boundaries else float("-inf")
        block_amounts = [t.x0 for t in amounts if t.x0 > last]
        if not block_amounts:
            break
        candidates = [t.x0 for t in words if t.x0 > min(block_amounts)]
        if not candidates:
            break
        boundaries.append(min(candidates))
    return boundaries


def block_of(token: Token, boundaries: list[float]) -> int:
    """Índice del bloque al que pertenece un token según su posición horizontal."""
    return bisect.bisect_right(boundaries, token.x0)


def split_by_block(rows: list[list[Token]], boundaries: list[float]) -> list[list[Token]]:
    """Todos los tokens de la página agrupados por bloque."""
    blocks: list[list[Token]] = [[] for _ in range(len(boundaries) + 1)]
    for row in rows:
        for token in row:
            blocks[block_of(token, boundaries)].append(token)
    return blocks


def assign_columns(tokens: list[Token], eps: float) -> int:
    """Asigna columna a los importes de un bloque (DBSCAN sobre el borde derecho).

    Los números se alinean a la derecha, así que x1 es la coordenada estable.
    Después se "promueven" a importe los enteros sin separadores (p. ej. "843")
    que caen alineados en una columna; el resto se trata como texto.

    Returns:
        Número de columnas del bloque.
    """
    amounts = [t for t in tokens if t.kind == "amount"]
    if not amounts:
        return 0
    x1s = [t.x1 for t in amounts]
    labels = cluster_1d(x1s, eps)
    for token, label in zip(amounts, labels):
        token.column = label
    centers = cluster_centers(x1s, labels)

    for token in tokens:
        if token.kind == "int":
            distances = [abs(token.x1 - c) for c in centers]
            best = min(range(len(centers)), key=distances.__getitem__)
            if distances[best] <= eps:
                token.kind, token.column = "amount", best
            else:
                token.kind = "text"
    return len(centers)


def amount_zone_start(tokens: list[Token]) -> float:
    """Punto medio entre el margen de los conceptos y la primera columna de importes.

    Lo que queda a la derecha de este punto pertenece a la "zona de importes";
    sirve para reconocer el ruido del OCR junto a los números.
    """
    texts = [t.x0 for t in tokens if t.kind == "text" and ALPHA_RE.search(t.text)]
    numbers = [t.x0 for t in tokens if t.kind == "amount"]
    if not numbers:
        return float("inf")
    left = min(texts) if texts else 0.0
    return (left + min(numbers)) / 2
