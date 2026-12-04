"""Validación contable de la tabla reconstruida.

Un estado financiero trae su propia "prueba de integridad": los totales deben
ser la suma de sus partidas. Aquí se aprovecha para:

* verificar que la reconstrucción (y el OCR) sean correctos;
* señalar renglones que no cuadran para revisión humana.

La validación no modifica la tabla: solo devuelve un estado por renglón.

Se soportan totales en la misma columna y totales "en escalera" (sub-columnas a
la izquierda que se suman en la columna de la derecha), ya sea con las partidas
arriba del total o debajo (encabezado que agrupa partidas).
"""
from __future__ import annotations

import re

import pandas as pd

from .config import LABEL_COLUMN, TOTAL_TOLERANCE

TOTAL_LABEL_RE = re.compile(r"^(total|suma|subtotal)\b", re.IGNORECASE)
NEGATIVE_LABEL_RE = re.compile(r"\bmenos\b", re.IGNORECASE)


def validate_totals(df: pd.DataFrame, tolerance: float = TOTAL_TOLERANCE) -> list[str]:
    """Verifica los totales de la tabla.

    Returns:
        Un estado por renglón: ``"OK"`` (total que cuadra), ``"REVISAR: <col>"``
        (total que no cuadra) o ``""`` (partida normal).

    Args:
        df: tabla reconstruida. ``df.attrs['value_columns']`` lista las columnas
            numéricas de izquierda a derecha y ``df.attrs['periods']`` indica si
            son periodos independientes (2019, 2018: cada uno se valida por
            separado) o sub-columnas de un mismo periodo (importe_1..n: se
            admiten totales en escalera).
        tolerance: diferencia máxima aceptada (redondeo en cifras en miles).
    """
    columns: list[str] = df.attrs["value_columns"]
    nested = not df.attrs["periods"]
    status: dict[int, list[str]] = {}
    verified: set[tuple[int, int]] = set()

    blocks = df["block"] if "block" in df else pd.Series(0, index=df.index)
    for positions in df.groupby(blocks, sort=False).indices.values():
        _validate_block(df, list(positions), columns, nested, tolerance, verified, status)
    return [_summarize(status.get(i, []), columns) for i in range(len(df))]


def _cells(df: pd.DataFrame, row: int, columns: list[str], only: int | None = None) -> list[tuple[int, float]]:
    """Celdas con valor de un renglón como (índice de columna, valor)."""
    return [
        (c, float(df.at[row, name]))
        for c, name in enumerate(columns)
        if pd.notna(df.at[row, name]) and (only is None or c == only)
    ]


def _signed(df: pd.DataFrame, row: int, value: float) -> float:
    """Partidas como "(Menos) Depreciación acumulada" restan aunque se impriman positivas."""
    if value > 0 and NEGATIVE_LABEL_RE.search(str(df.at[row, LABEL_COLUMN])):
        return -value
    return value


def _validate_block(df, positions, columns, nested, tolerance, verified, status) -> None:
    for k, row in enumerate(positions):
        row_cells = _cells(df, row, columns)
        label = str(df.at[row, LABEL_COLUMN] or "")
        next_cells = next((cells for p in positions[k + 1:] if (cells := _cells(df, p, columns))), [])

        for col, value in row_cells:
            lower_same_row = [(c, v) for c, v in row_cells if c < col] if nested else []
            strong = not label or bool(TOTAL_LABEL_RE.match(label)) or bool(lower_same_row)
            weak = nested and bool(next_cells) and all(c < col for c, _ in next_cells)
            if not (strong or weak):
                continue

            ok = _sums_from_above(df, positions, k, col, value, lower_same_row, nested, verified, tolerance)
            if not ok and nested and not lower_same_row:
                ok = _sums_from_below(df, positions, k, col, value, verified, tolerance)

            if ok:
                verified.add((row, col))
                status.setdefault(row, []).append(f"ok:{col}")
            elif strong:
                status.setdefault(row, []).append(f"fail:{col}")


def _sums_from_above(df, positions, k, col, value, lower_same_row, nested, verified, tolerance) -> bool:
    """¿El valor es la suma de partidas contiguas inmediatamente arriba?"""
    total = sum(_signed(df, positions[k], v) for _, v in lower_same_row)
    count = len(lower_same_row)
    for j in range(k - 1, -1, -1):
        row = positions[j]
        for c, v in _cells(df, row, df.attrs["value_columns"], only=None if nested else col):
            if c <= col and (row, c) not in verified:
                total += _signed(df, row, v)
                count += 1
        if count >= 2 and abs(total - value) <= tolerance:
            return True
    return False


def _sums_from_below(df, positions, k, col, value, verified, tolerance) -> bool:
    """¿El valor agrupa las partidas de sub-columna que le siguen?"""
    total, count = 0.0, 0
    for row in positions[k + 1:]:
        cells = _cells(df, row, df.attrs["value_columns"])
        if any(c >= col for c, _ in cells):
            break
        for c, v in cells:
            if (row, c) not in verified:
                total += _signed(df, row, v)
                count += 1
    return count >= 1 and abs(total - value) <= tolerance


def _summarize(entries: list[str], columns: list[str]) -> str:
    failed = [columns[int(e.split(":")[1])] for e in entries if e.startswith("fail")]
    if failed:
        return "REVISAR: " + ", ".join(failed)
    return "OK" if entries else ""
