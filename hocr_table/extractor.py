"""Reconstrucción de la tabla de un estado financiero a partir de un archivo hOCR.

Cada paso vive en su propio módulo; aquí solo se orquesta el flujo.
"""
from __future__ import annotations

import logging
from pathlib import Path
from statistics import median

import pandas as pd

from .assembly import build_segments, to_dataframe
from .blocks import amount_zone_start, assign_columns, find_block_boundaries, split_by_block
from .config import COLUMN_EPS, LABEL_COLUMN, NOTE_COLUMN, ROW_TOLERANCE
from .header import detect_units, find_footer, split_header
from .layout import apply_deskew, estimate_skew, group_rows
from .ocr_io import read_hocr
from .tokens import extract_note, tokenize
from .validation import validate_totals

logger = logging.getLogger(__name__)


def rebuild_table(hocr_path: str | Path, csv_path: str | Path | None = None) -> pd.DataFrame:
    """Reconstruye la tabla de un estado financiero a partir de su archivo hOCR.

    Args:
        hocr_path: ruta del archivo .hocr generado por el motor de OCR.
        csv_path: ruta del CSV de salida. Si es ``None`` se usa el mismo nombre
            del hOCR con extensión .csv.

    Returns:
        DataFrame con la tabla (concepto, nota si el documento tiene notas, e
        importes por columna); es lo mismo que se guarda en el CSV. En
        ``df.attrs`` quedan datos de apoyo: encabezado, unidades, inclinación
        y resultado de la validación de totales.
    """
    hocr_path = Path(hocr_path)
    csv_path = Path(csv_path) if csv_path else hocr_path.with_suffix(".csv")

    # 1. Palabras, inclinación y filas
    page = read_hocr(hocr_path)
    unit = median(w.height for w in page.words)  # escala: altura típica de palabra
    skew = estimate_skew(page.words)
    apply_deskew(page.words, skew)
    rows = group_rows(page.words, ROW_TOLERANCE * unit)

    # 2. Encabezado, notas, tokens y pie de página
    header, year_words, body = split_header(rows)
    row_ys = [median(w.y_adj for w in row) for row in body]
    notes, body = zip(*(extract_note(row) for row in body)) if body else ((), ())
    token_rows = [tokenize(row, unit) for row in body]
    end = find_footer(token_rows)
    token_rows, row_ys, notes = token_rows[:end], row_ys[:end], list(notes[:end])

    # 3. Bloques lado a lado y columnas de importes
    boundaries = find_block_boundaries(token_rows)
    blocks = split_by_block(token_rows, boundaries)
    n_columns = [assign_columns(tokens, COLUMN_EPS * unit) for tokens in blocks]
    zone_starts = [amount_zone_start(tokens) for tokens in blocks]

    # 4. Renglones, validación y salida
    segments = build_segments(token_rows, row_ys, notes, boundaries, zone_starts, unit)
    table = to_dataframe(segments, n_columns, year_words)
    checks = validate_totals(table)
    _log_validation(hocr_path.name, table, checks)

    df = _select_output_columns(table)
    df.attrs.update(header=header, units=detect_units(header), skew=skew,
                    blocks=len(blocks), checks=checks)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False, encoding="utf-8-sig", float_format="%.2f")
    logger.info("Tabla guardada en %s (%d renglones)", csv_path, len(df))
    return df


def _select_output_columns(table: pd.DataFrame) -> pd.DataFrame:
    """Deja solo la tabla: concepto, nota (si hay) e importes."""
    names = table.attrs["value_columns"]
    has_notes = table[NOTE_COLUMN].astype(bool).any()
    columns = [LABEL_COLUMN, *([NOTE_COLUMN] if has_notes else []), *names]
    df = table[columns].copy()
    df.attrs["value_columns"] = names
    return df


def _log_validation(name: str, table: pd.DataFrame, checks: list[str]) -> None:
    """Reporta en el log cuántos totales cuadran y cuáles hay que revisar."""
    logger.info("%s: %d renglones de total cuadran", name, checks.count("OK"))
    for i, check in enumerate(checks):
        if check.startswith("REVISAR"):
            logger.warning("%s: no cuadra el renglón %r (%s)", name, table.at[i, LABEL_COLUMN], check)
