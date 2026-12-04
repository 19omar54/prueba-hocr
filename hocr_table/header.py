"""Separación del encabezado (título, fecha, unidades, años) y del pie de página."""
from __future__ import annotations

import re

from .amounts import parse_amount
from .config import PROSE_MIN_WORDS
from .ocr_io import Word
from .tokens import ALPHA_RE, Token

TITLE_RE = re.compile(
    r"s\.?\s?a\.?\s+de\s+c\.?\s?v|\bs\s+de\s+(pr|rl)\b|\bbalances?\b|estados?\s+de"
    r"|al\s+\d{1,2}\s+de|\bpesos\b|\bcifras\b|\btels?\b|\bc\.p\.|\bcarr\.",
    re.IGNORECASE,
)
YEAR_RE = re.compile(r"^(19|20)\d{2}$")
UNITS_RE = re.compile(r"(miles\s+de\s+pesos|millones\s+de\s+pesos|pesos)", re.IGNORECASE)


def join_words(words) -> str:
    """Une palabras OCR sin dejar espacios antes de la puntuación: "S. A. de C. V."."""
    text = " ".join(words)
    text = re.sub(r"\s+([,.:;)])", r"\1", text)
    return re.sub(r"([(/])\s+", r"\1", text).strip()


def _row_text(row: list[Word]) -> str:
    return join_words(w.text for w in row)


def _has_amount(row: list[Word]) -> bool:
    for word in row:
        amount = parse_amount(word.text)
        if amount and amount.has_separator and not YEAR_RE.match(word.text):
            return True
    return False


def split_header(rows: list[list[Word]]) -> tuple[list[str], list[Word], list[list[Word]]]:
    """Separa el encabezado del cuerpo de la tabla.

    El encabezado termina en la última fila con aspecto de título (razón social,
    "Balance general", "Al 31 de diciembre", "en pesos"...) antes del primer importe.
    Los años que aparecen antes del primer importe son los nombres de las columnas.

    Returns:
        (líneas de encabezado, palabras-año, filas del cuerpo)
    """
    first_amount = next((i for i, r in enumerate(rows) if _has_amount(r)), len(rows))
    title_rows = [i for i in range(first_amount) if TITLE_RE.search(_row_text(rows[i]))]
    start = title_rows[-1] + 1 if title_rows else 0
    header = [_row_text(r) for r in rows[:start]]

    years: list[Word] = []
    body: list[list[Word]] = []
    for i, row in enumerate(rows[start:], start=start):
        if i < first_amount:
            years.extend(w for w in row if YEAR_RE.match(w.text))
            row = [w for w in row if not YEAR_RE.match(w.text)]
        if row:
            body.append(row)
    return header, years, body


def _is_prose(tokens: list[Token]) -> bool:
    """Texto corrido (notas, leyendas, firmas): comillas, punto final o muchas palabras."""
    text = " ".join(t.text for t in tokens)
    words = ALPHA_RE.findall(text)
    return '"' in text or text.rstrip().endswith(".") or len(words) >= PROSE_MIN_WORDS


def find_footer(token_rows: list[list[Token]]) -> int:
    """Índice de la primera fila del pie de página (o ``len(token_rows)`` si no hay).

    El pie empieza en el primer renglón de texto corrido después del primer importe.
    """
    first_amount = next(
        (i for i, row in enumerate(token_rows) if any(t.kind == "amount" for t in row)), 0
    )
    return next(
        (i for i in range(first_amount, len(token_rows)) if _is_prose(token_rows[i])),
        len(token_rows),
    )


def detect_units(header: list[str]) -> str:
    """Unidades declaradas en el encabezado ("miles de pesos", "pesos"...)."""
    for line in header:
        match = UNITS_RE.search(line)
        if match:
            return match.group(1).lower()
    return ""
