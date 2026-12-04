"""Tokenización de cada fila: importes, enteros sueltos y palabras de texto."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .amounts import NUMERIC_PIECE_RE, parse_amount
from .config import NUMBER_JOIN_GAP
from .ocr_io import Word

ALPHA_RE = re.compile(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]{3,}")


@dataclass
class Token:
    """Unidad mínima ya interpretada: un importe o una palabra de texto."""

    kind: str  # "amount" | "int" | "text"
    text: str
    x0: float
    x1: float
    value: float | None = None
    column: int | None = None


def extract_note(row: list[Word]) -> tuple[str, list[Word]]:
    """Detecta referencias tipo "(Nota 4)" y las retira de la fila.

    Returns:
        (números de nota separados por coma, palabras restantes de la fila)
    """
    drop: set[int] = set()
    notes = []
    for i, word in enumerate(row):
        if word.text.strip("().").lower() == "nota" and i + 1 < len(row):
            number = row[i + 1].text.strip("()")
            if number.isdigit():
                notes.append(number)
                drop.update({i, i + 1})
                if i > 0 and row[i - 1].text == "(":
                    drop.add(i - 1)
                if i + 2 < len(row) and row[i + 2].text == ")":
                    drop.add(i + 2)
    return ", ".join(notes), [w for i, w in enumerate(row) if i not in drop]


def tokenize(row: list[Word], unit: float) -> list[Token]:
    """Une fragmentos numéricos contiguos ("4" "580" "252") y clasifica cada pieza.

    * ``amount``: número con separadores (``1,224``) o cero tipográfico (``0-``).
    * ``int``: entero sin separadores; se decide después si es importe o texto.
    * ``text``: cualquier otra palabra.
    """
    groups: list[list[Word]] = []
    for word in row:
        prev = groups[-1] if groups else None
        if (
            NUMERIC_PIECE_RE.match(word.text)
            and prev
            and NUMERIC_PIECE_RE.match(prev[-1].text)
            and word.x0 - prev[-1].x1 <= NUMBER_JOIN_GAP * unit
        ):
            prev.append(word)
        else:
            groups.append([word])

    tokens: list[Token] = []
    for group in groups:
        text = " ".join(w.text for w in group)
        amount = parse_amount(text) if any(c.isdigit() for c in text) else None
        if amount is not None:
            kind = "amount" if amount.has_separator else "int"
            tokens.append(Token(kind, text, group[0].x0, group[-1].x1, amount.value))
        else:  # texto: se conservan las palabras por separado
            tokens.extend(Token("text", w.text, w.x0, w.x1) for w in group)
    return tokens
