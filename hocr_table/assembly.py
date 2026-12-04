"""Armado de renglones: concepto + importes, limpieza de ruido y DataFrame final."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

from .blocks import block_of
from .config import LABEL_COLUMN, NOTE_COLUMN, ORPHAN_GAP, PHRASE_GAP
from .header import join_words
from .ocr_io import Word
from .tokens import Token


@dataclass
class Segment:
    """Contenido de una fila visual dentro de un bloque."""

    block: int
    y: float
    label: str
    note: str
    amounts: list[Token] = field(default_factory=list)


def _phrases(tokens: list[Token], max_gap: float) -> list[list[Token]]:
    """Agrupa palabras contiguas en frases (un concepto es una frase)."""
    phrases: list[list[Token]] = []
    for token in tokens:
        if phrases and token.x0 - phrases[-1][-1].x1 <= max_gap:
            phrases[-1].append(token)
        else:
            phrases.append([token])
    return phrases


def _is_noise(phrase: list[Token], zone_start: float) -> bool:
    """Ruido típico del OCR junto a los importes: "$" leído como "SA", "EA", "69"...

    Es ruido una frase muy corta, sin minúsculas, ubicada en la zona de importes
    (más cerca de la primera columna de números que del margen de los conceptos).
    """
    core = re.sub(r"[\s$()\-]", "", " ".join(t.text for t in phrase))
    if not core:
        return True
    return len(core) <= 4 and not any(c.islower() for c in core) and phrase[0].x0 > zone_start


def _build_segment(
    tokens: list[Token], block: int, y: float, note: str, zone_start: float, unit: float
) -> Segment:
    """Convierte los tokens de una fila dentro de un bloque en concepto + importes."""
    text_tokens = [t for t in tokens if t.kind == "text"]
    amounts = sorted((t for t in tokens if t.kind == "amount"), key=lambda t: t.x0)

    label_parts: list[list[Token]] = []
    for phrase in _phrases(text_tokens, PHRASE_GAP * unit):
        if not _is_noise(phrase, zone_start):
            label_parts.append(phrase)
        elif any("-" in t.text for t in phrase):
            # "-$ 342,774.40": el signo menos quedó separado del importe
            following = [a for a in amounts if a.x0 > phrase[-1].x1]
            if following and following[0].value and following[0].value > 0:
                following[0].value = -following[0].value

    label = join_words(t.text for p in label_parts for t in p)
    return Segment(block, y, label, note, amounts)


def _merge_split_rows(segments: list[Segment], max_gap: float) -> list[Segment]:
    """Une renglones que en realidad son uno solo.

    * Concepto partido en dos líneas ("Efectivo, equivalentes de efectivo /
      y efectivo restringido"): la segunda línea inicia en minúscula.
    * Importe "huérfano" impreso un poco abajo de su concepto (p. ej.
      "RESULTADO NETO" en 1E): renglón sin concepto justo debajo de un concepto
      sin importes.
    """
    merged: list[Segment] = []
    for seg in segments:
        prev = merged[-1] if merged else None
        mergeable = (
            prev is not None
            and prev.block == seg.block
            and not prev.amounts
            and bool(prev.label)
            and seg.y - prev.y <= max_gap
        )
        if mergeable and seg.label[:1].islower():
            prev.label = f"{prev.label} {seg.label}"
            prev.amounts, prev.note = seg.amounts, prev.note or seg.note
        elif mergeable and not seg.label and seg.amounts:
            prev.amounts = seg.amounts
        else:
            merged.append(seg)
    return merged


def build_segments(
    token_rows: list[list[Token]],
    row_ys: list[float],
    notes: list[str],
    boundaries: list[float],
    zone_starts: list[float],
    unit: float,
) -> list[Segment]:
    """Renglones de la tabla, bloque por bloque (los bloques lado a lado se apilan)."""
    segments: list[Segment] = []
    for block, zone_start in enumerate(zone_starts):
        for row, y, note in zip(token_rows, row_ys, notes):
            tokens = [t for t in row if block_of(t, boundaries) == block]
            if not tokens:
                continue
            seg = _build_segment(tokens, block, y, note, zone_start, unit)
            if seg.label or seg.amounts:
                segments.append(seg)
    return _merge_split_rows(segments, ORPHAN_GAP * unit)


def _column_names(n_columns: list[int], year_words: list[Word]) -> list[str]:
    """Nombres de columnas: los años del encabezado si coinciden, si no importe_1..n."""
    total = max(n_columns, default=0)
    years = list(dict.fromkeys(w.text for w in sorted(year_words, key=lambda w: w.x0)))
    if len(years) == total:
        return years
    return [f"importe_{i + 1}" for i in range(total)]


def to_dataframe(segments: list[Segment], n_columns: list[int], year_words: list[Word]) -> pd.DataFrame:
    """Arma el DataFrame de la tabla.

    Las columnas de cada bloque se alinean a la derecha: la última columna de
    cada bloque corresponde a la última de la tabla. Se incluye la columna
    interna ``block`` (la usa la validación; no va en el CSV).
    """
    names = _column_names(n_columns, year_words)
    records = []
    for seg in segments:
        record = {"block": seg.block, LABEL_COLUMN: seg.label, NOTE_COLUMN: seg.note}
        record.update({name: None for name in names})
        offset = len(names) - n_columns[seg.block]
        for amount in seg.amounts:
            record[names[offset + amount.column]] = amount.value
        records.append(record)

    df = pd.DataFrame.from_records(records, columns=["block", LABEL_COLUMN, NOTE_COLUMN, *names])
    for name in names:  # cifras enteras (p. ej. "en miles de pesos") sin ".0"
        values = df[name].dropna()
        if len(values) and (values % 1 == 0).all():
            df[name] = df[name].astype("Int64")
    df.attrs["value_columns"] = names
    df.attrs["periods"] = bool(names) and not names[0].startswith("importe_")
    return df
