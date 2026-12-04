"""Lectura de archivos hOCR y modelo de datos de palabras."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from bs4 import BeautifulSoup

_BBOX_RE = re.compile(r"bbox\s+(-?\d+)\s+(-?\d+)\s+(-?\d+)\s+(-?\d+)")


@dataclass
class Word:
    """Palabra detectada por el OCR con su caja delimitadora (bounding box).

    Las coordenadas se normalizan para que siempre x0 <= x1 y y0 <= y1
    (algunos motores, como el de estos archivos, entregan cajas invertidas).
    """

    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    line_id: str
    y_adj: float = 0.0  # centro vertical corregido por la inclinación de la hoja

    @property
    def xc(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def yc(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def height(self) -> float:
        return self.y1 - self.y0


@dataclass
class Page:
    """Página OCR: dimensiones y lista de palabras."""

    width: float
    height: float
    words: list[Word]


def _parse_bbox(title: str) -> tuple[float, float, float, float]:
    """Extrae y normaliza 'bbox x0 y0 x1 y1' del atributo title de hOCR."""
    match = _BBOX_RE.search(title or "")
    if not match:
        raise ValueError(f"Atributo title sin bbox: {title!r}")
    x0, y0, x1, y1 = map(float, match.groups())
    return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)


def _line_id(word_tag) -> str:
    """Identifica la línea OCR de una palabra.

    hOCR estándar anida ``ocrx_word`` dentro de ``ocr_line``; el exportador de
    Document AI las deja como hermanas. Se soportan ambos casos.
    """
    parent = word_tag.find_parent(class_="ocr_line")
    if parent is not None and parent.get("id"):
        return parent["id"]
    word_id = word_tag.get("id", "")
    return "line_" + word_id.removeprefix("word_").rsplit("_", 1)[0]


def read_hocr(path: str | Path) -> Page:
    """Lee un archivo .hocr (una página) y devuelve sus palabras con coordenadas."""
    html = Path(path).read_text(encoding="utf-8")
    soup = BeautifulSoup(html, "xml")  # hOCR es XHTML
    page_tag = soup.find(class_="ocr_page")
    if page_tag is None:
        raise ValueError(f"{path} no contiene un elemento ocr_page")

    _, _, width, height = _parse_bbox(page_tag.get("title", ""))
    words = []
    for tag in page_tag.find_all(class_="ocrx_word"):
        text = tag.get_text(strip=True)
        if not text:
            continue
        x0, y0, x1, y1 = _parse_bbox(tag.get("title", ""))
        words.append(Word(text, x0, y0, x1, y1, _line_id(tag)))
    return Page(width, height, words)
