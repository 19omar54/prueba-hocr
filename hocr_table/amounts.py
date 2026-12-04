"""Interpretación de importes escritos en estados financieros mexicanos.

Cubre los formatos reales que aparecen en la salida OCR:
``1,272,563.60``  ``(57,519)``  ``4 580 252``  ``7 005.560``  ``166.380``  ``0-``
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# Fragmento que puede formar parte de un importe (dígitos, separadores, signo).
NUMERIC_PIECE_RE = re.compile(r"^[(]?-?[\d.,']*\d[\d.,']*-?[)]?$|^[()]$")
_ZERO_RE = re.compile(r"^-+\s*0\s*-*$|^0\s*-+$")  # "0-", "-0-": cero tipográfico
_BODY_RE = re.compile(r"^\d[\d.,' ]*$")
_DECIMALS_RE = re.compile(r"[.,](\d{1,2})$")


@dataclass(frozen=True)
class Amount:
    """Importe interpretado."""

    value: float
    has_separator: bool  # True si traía separadores de miles/decimales


def parse_amount(text: str) -> Amount | None:
    """Convierte el texto OCR de un importe a número.

    Reglas:
    * ``(x)`` o ``-x`` es negativo.
    * Si el último separador va seguido de 1-2 dígitos es punto decimal; con 3
      dígitos es separador de miles (el OCR a veces lee "," como "." o como espacio).
    * ``0-`` / ``-0-`` representan cero.
    """
    raw = text.strip().replace("$", "").strip()
    if not raw:
        return None
    if _ZERO_RE.match(raw):
        return Amount(0.0, True)

    negative = (raw.startswith("(") and raw.endswith(")")) or raw.startswith("-")
    body = raw.strip("()- ")
    if not _BODY_RE.match(body):
        return None

    has_separator = bool(re.search(r"[.,' ]", body))
    decimals = ""
    match = _DECIMALS_RE.search(body)
    if match:
        decimals = match.group(1)
        body = body[: match.start()]
    integer = re.sub(r"\D", "", body)
    if not integer:
        return None

    value = float(f"{integer}.{decimals or 0}")
    return Amount(-value if negative else value, has_separator)
