"""Pruebas: interpretación de importes y reconstrucción de los 3 documentos."""
from pathlib import Path

import pytest

from hocr_table import rebuild_table
from hocr_table.amounts import parse_amount

DATA = Path(__file__).resolve().parent.parent / "data"


@pytest.mark.parametrize(
    "text, expected",
    [
        ("1,272,563.60", 1272563.60),
        ("(57,519)", -57519),
        ("( 57,519 )", -57519),
        ("4 580 252", 4580252),
        ("2.667 111", 2667111),   # punto leído en lugar de coma
        ("7 005.560", 7005560),
        ("166.380", 166380),      # tres dígitos tras el punto: miles, no decimales
        ("16 331464", 16331464),
        ("0-", 0),
        ("$ 24,756,074.00", 24756074),
    ],
)
def test_parse_amount(text, expected):
    assert parse_amount(text).value == pytest.approx(expected)


@pytest.mark.parametrize("text", ["Nota", "SA", "", "$"])
def test_parse_amount_rejects_text(text):
    assert parse_amount(text) is None


def _value(df, label, column):
    return df.loc[df["concepto"] == label, column].iloc[0]


@pytest.mark.parametrize("name", ["1C", "1E", "3T"])
def test_all_totals_reconcile(name, tmp_path):
    df = rebuild_table(DATA / f"{name}.hocr", tmp_path / f"{name}.csv")
    assert (tmp_path / f"{name}.csv").exists()
    checks = df.attrs["checks"]
    assert not any(c.startswith("REVISAR") for c in checks)
    assert checks.count("OK") >= 4


@pytest.mark.parametrize("name", ["1C", "1E", "3T"])
def test_csv_contains_only_the_table(name, tmp_path):
    df = rebuild_table(DATA / f"{name}.hocr", tmp_path / f"{name}.csv")
    extras = {"block", "concepto_estandar"}
    assert not extras & set(df.columns)
    assert df.columns[0] == "concepto"


def test_1c_two_periods_and_negatives(tmp_path):
    df = rebuild_table(DATA / "1C.hocr", tmp_path / "1C.csv")
    assert df.attrs["value_columns"] == ["2019", "2018"]
    assert df.attrs["units"] == "miles de pesos"
    assert _value(df, "Valuación de instrumentos financieros derivados", "2019") == -57519
    assert _value(df, "Participación de los trabajadores en las utilidades", "2018") == 166380


def test_1e_side_by_side_blocks(tmp_path):
    df = rebuild_table(DATA / "1E.hocr", tmp_path / "1E.csv")
    assert df.attrs["blocks"] == 2
    assert _value(df, "ESTIMACION PREVENTIVA PARA RIESGOS CREDITICIOS", "importe_1") == pytest.approx(-342774.40)
    assert _value(df, "RESULTADO NETO", "importe_3") == pytest.approx(2674339.73)
    assert _value(df, "CLIENTES", "importe_3") == pytest.approx(40070275.73)


def test_3t_notes_and_wrapped_labels(tmp_path):
    df = rebuild_table(DATA / "3T.hocr", tmp_path / "3T.csv")
    assert _value(df, "Clientes", "nota") == "4"
    assert _value(df, "Impuesto a la utilidad diferido", "nota") == "10"
    assert "Efectivo, equivalentes de efectivo y efectivo restringido" in df["concepto"].tolist()
    assert _value(df, "Herramientas", "2020") == 0
