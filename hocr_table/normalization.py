"""Normalización de conceptos contables (NLP ligero, sin dependencias externas).

Cada cliente nombra sus cuentas distinto ("CLIENTES", "Cuentas por cobrar - Neto",
"Cartera de crédito vigente") y el OCR agrega errores ("Impuetos por recuperar").
Para que la tabla sea utilizable aguas abajo se mapea cada concepto a un catálogo
estándar con similitud coseno sobre n-gramas de caracteres TF-IDF, que tolera
faltas de ortografía, acentos y abreviaturas.

Es un clasificador por vecino más cercano; en producción el catálogo puede
crecer con ejemplos etiquetados o sustituirse por embeddings / un LLM para los
casos de baja similitud.
"""
from __future__ import annotations

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from .config import LABEL_COLUMN

STANDARD_COLUMN = "concepto_estandar"

# concepto estándar -> sinónimos / redacciones frecuentes
CATALOG: dict[str, list[str]] = {
    "Efectivo y equivalentes": ["efectivo y equivalentes de efectivo", "efectivo", "caja y bancos", "efectivo restringido"],
    "Clientes / cuentas por cobrar": ["clientes", "cuentas por cobrar neto", "deudores comerciales"],
    "Cuentas por cobrar a partes relacionadas": ["cuentas por cobrar a partes relacionadas", "partes relacionadas", "compañías afiliadas"],
    "Otras cuentas por cobrar": ["otras cuentas por cobrar", "deudores diversos"],
    "Impuestos por recuperar": ["impuestos por recuperar", "impuestos acreditables", "iva acreditable"],
    "Inventarios": ["inventarios", "inventarios neto", "almacén"],
    "Pagos anticipados": ["pagos anticipados", "gastos pagados por anticipado"],
    "Inversiones en valores": ["inversiones en valores", "títulos con fines de negociación", "títulos disponibles para la venta", "títulos conservados a vencimiento"],
    "Instrumentos financieros derivados": ["instrumentos financieros derivados", "valuación de instrumentos financieros derivados"],
    "Depósitos en garantía": ["depósitos en garantía"],
    "Cartera de crédito": ["cartera de crédito vigente", "cartera de crédito vencida", "cartera de crédito"],
    "Estimación para cuentas incobrables": ["estimación preventiva para riesgos crediticios", "estimación para cuentas de cobro dudoso"],
    "Bienes adjudicados": ["bienes adjudicados"],
    "Propiedades, planta y equipo": ["propiedades planta y equipo neto", "inmuebles mobiliario y equipo neto", "terrenos", "edificios", "maquinaria y equipo", "equipo de transporte", "mobiliario y equipo de oficina", "equipo de cómputo", "construcción en proceso", "herramientas", "gastos de instalación"],
    "Depreciación acumulada": ["depreciación acumulada", "menos depreciación acumulada"],
    "Inversiones en subsidiarias": ["inversiones en subsidiarias y negocio conjunto", "inversiones permanentes en acciones"],
    "Impuestos diferidos": ["impuestos a la utilidad diferidos", "impuesto a la utilidad diferido", "participación de los trabajadores en las utilidades diferida"],
    "Activos intangibles y otros activos": ["otros activos", "otros activos intangibles", "cargos diferidos e intangibles", "otros activos a corto plazo"],
    "Préstamos bancarios": ["préstamos de instituciones financieras", "préstamos bancarios y de otros organismos", "de corto plazo", "de largo plazo"],
    "Depósitos de clientes": ["depósitos de exigibilidad inmediata", "depósitos a plazo", "depósitos", "captación tradicional"],
    "Proveedores": ["cuentas por pagar a proveedores", "proveedores"],
    "Cuentas por pagar a partes relacionadas": ["cuentas por pagar a partes relacionadas"],
    "Acreedores y otras cuentas por pagar": ["acreedores diversos y otras cuentas por pagar", "otras cuentas por pagar", "gastos acumulados y otros pasivos", "créditos diferidos"],
    "Impuestos y PTU por pagar": ["impuestos por pagar", "isr y ptu por pagar", "participación de los trabajadores en las utilidades"],
    "Beneficios a empleados": ["beneficios a empleados", "obligaciones laborales"],
    "Capital social": ["capital social", "capital contribuido"],
    "Prima en emisión de acciones": ["prima en emisión de acciones"],
    "Reservas de capital": ["reserva legal", "reservas de capital"],
    "Resultados acumulados": ["utilidades retenidas", "resultado de ejercicios anteriores"],
    "Resultado del ejercicio": ["resultado neto", "utilidad del ejercicio"],
    "Total activo circulante": ["total de activo circulante", "activo circulante"],
    "Total activo no circulante": ["total de activo a largo plazo"],
    "Total activo": ["total activo", "total de activo"],
    "Total pasivo": ["total pasivo"],
    "Total capital contable": ["total del capital contable", "total capital contable"],
    "Total pasivo y capital": ["total pasivo y capital contable"],
}


class ConceptNormalizer:
    """Clasifica conceptos contables contra :data:`CATALOG` por similitud TF-IDF."""

    def __init__(self, catalog: dict[str, list[str]] | None = None, threshold: float = 0.5):
        self.threshold = threshold
        catalog = catalog or CATALOG
        self._targets = [name for name, synonyms in catalog.items() for _ in synonyms]
        examples = [s for synonyms in catalog.values() for s in synonyms]
        self._vectorizer = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), lowercase=True, strip_accents="unicode"
        )
        self._matrix = self._vectorizer.fit_transform(examples)

    def predict(self, labels: list[str]) -> list[tuple[str, float]]:
        """Devuelve (concepto estándar, similitud) para cada etiqueta."""
        if not labels:
            return []
        scores = linear_kernel(self._vectorizer.transform(labels), self._matrix)
        results = []
        for row in scores:
            best = int(row.argmax())
            score = float(row[best])
            results.append((self._targets[best], score) if score >= self.threshold else ("", score))
        return results

    def annotate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Agrega la columna ``concepto_estandar`` a los renglones que tienen importes."""
        df = df.copy()
        value_columns = df.attrs["value_columns"]
        has_values = (
            df[value_columns].notna().any(axis=1)
            & df[LABEL_COLUMN].astype(bool)
        )
        labels = df.loc[has_values, LABEL_COLUMN].tolist()
        predictions = self.predict(labels)
        df[STANDARD_COLUMN] = ""
        df.loc[has_values, STANDARD_COLUMN] = [name for name, _ in predictions]
        return df
