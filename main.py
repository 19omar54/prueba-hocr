"""CLI: reconstruye la tabla de uno o varios archivos hOCR y la guarda en CSV.

Uso:
    python main.py data/1C.hocr data/1E.hocr data/3T.hocr --output output/

Con --normalize se genera además <nombre>_normalizado.csv con el concepto
homologado a un catálogo contable (extra opcional; el CSV principal no cambia).
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from hocr_table import rebuild_table
from hocr_table.normalization import ConceptNormalizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("hocr", nargs="+", type=Path, help="archivo(s) .hocr")
    parser.add_argument("--output", type=Path, default=Path("output"), help="carpeta de los CSV (default: output/)")
    parser.add_argument("--normalize", action="store_true", help="genera también el CSV con conceptos homologados")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    for path in args.hocr:
        csv_path = args.output / f"{path.stem}.csv"
        df = rebuild_table(path, csv_path)
        print(f"\n=== {path.name} -> {csv_path}")
        print(" | ".join(df.attrs["header"]))
        print(df.to_string(index=False, max_colwidth=50))

        if args.normalize:
            normalized = ConceptNormalizer().annotate(df)
            normalized.to_csv(args.output / f"{path.stem}_normalizado.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
