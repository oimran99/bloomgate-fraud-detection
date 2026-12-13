
from pathlib import Path
import pandas as pd
import re

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "RESULTS.md"


def load_tables():
    lines = RESULTS.read_text(encoding="utf-8").splitlines()
    tables = {}
    headings = {}
    i = 0

    while i < len(lines):
        line = lines[i].strip()

        if line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            headings = {k: v for k, v in headings.items() if k < level}
            headings[level] = line.lstrip("#").strip()

        if line.startswith("|"):
            rows = []

            while i < len(lines) and lines[i].strip().startswith("|"):
                row = lines[i].strip().strip("|").split("|")
                rows.append([v.strip() for v in row])
                i += 1

            if len(rows) > 2:
                df = pd.DataFrame(rows[2:], columns=rows[0])

                for col in df.columns:
                    values = pd.to_numeric(
                        df[col].str.replace(",", ""),
                        errors="coerce"
                    )

                    if values.notna().any():
                        df[col] = values

                name = " / ".join(headings.values())
                tables[f"{len(tables)+1}. {name}"] = df

            continue

        i += 1

    return tables
