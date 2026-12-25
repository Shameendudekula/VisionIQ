"""Prevent accidental loss of any historical contract or its preserved source."""

import ast
import csv
import hashlib
import json
from pathlib import Path


def test_preserved_historical_contracts_resolve_to_distinct_active_functions():
    root = Path(__file__).resolve().parents[2]
    base = root / "docs/history"
    records = json.loads((base / "manifest.json").read_text())
    with (base / "traceability.csv").open() as source:
        rows = list(csv.DictReader(source))
    assert len(records) == 8 and len(rows) == 84
    expected = set()
    for path, record in records.items():
        for folder, key in (("originals", "sha256"), ("pre-port", "working_sha256")):
            content = (base / folder / (Path(path).name + ".txt")).read_bytes()
            assert hashlib.sha256(content).hexdigest() == record[key]
        expected.update((path, fn) for fn in record["functions"])
    assert {(r["original_path"], r["historical_function"]) for r in rows} == expected
    assert len({r["active_pytest_id"] for r in rows}) == 84
    for row in rows:
        path, fn = row["active_pytest_id"].split("::")
        assert any(
            isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == fn
            for n in ast.parse((root / path).read_bytes()).body
        )
        assert row["classification"] in {
            "Compatible and retained",
            "Applicable but requiring migration",
        }
        assert row["contract_and_justification"].strip()
