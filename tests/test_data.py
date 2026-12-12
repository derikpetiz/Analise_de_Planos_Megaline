"""Schema tests for users_behavior.csv (data committed in this repository)."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "users_behavior.csv"
EXPECTED_COLUMNS = ["calls", "minutes", "messages", "mb_used", "is_ultra"]


def load_rows():
    with DATA.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        return reader.fieldnames, list(reader)


def test_users_behavior_schema_and_row_count():
    assert DATA.is_file()
    fieldnames, rows = load_rows()
    assert fieldnames == EXPECTED_COLUMNS
    # Row count documented in the README dataset description.
    assert len(rows) == 3214


def test_values_are_complete_and_plausible():
    _, rows = load_rows()
    for row in rows:
        assert all(row[column] != "" for column in EXPECTED_COLUMNS)
        for column in ("calls", "minutes", "messages", "mb_used"):
            assert float(row[column]) >= 0
        assert int(row["is_ultra"]) in (0, 1)
