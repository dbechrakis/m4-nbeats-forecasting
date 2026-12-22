"""Check committed results for internal consistency without retraining."""

import ast
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

for path in ROOT.rglob("*.py"):
    if not any(part in path.parts for part in (".git", ".venv")):
        ast.parse(path.read_text())

for directory in sorted((ROOT / "outputs").glob("*/")):
    metrics_path = directory / "metrics.csv"
    if not metrics_path.exists():
        continue
    with metrics_path.open() as handle:
        rows = {row["method"]: row for row in csv.DictReader(handle)}
    naive2 = rows["Naive2"]
    assert math.isclose(float(naive2["owa"]), 1.0, abs_tol=1e-4), directory
    for row in rows.values():
        expected = 0.5 * (float(row["smape"]) / float(naive2["smape"]) + float(row["mase"]) / float(naive2["mase"]))
        assert math.isclose(float(row["owa"]), expected, abs_tol=2e-4), (directory, row["method"])
    summary = json.loads((directory / "summary.json").read_text())
    members = sorted((directory / "members").glob("*.json"))
    assert summary["ensemble_members"] == len(members) == len(summary["member_validation_smape"]), directory
    for member in members:
        record = json.loads(member.read_text())
        steps = record["curve"][-1]["step"]
        assert 0 < record["best_step"] <= steps
        assert math.isclose(min(c["validation_smape"] for c in record["curve"]), record["validation_smape"], rel_tol=1e-6)
    assert math.isclose(summary["owa_ensemble"], float(rows["N-BEATS ensemble (median)"]["owa"]), abs_tol=1e-4)
    intervals = json.loads((directory / "intervals.json").read_text())
    methods, rival = intervals["methods"], intervals["best_point_benchmark"]
    ensemble = methods["N-BEATS ensemble (median)"]
    assert rival == summary["best_benchmark"], directory
    for method in methods.values():
        assert method["coverage_95ci"][0] <= method["coverage"] <= method["coverage_95ci"][1], directory
        if "msis_cut_by_ensemble" in method:
            assert math.isclose(method["msis_cut_by_ensemble"], 1 - ensemble["msis"] / method["msis"], rel_tol=1e-9), directory
    row = (f"| {intervals['frequency']} | {ensemble['msis']:.1f} | {ensemble['coverage']:.1%} "
           f"| {rival}: {methods[rival]['msis']:.1f} | ")
    assert row in (ROOT / "README.md").read_text(encoding="utf-8"), row

print("Committed M4 results are internally consistent.")
