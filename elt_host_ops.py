"""Host-side warehouse operations, done with ELT-Bench's OWN code.

This script is run with ELT-Bench's Python (ELT-Bench/setup/.venv), never
inside the model's sandbox. It is the only code that uses the ADMIN warehouse
login, and it does three things:

    reset   prepare a clean namespace for one attempt   (ELT-Bench's prepare_destination)
    grade   score one attempt                           (ELT-Bench's evaluation/eva.py)
    drop    delete an attempt's database afterwards

Each command prints one line of JSON as its last line of output.
`elt_env.py` calls this file as a subprocess; you can also run it by hand.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path


def emit(payload: dict) -> None:
    print(json.dumps(payload))


def find_ground_truth(elt: Path, destination: str, task: str) -> Path | None:
    """Locate the folder that holds <task>/<model>.csv answer files."""
    preferred = elt / "evaluation" / "agent_results" / f"gt_{destination}"
    if (preferred / task).is_dir():
        return preferred
    for candidate in sorted((elt / "evaluation").glob("**/gt*")):
        if candidate.is_dir() and (candidate / task).is_dir() and any((candidate / task).glob("*.csv")):
            return candidate
    return None


def cmd_reset(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(args.elt_bench))
    from agents.common.warehouse import prepare_destination

    namespace = prepare_destination(args.destination, args.task_dir, args.credential)
    emit({"ok": True, "namespace": namespace})


def cmd_drop(args: argparse.Namespace) -> None:
    if args.destination != "snowflake":
        raise SystemExit(f"drop is only implemented for snowflake, not {args.destination}")
    if not re.fullmatch(r"[A-Za-z0-9_]+", args.database):
        raise SystemExit(f"Refusing to drop a database with an unusual name: {args.database!r}")
    import snowflake.connector

    credential = json.loads(Path(args.credential).read_text())
    with snowflake.connector.connect(**credential) as connection:
        connection.cursor().execute(f"DROP DATABASE IF EXISTS {args.database}")
    emit({"ok": True, "dropped": args.database})


def cmd_grade(args: argparse.Namespace) -> None:
    elt: Path = args.elt_bench
    evaluation = elt / "evaluation"
    table_counts = json.loads((evaluation / "table.json").read_text())
    if args.task not in table_counts:
        raise SystemExit(f"Task {args.task!r} is not in evaluation/table.json")
    expected_tables = sorted(table_counts[args.task])

    ground_truth = find_ground_truth(elt, args.destination, args.task)
    if ground_truth is None:
        raise SystemExit(f"No ground-truth CSVs found for task {args.task!r} under {evaluation}")
    expected_models = sorted(path.stem for path in (ground_truth / args.task).glob("*.csv"))

    # Run ELT-Bench's official evaluator for this one task and this database.
    results_dir = evaluation / "agent_results" / args.run_id
    shutil.rmtree(results_dir, ignore_errors=True)
    completed = subprocess.run(
        [
            sys.executable, str(evaluation / "eva.py"),
            "--folder", args.run_id,
            "--db-type", args.destination,
            "--database", args.database,
            "--only", args.task,
            "--credential", str(args.credential),
            "--gt-folder", str(ground_truth),
        ],
        cwd=evaluation, capture_output=True, text=True,
    )

    # ---- Stage 1 (extract + load): read the evaluator's log line for the task
    tables_ok: list[str] = []
    tables_missing: list[str] = list(expected_tables)
    tables_wrong_size: list[str] = []
    stage1_ok = False
    task_graded = False  # becomes True when the evaluator wrote a verdict for this task
    log_path = results_dir / "results.log"
    if log_path.is_file():
        for line in log_path.read_text().splitlines():
            if line.startswith((f"Success: {args.task} ", f"Error: {args.task} ")):
                task_graded = True
            if line.startswith(f"Success: {args.task} "):
                stage1_ok = True
                tables_ok, tables_missing, tables_wrong_size = list(expected_tables), [], []
            elif line.startswith(f"Error: {args.task} "):
                match = re.search(
                    r"Successful table: (\[.*?\])\s+Not_found_table: (\[.*?\]), Incorrect_size_tables: (\[.*?\])",
                    line,
                )
                if match:
                    tables_ok, tables_missing, tables_wrong_size = (
                        list(ast.literal_eval(group)) for group in match.groups()
                    )

    # ---- Stage 2 (transform): the evaluator only runs it if stage 1 passed
    # For each data model the evaluator lists which ground-truth columns matched,
    # did not match, or are missing. `models` is the benchmark's all-or-nothing
    # verdict; `model_scores` is the fraction of columns that matched.
    models: dict[str, bool] = {name: False for name in expected_models}
    model_scores: dict[str, float] = {name: 0.0 for name in expected_models}
    stage2_evaluated = False
    stage2_path = results_dir / "stage2.json"
    if stage2_path.is_file():
        stage2 = json.loads(stage2_path.read_text()).get(args.task, {})
        stage2_evaluated = bool(stage2)
        for name, result in stage2.items():
            if result.get("status") != "ok":
                continue  # the table is missing or could not be compared: no credit
            models[name] = bool(result.get("match"))
            matched, unmatched, missed = (len(result.get(key, [])) for key in ("matched", "unmatched", "missed"))
            columns = matched + unmatched + missed
            model_scores[name] = matched / columns if columns else float(models[name])

    if not args.keep_results:
        shutil.rmtree(results_dir, ignore_errors=True)

    emit({
        "ok": completed.returncode == 0,
        "evaluator_error": completed.stderr.strip()[-600:] if completed.returncode != 0 else "",
        "task_graded": task_graded,
        "stage1_ok": stage1_ok,
        "tables_total": len(expected_tables),
        "tables_ok": len(tables_ok),
        "tables_missing": sorted(tables_missing),
        "tables_wrong_size": sorted(tables_wrong_size),
        "stage2_evaluated": stage2_evaluated,
        "models_total": len(expected_models),
        "models_ok": sum(models.values()),
        "models": models,
        "model_scores": model_scores,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("reset", "grade", "drop"))
    parser.add_argument("--elt-bench", type=Path, required=True, help="Path to the ELT-Bench checkout")
    parser.add_argument("--destination", default="snowflake")
    parser.add_argument("--credential", type=Path, required=True, help="ADMIN credential JSON")
    parser.add_argument("--task-dir", type=Path, help="reset: folder holding the attempt's config.yaml")
    parser.add_argument("--database", help="grade/drop: the attempt's database")
    parser.add_argument("--task", help="grade: task name, for example books")
    parser.add_argument("--run-id", help="grade: unique name for the evaluator's scratch folder")
    parser.add_argument("--keep-results", action="store_true", help="grade: keep the evaluator's output files")
    args = parser.parse_args()
    args.elt_bench = args.elt_bench.resolve()

    {"reset": cmd_reset, "grade": cmd_grade, "drop": cmd_drop}[args.command](args)


if __name__ == "__main__":
    main()
