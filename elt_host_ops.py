"""Host-side warehouse operations, done with ELT-Bench's own code.

Run with ELT-Bench's Python (ELT-Bench/setup/.venv), never inside the model's
sandbox. It is the only code that uses the admin warehouse login.

    reset   prepare an empty namespace for one attempt   (ELT-Bench's prepare_destination)
    grade   score one attempt                            (ELT-Bench's evaluation/eva.py)
    drop    delete an attempt's database

Each command prints one line of JSON as its last line of output.
destinations.py calls this file as a subprocess.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shutil
import subprocess
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path


def emit(payload: dict) -> None:
    print(json.dumps(payload))


def find_ground_truth(elt: Path, destination: str, task: str) -> Path | None:
    """Locate the folder that holds <task>/<model>.csv answer files.

    Tried in this order:
      1. the folder named by the ELT_BENCH_GROUND_TRUTH environment variable;
      2. ELT-Bench's documented download location, ground_truth/gt_<destination>;
      3. the evaluator's own default, evaluation/agent_results/gt_<destination>;
      4. any gt* folder under evaluation/ (where setup/elt_setup.sh unpacks gt.zip).
    """
    candidates = []
    if os.environ.get("ELT_BENCH_GROUND_TRUTH"):
        candidates.append(Path(os.environ["ELT_BENCH_GROUND_TRUTH"]).expanduser())
    candidates.append(elt / "ground_truth" / f"gt_{destination}")
    candidates.append(elt / "evaluation" / "agent_results" / f"gt_{destination}")
    candidates.extend(sorted((elt / "evaluation").glob("**/gt*")))
    for candidate in candidates:
        if candidate.is_dir() and (candidate / task).is_dir() and any((candidate / task).glob("*.csv")):
            return candidate.resolve()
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


IDENTICAL = ("identical", "identical_via_json")  # the content checker's "this table is right" verdicts


def check_table_contents(evaluation: Path, args: argparse.Namespace) -> dict:
    """Run ELT-Bench's content checker (eva_stage1_stored.py) on the loaded tables.

    The default stage-1 check only counts rows, so invented rows would pass.
    The content checker compares each table with stored fingerprints of a
    correct load. Returns its per-table results.
    """
    script = evaluation / "eva_stage1_stored.py"
    reference = evaluation / "stage1_reference" / f"{args.destination}.json"
    if not script.is_file() or not reference.is_file():
        return {"checked": False, "error": f"ELT-Bench has no content checker or stored reference for {args.destination}", "tables": {}}
    completed = subprocess.run(
        [
            sys.executable, str(script), "evaluate",
            "--database", args.database,
            "--folder", args.run_id,
            "--only", args.task,
            "--credential", str(args.credential),
            "--reference", str(reference),
        ],
        cwd=evaluation, capture_output=True, text=True,
    )
    result_path = evaluation / "agent_results" / args.run_id / "stage1_stored.json"
    tables: dict = {}
    if completed.returncode == 0 and result_path.is_file():
        tables = json.loads(result_path.read_text()).get("tables", {}).get(args.task, {})
    if not tables:
        message = (completed.stderr or completed.stdout).strip()[-400:] or f"no stored reference for task {args.task}"
        return {"checked": False, "error": message, "tables": {}}
    if all(result.get("status") == "error" for result in tables.values()):
        # Every single comparison query failed: the checker is broken, not the attempt.
        return {"checked": False, "error": str(next(iter(tables.values())).get("error", ""))[:400], "tables": {}}
    return {"checked": True, "error": "", "tables": tables}


def table_content_score(result: dict) -> float:
    """One source table: 1 if every value in it is right, otherwise 0. No partial
    credit, because an id column that counts 1, 2, 3, ... could be invented."""
    return 1.0 if result.get("status") in IDENTICAL else 0.0


def key_text(value) -> str:
    """One key value in a comparable form: 1, 1.0 and " 1 " are the same key."""
    if value is None or value != value:  # None or NaN
        return ""
    text = str(value).strip()
    try:
        number = Decimal(text)
        if number.is_finite():
            return format(number.normalize(), "f")  # "1.0" -> "1", "1E+2" -> "100"
    except InvalidOperation:
        pass
    return text.lower()


def key_aligned_score(eva_stage2, truth_csv: Path, attempt_csv: Path, keys: list) -> dict | None:
    """Score of one data model: line rows up by key, then compare columns.

        row share    = keys found on both sides / the larger of the two row counts
        column share = non-key answer columns that match on every lined-up row
                       / non-key answer columns
        score        = row share x column share

    ELT-Bench's evaluator compares row 1 with row 1, so one extra row fails
    every column. Lining rows up by key keeps a small mistake small. The key
    columns earn nothing. The column comparison is ELT-Bench's own
    (check_corretness). Returns None when the data model has no key.
    """
    import pandas as pd

    zero = {"score": 0.0, "row_share": 0.0, "column_share": 0.0}
    if not keys:
        return None
    truth = pd.read_csv(truth_csv, dtype=str, keep_default_na=True)
    attempt = pd.read_csv(attempt_csv, dtype=str, keep_default_na=True)
    if truth.empty or attempt.empty:
        return zero

    def key_columns(frame):
        """The key columns in comparable form, or None if one is missing. Values are
        converted one by one, so an odd key costs one row, not the whole data model."""
        by_lower_name = {column.lower(): column for column in frame.columns}
        if any(key.lower() not in by_lower_name for key in keys):
            return None
        return pd.DataFrame({key.lower(): frame[by_lower_name[key.lower()]].map(key_text) for key in keys})

    truth_keys, attempt_keys = key_columns(truth), key_columns(attempt)
    if truth_keys is None or attempt_keys is None:
        return zero
    names = list(truth_keys.columns)
    truth_keys["_truth_row"] = range(len(truth_keys))
    attempt_keys["_attempt_row"] = range(len(attempt_keys))
    # A key that appears twice is compared once; the duplicate still counts
    # against the row share through the row count below.
    pairs = truth_keys.drop_duplicates(names).merge(attempt_keys.drop_duplicates(names), on=names, how="inner")
    if pairs.empty:
        return zero

    row_share = len(pairs) / max(len(truth), len(attempt))
    truth_rows = truth.iloc[pairs["_truth_row"].to_numpy()].reset_index(drop=True)
    attempt_rows = attempt.iloc[pairs["_attempt_row"].to_numpy()].reset_index(drop=True)
    try:
        compared = eva_stage2.check_corretness(truth_rows, attempt_rows, "typed")
    except Exception:
        return zero
    key_names = {key.lower() for key in keys}
    value_columns = [column for column in truth.columns if column.lower() not in key_names]
    right = [column for column in compared["matched"] if column.lower() not in key_names]
    column_share = len(right) / len(value_columns) if value_columns else 1.0
    return {"score": row_share * column_share, "row_share": row_share, "column_share": column_share}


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

    # Run ELT-Bench's evaluator for this one task and this database.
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

    # ---- Reward part 1: the VALUES in the source tables (ELT-Bench's content checker)
    content = check_table_contents(evaluation, args)
    if content["checked"]:
        table_scores = {table: table_content_score(content["tables"].get(table, {})) for table in expected_tables}
        tables_not_identical = {
            table: f"{result.get('status')}: {result.get('columns_matching', 0)}/{result.get('columns_total', 0)} columns match,"
                   f" {result.get('run_rows')} rows (expected {result.get('reference_rows')})"
            for table, result in content["tables"].items() if result.get("status") not in IDENTICAL
        }
    else:
        # No content check available: fall back to the row-count verdict and say so.
        table_scores = {table: float(table in tables_ok) for table in expected_tables}
        tables_not_identical = {}
    # A table the checker could not compare scores 0 and is reported, so a
    # checker problem is not mistaken for a bad attempt.
    check_errors = [table for table, result in content["tables"].items() if result.get("status") == "error"]
    if check_errors and content["checked"]:
        first = str(content["tables"][check_errors[0]].get("error", ""))[:300]
        content["error"] = f"{len(check_errors)} table(s) could not be compared and score 0 ({', '.join(check_errors)}): {first}"

    # ---- Stage 2 (transform): the evaluator only runs it if stage 1 passed.
    # `models` is the benchmark's all-or-nothing verdict per data model.
    # `model_scores` is the reward's finer score (see key_aligned_score).
    models: dict[str, bool] = {name: False for name in expected_models}
    model_scores: dict[str, float] = {name: 0.0 for name in expected_models}
    model_details: dict[str, dict] = {}
    stage2_evaluated = False
    stage2_path = results_dir / "stage2.json"
    if stage2_path.is_file():
        stage2 = json.loads(stage2_path.read_text()).get(args.task, {})
        stage2_evaluated = bool(stage2)
        os.chdir(evaluation)
        sys.path.insert(0, str(evaluation))
        import eva_stage2  # ELT-Bench's module: its key list and its column comparison

        for name, result in stage2.items():
            if name not in models or result.get("status") != "ok":
                continue  # the table is missing or could not be compared: no credit
            models[name] = bool(result.get("match"))
            if models[name]:
                detail = {"score": 1.0, "row_share": 1.0, "column_share": 1.0}
            else:
                # The evaluator saved the attempt's table next to its results.
                attempt_csv = results_dir / args.task / f"{name}.csv"
                truth_csv = ground_truth / args.task / f"{name}.csv"
                detail = None
                if attempt_csv.is_file():
                    detail = key_aligned_score(eva_stage2, truth_csv, attempt_csv, eva_stage2.table_keys(args.task, name))
                if detail is None:
                    # No key for this data model: fall back to the evaluator's row-by-row column result.
                    matched, unmatched, missed = (len(result.get(key, [])) for key in ("matched", "unmatched", "missed"))
                    columns = matched + unmatched + missed
                    share = matched / columns if columns else 0.0
                    detail = {"score": share, "row_share": 1.0 if share else 0.0, "column_share": share}
            model_scores[name] = detail["score"]
            model_details[name] = detail

    if not args.keep_results:
        shutil.rmtree(results_dir, ignore_errors=True)

    emit({
        "ok": completed.returncode == 0,
        "evaluator_error": completed.stderr.strip()[-600:] if completed.returncode != 0 else "",
        "ground_truth": str(ground_truth),
        "task_graded": task_graded,
        "stage1_ok": stage1_ok,
        "tables_total": len(expected_tables),
        "tables_ok": len(tables_ok),
        "tables_missing": sorted(tables_missing),
        "tables_wrong_size": sorted(tables_wrong_size),
        "content_checked": content["checked"],
        "content_error": content["error"],
        "content_check_errors": len(check_errors),
        "table_scores": table_scores,
        "tables_identical": sum(score == 1.0 for score in table_scores.values()) if content["checked"] else None,
        "tables_not_identical": tables_not_identical,
        "stage2_evaluated": stage2_evaluated,
        "models_total": len(expected_models),
        "models_ok": sum(models.values()),
        "models": models,
        "model_scores": model_scores,
        "model_details": model_details,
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
