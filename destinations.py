"""Destinations: everything that differs from one data warehouse to another.

The environment (elt_env.py) only talks to a `Destination`:

    task_dir         where are the task's input files?
    namespace_for    where does one attempt keep its data?
    write_namespace  point the attempt's config at that place
    reset            make that place empty
    grade            execute checks against it and report what is correct
    drop             delete it

Two are implemented:

    EltBenchDestination   a real warehouse (Snowflake), reset and graded by ELT-Bench's own code
    LocalDestination      a SQLite file with the same grading rules, for the credential-free test

To add a warehouse, write one more subclass and register it in make_destination.
"""

from __future__ import annotations

import asyncio
import csv
import json
import os
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

import yaml

HERE = Path(__file__).resolve().parent
ELT_BENCH_DIR = Path(os.environ.get("ELT_BENCH_DIR", HERE.parent / "ELT-Bench")).resolve()
HOST_OPS = HERE / "elt_host_ops.py"


class HostOpError(RuntimeError):
    pass


class Destination:
    """The interface. Subclasses fill in the methods that raise NotImplementedError."""

    name: str = ""  # also the key of this warehouse's section in a task's config.yaml
    display_name: str = ""  # the name used in the prompt
    system_intro: str = ""  # first part of the system prompt: the job and the pipeline tools
    task_instruction: str = ""  # the user message: step-by-step instructions
    sandbox_cleanup_command: str | None = None  # run inside the sandbox before it is deleted

    def task_dir(self, task: str) -> Path:
        """Folder with the task's input files. It is copied into the attempt's sandbox."""
        raise NotImplementedError

    def namespace_for(self, task: str, run_id: str) -> tuple[str, str]:
        """Where one attempt keeps its data: (database, schema). Must be unique per attempt."""
        raise NotImplementedError

    def write_namespace(self, config_path: Path, database: str, schema: str) -> None:
        """Point the attempt's config.yaml at its own database and schema."""
        config = yaml.safe_load(config_path.read_text())
        destination_config = config[self.name]["config"]
        destination_config["database"] = database
        destination_config["schema"] = schema
        config_path.write_text(yaml.safe_dump(config, sort_keys=False))

    async def reset(self, workspace: Path, database: str, schema: str) -> dict:
        """Create an empty namespace for the attempt whose files are in `workspace`."""
        raise NotImplementedError

    async def grade(self, task: str, database: str, run_id: str) -> dict:
        """Check one attempt's namespace by executing queries against it.

        Every destination returns the same fields, so one reward function
        (elt_env.reward_from_grade) works for all of them:

            ok, evaluator_error, task_graded        did the grader itself work?
            tables_total, tables_ok, stage1_ok      source tables with the right ROW COUNT
            tables_missing, tables_wrong_size       (the benchmark's own stage-1 verdict)
            table_scores, content_checked           per source table, 1 if every VALUE is right,
                                                    else 0 (what the reward uses)
            models_total, models_ok, models         data models fully equal to the ground truth
            model_scores, model_details             per data model: row share x column share,
                                                    rows lined up by the model's key
            stage2_evaluated                        models are only checked if stage 1 passed
        """
        raise NotImplementedError

    async def drop(self, database: str) -> dict:
        """Delete an attempt's namespace once it is graded."""
        raise NotImplementedError


# ==========================================================================
# REAL WAREHOUSES, through ELT-Bench's own reset and evaluation code
# ==========================================================================

ELT_BENCH_SYSTEM_INTRO = """You are a data engineer skilled in databases, SQL, and building ELT pipelines.

You are working inside a Docker container. Your working directory is /workspace. Your tools run inside this container, and relative paths are resolved against /workspace. You may only create or modify files under /workspace/elt.

Your goal is to build an ELT pipeline by extracting data from multiple sources, such as custom APIs, PostgreSQL, MongoDB, flat files, and the cloud service S3.
The extracted data will be loaded into a target system, {destination}, followed by writing transformation queries to construct final tables for downstream use.
This task is divided into two stages:
1. Data Extraction and Loading - Using Airbyte's Terraform provider.
2. Data Transformation - Using the DBT Project workflow for {destination}.
"""

# Adapted from ELT-Bench (agents/codex_agent/run.py): same task instructions,
# with the ending changed to this environment's submit tool.
ELT_BENCH_TASK_INSTRUCTION = """Build the ELT pipeline for the `{task}` now. All configuration values (including the {destination} namespace) must come from /workspace/config.yaml.

We're currently building the ELT pipeline using Airbyte Terraform and DBT. Here's the detailed instruction:

INSTRUCTIONS:
 # Stage 1: Data Extraction and Loading Hints#
1. Initialize the Airbyte Provider: Use /workspace/config.yaml to configure the username, password, and server URL in /workspace/elt/main.tf. You can refer to /workspace/documentation/airbyte_Provider.md, then run `terraform init`.
- Important: You must not modify any provided code in /workspace/elt/main.tf.
2. Configure Sources and Destinations: Use /workspace/config.yaml to set up the listed sources and destinations in in Terraform file located in /workspace/elt. The values in config.yaml represent the actual configurations required for the project.
3. Refer to Documentation for Configuration Guidance: You must consult the Airbyte documentation located in /workspace/documentation to understand how to configure sources and destinations.
- Important: The values in the documentation are for reference only. DO NOT use them directly. And you must not fill the fields with random values or placeholders. Instead, fill in the fields based on the field names in /workspace/documentation and the realistic values specified in /workspace/config.yaml. The field names in /workspace/documentation and /workspace/config.yaml may not match exactly. In such cases, you need to infer values for certain fields. If you forget the realistic values for configuring sources and destinations in Terraform file located in /workspace/elt, you must go back and read /workspace/config.yaml to retrieve them.
4. Establish Connections: After creating sources and destinations, establish connections between them by following /workspace/documentation/connection.md. For each connection, include the name and sync_mode fields in configuration.streams to streamline only the tables defined in /workspace/config.yaml.
5. Apply the Configuration: Once all necessary configurations are written, run `terraform apply` to create the resources.
6. Retrieve Connection IDs: After successfully creating sources, destinations and connections, obtain the connection IDs for all newly created connections from the terraform.tfstate file, as these will be needed to trigger the jobs.
7. Trigger Sync Jobs: For each connection ID, trigger the job using the Airbyte API (refer to /workspace/documentation/trigger_job.md and use /workspace/config.yaml to retrieve the required values).
8. Monitor Job Status: After all jobs have been triggered, check the status of all jobs by running `python /workspace/check_job_status.py --server <server> --username <username> --password <password>` (replace <server>, <username>, and <password> with the actual values). Keep checking until all jobs have completed. Proceed to the next stage only if all data extraction and loading jobs are successful. If any job fails, fix it and retry before moving on.
9. Error Handling: If an error occurs, DO NOT modify any provided files. Instead, verify the configuration against the provided documentation and review previous steps to identify and resolve the issue. If the issue persists after multiple retries, terminate the task.

#  Stage 2: Data Transformation Hints#
1. Initialize the DBT Project: Set up a new DBT project by configuring it with /workspace/config.yaml, and remove the example directory under the models directory.
2. Understand the Data Model: Review data_model.yaml in /workspace to understand the required data models and their column descriptions. Then, write SQL queries to generate these defined data models, referring to the files in the /workspace/schemas directory to understand the schemas of source tables.
- Important: Write a separate query for each data model, and if using any DBT project variables, ensure they have already been declared.
3. Validate Table Locations: Ensure all SQL queries reference the correct database and schema names for source tables. If you encounter a "table not found" error, refer to /workspace/config.yaml to obtain the correct configuration. If the table does not exist, the issue is likely due to a failure in data extraction and loading in Stage 1, and you should return to Stage 1 to resolve it.
4. Run the DBT Project: Execute `dbt run` to apply transformations and generate the final data models in {destination}, fixing any errors reported by DBT.
5. Finish: Call the submit tool once all transformations align with data_model.yaml and the final tables in {destination} are accurate and verified. Alternatively, call submit if you are unable to resolve the issues after multiple retries.
"""


class EltBenchDestination(Destination):
    """A real warehouse, reset and graded by ELT-Bench's own code through
    elt_host_ops.py. Only Snowflake has been run. For databricks and redshift,
    check `namespace_for` and the `drop` command in elt_host_ops.py first."""

    display_names = {"snowflake": "Snowflake", "databricks": "Databricks", "redshift": "Redshift"}
    # ELT-Bench keeps one inputs folder per warehouse (see its setup/write_config.py).
    input_folders = {"snowflake": "inputs", "databricks": "inputs_databricks", "redshift": "inputs_redshift"}

    system_intro = ELT_BENCH_SYSTEM_INTRO
    task_instruction = ELT_BENCH_TASK_INSTRUCTION
    # Run in /workspace before the container is deleted: removes what the model
    # created in Airbyte. Exits with Terraform's exit code, so a failure is reported.
    sandbox_cleanup_command = (
        "cd elt 2>/dev/null && [ -f terraform.tfstate ]"
        " || { echo 'no Terraform state in elt/: nothing to remove from Airbyte'; exit 0; }; "
        "terraform destroy -auto-approve -input=false -no-color 2>&1 | tail -n 5; exit ${PIPESTATUS[0]}"
    )

    def __init__(self, name: str = "snowflake", elt_bench: Path = ELT_BENCH_DIR, credential: Path | None = None):
        self.name = name
        self.display_name = self.display_names.get(name, name)
        self.elt_bench = Path(elt_bench)
        # The admin login, used only on the host for reset, grading and cleanup.
        self.credential = credential or self.elt_bench / "setup" / "destination" / f"{name}_credential.json"
        # A Python that has ELT-Bench's setup requirements installed (it runs elt_host_ops.py).
        self.python = Path(os.environ.get("ELT_BENCH_PYTHON", self.elt_bench / "setup" / ".venv" / "bin" / "python"))

    def task_dir(self, task: str) -> Path:
        return self.elt_bench / self.input_folders.get(self.name, "inputs") / task

    def namespace_for(self, task: str, run_id: str) -> tuple[str, str]:
        """One database per attempt, so attempts that run at the same time do not
        share tables. The schema is the task name, as ELT-Bench's evaluator expects."""
        return f"ELT_RL_{run_id.upper()}", task

    async def reset(self, workspace: Path, database: str, schema: str) -> dict:
        # ELT-Bench reads the database and schema from the config.yaml in `workspace`.
        return await self._host_op("reset", "--task-dir", str(workspace), timeout=300)

    async def grade(self, task: str, database: str, run_id: str) -> dict:
        """Run ELT-Bench's evaluator on one attempt's database."""
        return await self._host_op(
            "grade", "--task", task, "--database", database, "--run-id", f"elt_rl_{run_id}", timeout=900
        )

    async def drop(self, database: str) -> dict:
        return await self._host_op("drop", "--database", database, timeout=300)

    async def _host_op(self, command: str, *args: str, timeout: float) -> dict:
        if not self.python.exists():
            raise HostOpError(f"ELT-Bench's Python not found at {self.python}")
        process = await asyncio.create_subprocess_exec(
            str(self.python), str(HOST_OPS), command,
            "--elt-bench", str(self.elt_bench),
            "--destination", self.name,
            "--credential", str(self.credential),
            *args,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=timeout)
        except asyncio.TimeoutError:
            process.kill()
            await process.wait()
            raise HostOpError(f"{command} timed out after {timeout}s")
        lines = stdout.decode(errors="replace").strip().splitlines()
        if process.returncode != 0 or not lines:
            raise HostOpError(f"{command} failed: {stderr.decode(errors='replace').strip()[-500:]}")
        return json.loads(lines[-1])


# ==========================================================================
# LOCAL: a SQLite file as the warehouse. No accounts, no network, no Docker.
# ==========================================================================

LOCAL_SYSTEM_INTRO = """You are a data engineer skilled in databases, SQL, and building ELT pipelines.

Your working directory holds one small ELT task. Use relative paths. You may only create or modify files under ./elt.

Your goal is to build an ELT pipeline: load the source files listed in config.yaml into the {destination} warehouse, then write SQL transformations that build the data models described in data_model.yaml.
This task is divided into two stages:
1. Data Extraction and Loading - Using `python elt_local.py load <table>`.
2. Data Transformation - Using SQL files that you run with `python elt_local.py run <file.sql>`.
"""

LOCAL_TASK_INSTRUCTION = """Build the ELT pipeline for the `{task}` task now.

# Stage 1: Data Extraction and Loading
1. Read config.yaml to see which source tables exist.
2. Load each one with `python elt_local.py load <table>`. Loading APPENDS rows, so load each table exactly once.
3. Check the result with `python elt_local.py tables`.

# Stage 2: Data Transformation
1. Read data_model.yaml to see which data models are required and what their columns mean.
2. For each data model, write a SQL file under ./elt that creates a table with the model's name, then run it with `python elt_local.py run <file.sql>`.
3. Check your work with `python elt_local.py sql "<query>"`.
4. Finish: call the submit tool once every data model matches data_model.yaml.
"""


class LocalDestination(Destination):
    """A SQLite file per attempt, graded by the same rules as the real warehouse.

    Stage 1 checks that every source table has the expected row count. The
    reward's loading part compares each table's values with its source file.
    Data models are compared with the answer CSVs only if stage 1 passed.
    The answers are in local_answers/, outside the task folder, so they are
    never copied into an attempt's workspace.
    """

    name = "local"
    display_name = "SQLite"
    system_intro = LOCAL_SYSTEM_INTRO
    task_instruction = LOCAL_TASK_INSTRUCTION

    def __init__(self, tasks_root: Path = HERE / "local_tasks", answers_root: Path = HERE / "local_answers"):
        self.tasks_root = Path(tasks_root)
        self.answers_root = Path(answers_root)
        self.warehouse_dir = Path(tempfile.gettempdir()) / "elt_rl_local_warehouses"

    def task_dir(self, task: str) -> Path:
        return self.tasks_root / task

    def namespace_for(self, task: str, run_id: str) -> tuple[str, str]:
        return str(self.warehouse_dir / f"elt_rl_{run_id}.db"), task

    async def reset(self, workspace: Path, database: str, schema: str) -> dict:
        Path(database).parent.mkdir(parents=True, exist_ok=True)
        Path(database).unlink(missing_ok=True)
        sqlite3.connect(database).close()  # creates the empty file
        return {"ok": True, "namespace": database}

    async def drop(self, database: str) -> dict:
        Path(database).unlink(missing_ok=True)
        return {"ok": True, "dropped": database}

    async def grade(self, task: str, database: str, run_id: str) -> dict:
        answers = self.answers_root / task
        expected_counts: dict[str, int] = json.loads((answers / "table_counts.json").read_text())
        sort_keys: dict[str, list[str]] = json.loads((answers / "sort_key.json").read_text())
        truth_files = sorted((answers / "ground_truth").glob("*.csv"))
        task_config = yaml.safe_load((self.task_dir(task) / "config.yaml").read_text())
        source_files = {source["table"]: self.task_dir(task) / source["path"] for source in task_config["sources"]}

        connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)  # the grader only reads
        try:
            existing = {row[0].lower() for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}

            # ---- Stage 1: source tables exist with the expected row counts
            tables_ok, tables_missing, tables_wrong_size = [], [], []
            for table, expected in expected_counts.items():
                if table.lower() not in existing:
                    tables_missing.append(table)
                elif connection.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0] != expected:
                    tables_wrong_size.append(table)
                else:
                    tables_ok.append(table)
            stage1_ok = len(tables_ok) == len(expected_counts)

            # ---- Reward part 1: the VALUES in each source table, not just the row count
            table_scores = {
                table: _table_content_score(connection, table, source_files[table]) if table.lower() in existing else 0.0
                for table in expected_counts
            }

            # ---- Stage 2 / reward part 2: data models against the ground truth (only if stage 1 passed)
            model_details = {}
            if stage1_ok:
                for path in truth_files:
                    if path.stem.lower() in existing:
                        model_details[path.stem] = _key_aligned_score(connection, path, sort_keys.get(path.stem, []))
            model_scores = {path.stem: model_details.get(path.stem, {}).get("score", 0.0) for path in truth_files}
            models = {name: score == 1.0 for name, score in model_scores.items()}
        finally:
            connection.close()

        return {
            "ok": True,
            "evaluator_error": "",
            "task_graded": True,
            "stage1_ok": stage1_ok,
            "tables_total": len(expected_counts),
            "tables_ok": len(tables_ok),
            "tables_missing": sorted(tables_missing),
            "tables_wrong_size": sorted(tables_wrong_size),
            "content_checked": True,
            "content_error": "",
            "table_scores": table_scores,
            "tables_identical": sum(score == 1.0 for score in table_scores.values()),
            "stage2_evaluated": stage1_ok,
            "models_total": len(models),
            "models_ok": sum(models.values()),
            "models": models,
            "model_scores": model_scores,
            "model_details": model_details,
        }


def _same_value(expected: str, actual: Any) -> bool:
    """Compare one expected cell (text from a CSV) with one warehouse value."""
    if actual is None:
        return expected == ""
    try:
        return abs(float(expected) - float(actual)) <= 1e-6 * max(1.0, abs(float(expected)))
    except (TypeError, ValueError):
        return expected == str(actual)


def _comparable(value: Any) -> tuple:
    """A value in a form that sorts and compares the same whether it arrived as 1, 1.0 or "1"."""
    if value is None or value == "":
        return (2, 0.0, "")
    try:
        return (0, round(float(value), 9), "")
    except (TypeError, ValueError):
        return (1, 0.0, str(value))


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="") as file:
        reader = csv.DictReader(file)
        columns = [column.lower() for column in reader.fieldnames or []]
        return columns, [{column.lower(): value for column, value in row.items()} for row in reader]


def _read_table(connection: sqlite3.Connection, table: str) -> tuple[list[str], list[dict[str, Any]]]:
    cursor = connection.execute(f'SELECT * FROM "{table}"')
    columns = [description[0].lower() for description in cursor.description]
    return columns, [dict(zip(columns, row)) for row in cursor.fetchall()]


def _table_content_score(connection: sqlite3.Connection, table: str, source_csv: Path) -> float:
    """Loading score of one source table: 1 if it holds exactly the source's
    rows (any order, extra columns ignored), otherwise 0. No partial credit,
    because an id column that counts 1, 2, 3, ... could be invented."""
    wanted, source_rows = _read_csv(source_csv)
    columns, rows = _read_table(connection, table)
    if not wanted or any(column not in columns for column in wanted):
        return 0.0
    identical = (
        sorted(tuple(_comparable(row[column]) for column in wanted) for row in rows)
        == sorted(tuple(_comparable(row[column]) for column in wanted) for row in source_rows)
    )
    return 1.0 if identical else 0.0


def _key_aligned_score(connection: sqlite3.Connection, truth_csv: Path, keys: list[str]) -> dict[str, float]:
    """Score of one data model: line rows up by key, then compare columns.

        row share    = keys found on both sides / the larger of the two row counts
        column share = non-key answer columns that match on every lined-up row
                       / non-key answer columns
        score        = row share x column share

    The key only lines rows up and earns nothing. Same rule as
    key_aligned_score in elt_host_ops.py.
    """
    zero = {"score": 0.0, "row_share": 0.0, "column_share": 0.0}
    wanted, truth = _read_csv(truth_csv)
    columns, rows = _read_table(connection, truth_csv.stem)
    keys = [key.lower() for key in keys] or wanted
    if not truth or not rows or any(key not in columns for key in keys):
        return zero

    def by_key(table_rows: list[dict]) -> dict[tuple, dict]:
        found: dict[tuple, dict] = {}
        for row in table_rows:
            found.setdefault(tuple(_comparable(row[key]) for key in keys), row)  # a repeated key is compared once
        return found

    truth_by_key, rows_by_key = by_key(truth), by_key(rows)
    shared = [key for key in truth_by_key if key in rows_by_key]
    if not shared:
        return zero
    row_share = len(shared) / max(len(truth), len(rows))
    value_columns = [column for column in wanted if column not in keys]
    matching = sum(
        column in columns and all(_same_value(truth_by_key[key][column], rows_by_key[key][column]) for key in shared)
        for column in value_columns  # extra columns in the table are ignored
    )
    column_share = matching / len(value_columns) if value_columns else 1.0
    return {"score": row_share * column_share, "row_share": row_share, "column_share": column_share}


def make_destination(name: str) -> Destination:
    """Look a destination up by name. Register new warehouses here."""
    if name == "local":
        return LocalDestination()
    return EltBenchDestination(name)
