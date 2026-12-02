"""Toy ELT environment: the smallest thing with the same shape as the real task.

Run:  python toy_elt_env.py

No model, no API key, no Airbyte / dbt / Snowflake.
  - SQLite plays the role of the warehouse (Snowflake in ELT-Bench).
  - A CSV file plays the role of the data source (Postgres, MongoDB, S3, ...).
  - A "scripted agent" (a fixed list of actions) plays the role of the model.

Everything here is a teaching placeholder. The reward formula, the tool list and
the step limit are choices YOU will make (and defend) in the real environment.
"""

import csv
import sqlite3
import tempfile
from pathlib import Path

# --------------------------------------------------------------------------
# 1. THE TASK: a data source, an instruction, and a ground-truth answer
# --------------------------------------------------------------------------

SOURCE_ROWS = [  # (customer, amount)
    ("alice", 30), ("bob", 20), ("alice", 15), ("carol", 50), ("bob", 5),
    ("alice", 10), ("dave", 40), ("carol", 25), ("bob", 35), ("dave", 20),
]

INSTRUCTION = """\
Build a small ELT pipeline.
1. Load the source `orders` into the warehouse table `raw_orders`.
2. Create a table `customer_totals` with one row per customer and the columns:
     customer, total_amount (sum of amount), order_count (number of orders).
Tools:
  load <source>      copy a source into the warehouse as raw_<source>
  sql <statement>    run one SQL statement in the warehouse
  submit             finish; your pipeline is then graded
"""

# Ground truth for the transformation, computed directly from the source.
EXPECTED_COLUMNS = ["customer", "total_amount", "order_count"]
_totals: dict[str, list[int]] = {}
for _customer, _amount in SOURCE_ROWS:
    _entry = _totals.setdefault(_customer, [0, 0])
    _entry[0] += _amount
    _entry[1] += 1
EXPECTED_ROWS = [(c, t, n) for c, (t, n) in sorted(_totals.items())]


# --------------------------------------------------------------------------
# 2. THE WAREHOUSE: the only place the grader looks
# --------------------------------------------------------------------------

class SQLiteWarehouse:
    """A tiny warehouse. The grader and the tools only use these three methods,
    so a different warehouse could be swapped in by writing the same methods."""

    def __init__(self, path: Path):
        self.conn = sqlite3.connect(path)

    def run_sql(self, statement: str) -> str:
        """Run one statement and return what the agent sees: rows or an error."""
        try:
            cursor = self.conn.execute(statement)
            rows = cursor.fetchall()
            self.conn.commit()
            return f"OK, {len(rows)} row(s) returned: {rows[:5]}"
        except sqlite3.Error as error:
            return f"SQL ERROR: {error}"

    def row_count(self, table: str) -> int | None:
        try:
            return self.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        except sqlite3.Error:
            return None  # table does not exist

    def fetch(self, table: str, order_by: str) -> tuple[list[str], list[tuple]] | None:
        try:
            cursor = self.conn.execute(f"SELECT * FROM {table} ORDER BY {order_by}")
        except sqlite3.Error:
            return None  # table or key column does not exist
        columns = [description[0] for description in cursor.description]
        return columns, cursor.fetchall()


# --------------------------------------------------------------------------
# 3. THE GRADER: turns warehouse contents into a reward
# --------------------------------------------------------------------------

def grade(warehouse: SQLiteWarehouse) -> tuple[float, dict]:
    # Check 1, like ELT-Bench's loading check: does the row count match the source?
    load_ok = warehouse.row_count("raw_orders") == len(SOURCE_ROWS)

    # Check 2, like ELT-Bench's transformation check: sort by a unique key and
    # compare with the ground truth. Extra columns are allowed.
    transform_ok = False
    result = warehouse.fetch("customer_totals", order_by="customer")
    if result is not None:
        columns, rows = result
        if all(column in columns for column in EXPECTED_COLUMNS):
            positions = [columns.index(column) for column in EXPECTED_COLUMNS]
            got = [tuple(row[p] for p in positions) for row in rows]
            transform_ok = got == EXPECTED_ROWS

    # PLACEHOLDER reward: half credit for each check. Choosing this formula
    # for the real environment is Step 2 of your task.
    reward = 0.5 * load_ok + 0.5 * transform_ok
    return reward, {"load_ok": load_ok, "transform_ok": transform_ok}


# --------------------------------------------------------------------------
# 4. THE ENVIRONMENT: one attempt at the task
# --------------------------------------------------------------------------

class ToyELTEnv:
    """One attempt (one "rollout" or "episode").

    The two method names match the tinker-cookbook's Env. The real ones are
    async and work with tokens; these are plain functions that use strings.
    """

    MAX_STEPS = 10

    def __init__(self):
        # Every attempt gets its own folder and its own warehouse file, so
        # attempts cannot interfere with each other.
        self.workdir = Path(tempfile.mkdtemp(prefix="toy_elt_"))
        with open(self.workdir / "orders.csv", "w", newline="") as file:
            csv.writer(file).writerows([("customer", "amount"), *SOURCE_ROWS])
        self.warehouse = SQLiteWarehouse(self.workdir / "warehouse.db")
        self.steps = 0
        self.grade_details: dict = {}

    def initial_observation(self) -> str:
        return INSTRUCTION

    def step(self, action: str) -> tuple[str, float, bool]:
        """Apply one action. Returns (observation, reward, done)."""
        self.steps += 1
        kind, _, argument = action.strip().partition(" ")

        if kind == "submit":
            return self._finish("Submitted.")
        if kind == "load":
            observation = self._load(argument.strip())
        elif kind == "sql":
            observation = self.warehouse.run_sql(argument)
        else:
            observation = f"Unknown action {kind!r}. Use: load <source>, sql <statement>, submit"

        if self.steps >= self.MAX_STEPS:
            return self._finish(observation + "\nStep limit reached.")
        return observation, 0.0, False  # no reward until the end

    def _load(self, source: str) -> str:
        """The "extract and load" tool (Airbyte's job in ELT-Bench).

        It APPENDS rows, so calling it twice duplicates the data. The real
        benchmark has the same hazard when an agent triggers a sync twice.
        """
        path = self.workdir / f"{source}.csv"
        if not path.exists():
            return f"LOAD ERROR: no source named {source!r}"
        with open(path, newline="") as file:
            rows = list(csv.DictReader(file))
        self.warehouse.conn.execute(
            f"CREATE TABLE IF NOT EXISTS raw_{source} (customer TEXT, amount INTEGER)"
        )
        self.warehouse.conn.executemany(
            f"INSERT INTO raw_{source} VALUES (?, ?)",
            [(row["customer"], int(row["amount"])) for row in rows],
        )
        self.warehouse.conn.commit()
        return f"Loaded {len(rows)} rows into raw_{source}."

    def _finish(self, message: str) -> tuple[str, float, bool]:
        reward, self.grade_details = grade(self.warehouse)
        return message, reward, True


# --------------------------------------------------------------------------
# 5. SCRIPTED AGENTS: stand-ins for the model
# --------------------------------------------------------------------------

TRANSFORM = (
    "sql CREATE TABLE customer_totals AS "
    "SELECT customer, SUM(amount) AS total_amount, COUNT(*) AS order_count "
    "FROM raw_orders GROUP BY customer"
)

AGENTS = {
    "perfect":     ["load orders", TRANSFORM, "submit"],
    "do_nothing":  ["submit"],
    "load_only":   ["load orders", "submit"],
    "double_load": ["load orders", "load orders", TRANSFORM, "submit"],
}


def run_episode(name: str, actions: list[str]) -> float:
    """The rollout loop. In the real task, the cookbook runs this loop and a
    model chooses each action after reading the previous observation."""
    env = ToyELTEnv()
    print(f"\n=== agent: {name} ===")
    print(f"[observation] {env.initial_observation().splitlines()[0]} ...")
    reward, done = 0.0, False
    for action in actions:
        observation, reward, done = env.step(action)
        print(f"[action]      {action[:70]}")
        print(f"[observation] {observation}")
        if done:
            break
    print(f"[grade]       {env.grade_details}")
    print(f"[reward]      {reward}")
    return reward


if __name__ == "__main__":
    rewards = {name: run_episode(name, actions) for name, actions in AGENTS.items()}
    print("\nSummary:", rewards)

    # This is the idea behind a "credential-free local integration test":
    # known behaviour in, known reward out, no accounts needed.
    assert rewards == {"perfect": 1.0, "do_nothing": 0.0, "load_only": 0.5, "double_load": 0.0}
    print("All checks passed.")