"""Step 2: the toy environment, rebuilt on the tinker-cookbook's tool-use classes.

Still no model and no API key. Hand-written assistant messages stand in for
the model, exactly like the scripted agents in toy_elt_env.py.

Setup (once), from inside this folder:
    uv init --python 3.13        # creates pyproject.toml; delete the sample .py file it adds
    uv add tinker-cookbook

Run:
    uv run elt_tool_env.py

There are four TODOs for you to fill in. Until they are done, the run ends
with an error or a list of failed checks. When all four are right, it ends
with "All checks passed."

Two cookbook files to keep open while you work (both are in your clone):
    tinker_cookbook/recipes/harbor_rl/harbor_tools.py   a real tool and a real reward
    tinker_cookbook/tool_use/tools.py                   simple_tool_result and @tool
"""

import asyncio
import csv
import json
import tempfile
from pathlib import Path
from typing import Annotated

from tinker_cookbook.renderers.base import Message, ToolCall
from tinker_cookbook.tool_use import AgentToolMessageEnv, ToolResult, simple_tool_result, tool

# Reuse the task, the warehouse and the grader from the toy unchanged.
from toy_elt_env import INSTRUCTION, SOURCE_ROWS, TRANSFORM, SQLiteWarehouse, grade

# --------------------------------------------------------------------------
# 1. TOOLS: what the model is allowed to do
# --------------------------------------------------------------------------
# In the toy, an action was a string like "load orders" that step() picked
# apart by hand. In the cookbook, each action is a "tool": a method marked
# with @tool. The cookbook reads the method's name, its docstring and its
# Annotated arguments, and that text is what the model is shown. So the
# docstrings below are part of your prompt.


class ELTTools:
    """The tools for ONE attempt. They share one warehouse."""

    def __init__(self, warehouse: SQLiteWarehouse, source_dir: Path):
        self.warehouse = warehouse
        self.source_dir = source_dir

    @tool
    async def load(
        self,
        source: Annotated[str, "Name of the source to load, for example 'orders'."],
    ) -> ToolResult:
        """Copy a data source into the warehouse as the table raw_<source>."""
        # TODO 1: port the body of ToyELTEnv._load from toy_elt_env.py.
        #   - the CSV is at self.source_dir / f"{source}.csv"
        #   - the warehouse is self.warehouse
        #   - a tool must return a ToolResult, not a plain string:
        #         return simple_tool_result("text the model will see")
        path = self.source_dir / f"{source}.csv"
        if not path.exists():
            return simple_tool_result(f"LOAD ERROR: no source named {source!r}")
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
        return simple_tool_result(f"Loaded {len(rows)} rows into raw_{source}.")

    @tool
    async def sql(
        self,
        statement: Annotated[str, "One SQL statement to run in the warehouse."],
    ) -> ToolResult:
        """Run one SQL statement in the warehouse and return the rows or the error."""
        # TODO 2: run the statement with self.warehouse.run_sql(...) and
        # return its text in a simple_tool_result.
        text = self.warehouse.run_sql(statement)
        return simple_tool_result(text)

    @tool
    async def submit(self) -> ToolResult:
        """Finish the task. The pipeline is graded after this and cannot be changed."""
        # TODO 3: return a result that ENDS the episode.
        # Read the arguments of simple_tool_result in tinker_cookbook/tool_use/tools.py
        # and find the one that stops the episode.
        return simple_tool_result("Submitted.", should_stop=True)


# --------------------------------------------------------------------------
# 2. REWARD: called by the cookbook once, when the episode ends
# --------------------------------------------------------------------------
# The cookbook only hands the reward function the message history. Your
# grader needs the warehouse instead, so the reward is an object that is
# given the warehouse when it is created. HarborReward in harbor_tools.py
# does the same thing with its sandbox.


class ELTReward:
    def __init__(self, warehouse: SQLiteWarehouse):
        self.warehouse = warehouse

    async def __call__(self, history: list[Message]) -> tuple[float, dict[str, float]]:
        # TODO 4: call grade(self.warehouse) and return (reward, metrics).
        # metrics must be a dict of floats, so convert the True/False values.
        reward, details = grade(self.warehouse)
        metrics = {
            "load_ok": float(details["load_ok"]),
            "transform_ok": float(details["transform_ok"]),
        }
        return reward, metrics


# --------------------------------------------------------------------------
# 3. THE ENVIRONMENT: wiring the pieces together (already done for you)
# --------------------------------------------------------------------------


def make_env(max_turns: int = 10) -> AgentToolMessageEnv:
    """Build the environment for ONE attempt: fresh folder, fresh warehouse."""
    workdir = Path(tempfile.mkdtemp(prefix="elt_env_"))
    with open(workdir / "orders.csv", "w", newline="") as file:
        csv.writer(file).writerows([("customer", "amount"), *SOURCE_ROWS])
    warehouse = SQLiteWarehouse(workdir / "warehouse.db")

    tools = ELTTools(warehouse, workdir)
    return AgentToolMessageEnv(
        tools=[tools.load, tools.sql, tools.submit],
        # What the model sees first. (The real version also adds a system
        # prompt and the tool descriptions; see _initial_messages in harbor_env.py.)
        initial_messages=[{"role": "user", "content": INSTRUCTION}],
        # The toy's MAX_STEPS.
        max_turns=max_turns,
        # The same warehouse object goes to the tools and to the reward.
        reward_fn=ELTReward(warehouse),
        # The cookbook's default is "parallel": if the model asks for several
        # tools in one message, they run at the same time. ELT steps depend on
        # order (load before transform), so run them one after another.
        tool_execution="sequential",
    )


# --------------------------------------------------------------------------
# 4. SCRIPTED "MODEL" MESSAGES AND THE LOOP (already done for you)
# --------------------------------------------------------------------------


def call(name: str, **arguments) -> Message:
    """Build the message a model would send to call one tool."""
    tool_call = ToolCall(
        function=ToolCall.FunctionBody(name=name, arguments=json.dumps(arguments))
    )
    return {"role": "assistant", "content": "", "tool_calls": [tool_call]}


TRANSFORM_SQL = TRANSFORM.removeprefix("sql ")

LOAD = call("load", source="orders")
BUILD = call("sql", statement=TRANSFORM_SQL)
SUBMIT = call("submit")
PEEK = call("sql", statement="SELECT COUNT(*) FROM customer_totals")

# name -> (messages, max_turns, expected reward)
SCRIPTS: dict[str, tuple[list[Message], int, float]] = {
    "perfect": ([LOAD, BUILD, SUBMIT], 10, 1.0),
    "do_nothing": ([SUBMIT], 10, 0.0),
    "load_only": ([LOAD, SUBMIT], 10, 0.5),
    "double_load": ([LOAD, LOAD, BUILD, SUBMIT], 10, 0.0),
    # The next two never call submit. Watch HOW each episode ends, and
    # notice that both are still graded.
    "stops_talking": ([LOAD, BUILD, {"role": "assistant", "content": "All done."}], 10, 1.0),
    "runs_out_of_turns": ([LOAD, BUILD, PEEK], 3, 1.0),
}


async def run_episode(name: str, messages: list[Message], max_turns: int) -> float:
    env = make_env(max_turns)
    await env.initial_observation()
    print(f"\n=== script: {name} ===")
    reward, metrics, done = 0.0, {}, False
    for message in messages:
        result = await env.step(message)
        calls = message.get("tool_calls") or []
        action = (
            f"{calls[0].function.name}({calls[0].function.arguments[:50]})"
            if calls
            else f"(no tool call) {message['content']}"
        )
        print(f"[action]      {action}")
        print(f"[observation] {str(result.next_messages[-1]['content'])[:90]}")
        reward, metrics, done = result.reward, result.metrics, result.episode_done
        if done:
            break
    print(f"[done]        {done}")
    print(f"[metrics]     {metrics}")
    print(f"[reward]      {reward}")
    return reward


async def main() -> None:
    failed = []
    for name, (messages, max_turns, expected) in SCRIPTS.items():
        reward = await run_episode(name, messages, max_turns)
        if reward != expected:
            failed.append(f"{name}: expected reward {expected}, got {reward}")
    print()
    if failed:
        print("Some checks failed (unfinished TODOs show up here):")
        for line in failed:
            print("  -", line)
        raise SystemExit(1)
    print("All checks passed.")


if __name__ == "__main__":
    asyncio.run(main())