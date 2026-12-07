"""Credential-free local integration test.

It runs the REAL environment code (elt_env.py: builder, tools, grading hook,
cleanup) through the cookbook's own rollout function, with three stand-ins:

    the warehouse   a SQLite file              (destinations.LocalDestination)
    the computer    a folder on this machine   (local_sandbox.LocalSandbox)
    the model       a script                   (ScriptedPolicy, below)

Nothing is mocked inside the environment. Commands really run, the warehouse
really changes, and the reward comes from querying it. It needs no Docker,
Snowflake, Airbyte, Tinker key or network.

    uv run tests/test_local_integration.py        # plain Python
    uv run --with pytest pytest tests -q          # or with pytest
"""

from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the repository's top folder

from tinker_cookbook import model_info, tokenizer_utils
from tinker_cookbook.completers import TokenCompleter, TokensWithLogprobs
from tinker_cookbook.renderers import get_renderer
from tinker_cookbook.renderers.base import Message, ToolCall
from tinker_cookbook.rl.data_processing import assemble_training_data, compute_advantages
from tinker_cookbook.rl.rollouts import do_group_rollout
from tinker_cookbook.rl.types import TrajectoryGroup

import elt_env
from destinations import LocalDestination
from elt_env import ELTDatasetBuilder, ELTEnvGroupBuilder, check_grader, local_sandbox_factory, reward_from_grade

TASK = "shop"
# Only the model's tokenizer and chat format are used. They ship with the
# cookbook, so no model is downloaded or called.
MODEL_NAME = "thinkingmachines/Inkling-2-Mini:peft:65536:free"

TOKENIZER = tokenizer_utils.get_tokenizer(MODEL_NAME)
RENDERER = get_renderer(model_info.get_recommended_renderer_name(MODEL_NAME), TOKENIZER)
[END_OF_TURN] = RENDERER.get_stop_sequences()  # the token that ends every model turn


# --------------------------------------------------------------------------
# The messages a model could send
# --------------------------------------------------------------------------


def call(name: str, **arguments) -> Message:
    tool_call = ToolCall(function=ToolCall.FunctionBody(name=name, arguments=json.dumps(arguments)), id="call")
    return {"role": "assistant", "content": "", "tool_calls": [tool_call]}


def bash(command: str) -> Message:
    return call("bash", command=command)


def say(text: str) -> Message:
    """A reply with no tool call. The environment treats it as the end of the attempt."""
    return {"role": "assistant", "content": text}


SUBMIT = call("submit")
LOAD_CUSTOMERS = bash("python elt_local.py load customers")
LOAD_ORDERS = bash("python elt_local.py load orders")
LOOK = bash("python elt_local.py tables")

GOOD_SQL = """CREATE TABLE customer_totals AS
SELECT c.customer_id, c.name AS customer_name, COUNT(*) AS order_count, ROUND(SUM(o.amount), 2) AS total_amount
FROM customers c JOIN orders o ON o.customer_id = c.customer_id
WHERE o.status = 'completed'
GROUP BY c.customer_id, c.name;
"""
BAD_SQL = GOOD_SQL.replace("WHERE o.status = 'completed'\n", "")  # forgets to drop cancelled orders: wrong rows
PARTLY_RIGHT_SQL = GOOD_SQL.replace("ROUND(SUM(o.amount), 2)", "MAX(o.amount)")  # right rows, 1 of 4 columns wrong
EXTRA_ROW_SQL = GOOD_SQL.replace(";", "\nUNION ALL SELECT 99, 'Nobody', 0, 0;")  # every value right, plus one row too many
# Tables with the right NAMES and ROW COUNTS but invented content, never loaded from the sources.
JUNK_SQL = (
    "CREATE TABLE customers AS WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 5)"
    " SELECT i AS customer_id, 'x' AS name FROM n;"
    " CREATE TABLE orders AS WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 12)"
    " SELECT i AS order_id, 1 AS customer_id, 0 AS amount, 'x' AS status FROM n;"
)


def transform(sql: str) -> list[Message]:
    return [call("write_file", path="elt/customer_totals.sql", content=sql), bash("python elt_local.py run elt/customer_totals.sql")]


PIPELINE = [LOAD_CUSTOMERS, LOAD_ORDERS, *transform(GOOD_SQL)]  # a complete, correct pipeline


# --------------------------------------------------------------------------
# The scripted model
# --------------------------------------------------------------------------


class ScriptedPolicy(TokenCompleter):
    """Stands in for the model at the lowest level: it receives the prompt
    tokens and returns the tokens of the next scripted message.

    Several attempts run at the same time and share one policy, exactly as in
    training. Each attempt follows ONE script: the next attempt to start takes
    the next unused script. Every script opens with `echo attempt-<name>`, and
    that line in the conversation is how the policy recognises it later.
    A script that runs out of steps keeps repeating its last step.
    """

    def __init__(self, scripts: dict[str, list[Message]]):
        self.scripts = {name: [bash(f"echo attempt-{name}"), *steps] for name, steps in scripts.items()}
        self.unused = list(self.scripts)
        self.first_prompt_tokens: int | None = None

    async def __call__(self, model_input, stop, *, max_tokens=None) -> TokensWithLogprobs:
        prompt = model_input.to_ints()
        if self.first_prompt_tokens is None:
            self.first_prompt_tokens = len(prompt)
        turns_so_far = prompt.count(END_OF_TURN)
        if turns_so_far == 0:
            name = self.unused.pop(0)
        else:
            text = TOKENIZER.decode(prompt)
            name = next(name for name in self.scripts if f'echo attempt-{name}"' in text)
        steps = self.scripts[name]
        message = steps[min(turns_so_far, len(steps) - 1)]

        # The tokens the model would be trained to produce for this message.
        model_input, weights = RENDERER.build_supervised_example([{"role": "user", "content": "x"}, message])
        tokens = [token for token, weight in zip(model_input.to_ints(), weights.tolist()) if weight > 0]
        return TokensWithLogprobs(tokens=tokens, maybe_logprobs=[-0.1] * len(tokens), stop_reason="stop")


@dataclass
class Outcome:
    grade: dict  # what the grader found in the warehouse
    reward: float  # the attempt's total reward, as training would see it
    stop_reason: str  # why the attempt ended
    turns: int


async def play(
    scripts: dict[str, list[Message]], max_turns: int = 12
) -> tuple[dict[str, Outcome], TrajectoryGroup, ScriptedPolicy]:
    """Run one group of scripted attempts, at the same time, through the cookbook's rollout function."""
    builder = ELTEnvGroupBuilder(
        TASK, MODEL_NAME, group_size=len(scripts), max_turns=max_turns,
        destination=LocalDestination(), sandbox_factory=local_sandbox_factory,
    )
    policy = ScriptedPolicy(scripts)
    group = await do_group_rollout(builder, policy, termination=elt_env.rollout_rules(max_turns).termination)

    outcomes = {}
    for attempt, trajectory, reward in zip(builder.attempts, group.trajectories_G, group.get_total_rewards()):
        name = _script_name(attempt)
        outcomes[name] = Outcome(attempt.reward.last_grade, reward, trajectory.stop_reason, len(trajectory.transitions))

    # Cleanup is part of the contract: nothing may be left behind.
    for attempt in builder.attempts:
        assert attempt.cleaned and attempt.sandbox is None
        assert not Path(attempt.database).exists(), "the attempt's warehouse was not deleted"
        assert not attempt.staging.exists(), "the attempt's files were not deleted"
    assert set(outcomes) == set(scripts)
    return outcomes, group, policy


def _script_name(attempt) -> str:
    """Which script did this attempt follow? Read it from its first command."""
    for message in attempt.env.message_env.history:
        for tool_call in message.get("tool_calls") or []:
            command = json.loads(tool_call.function.arguments).get("command", "")
            if command.startswith("echo attempt-"):
                return command.removeprefix("echo attempt-")
    raise AssertionError("attempt did not start with its echo line")


def check(outcome: Outcome, tables_ok: int, models_ok: int, stage2_evaluated: bool) -> None:
    grade = outcome.grade
    assert grade is not None, "the attempt was never graded"
    found = (grade["tables_ok"], grade["models_ok"], grade["stage2_evaluated"])
    assert found == (tables_ok, models_ok, stage2_evaluated), f"expected {(tables_ok, models_ok, stage2_evaluated)}, got {found}"


# --------------------------------------------------------------------------
# The tests
# --------------------------------------------------------------------------


def test_rewards_come_from_the_warehouse_state():
    """Eight different attempts run at the same time. Each must be graded on what
    it actually left in ITS OWN warehouse."""
    outcomes, _, _ = asyncio.run(play({
        "perfect": [*PIPELINE, SUBMIT],
        "do_nothing": [SUBMIT],
        "load_only": [LOAD_CUSTOMERS, LOAD_ORDERS, SUBMIT],
        "half_loaded": [LOAD_CUSTOMERS, SUBMIT],
        "wrong_transform": [LOAD_CUSTOMERS, LOAD_ORDERS, *transform(BAD_SQL), SUBMIT],
        "partly_right": [LOAD_CUSTOMERS, LOAD_ORDERS, *transform(PARTLY_RIGHT_SQL), SUBMIT],
        "extra_row": [LOAD_CUSTOMERS, LOAD_ORDERS, *transform(EXTRA_ROW_SQL), SUBMIT],
        # A correct data model, then one table loaded a second time. Loading
        # appends, so `customers` now has twice the rows and stage 1 fails.
        "double_load": [*PIPELINE, LOAD_CUSTOMERS, SUBMIT],
    }))
    check(outcomes["perfect"], tables_ok=2, models_ok=1, stage2_evaluated=True)
    check(outcomes["do_nothing"], tables_ok=0, models_ok=0, stage2_evaluated=False)
    check(outcomes["load_only"], tables_ok=2, models_ok=0, stage2_evaluated=True)
    check(outcomes["half_loaded"], tables_ok=1, models_ok=0, stage2_evaluated=False)
    # ---- Reward part 2: rows lined up by key, columns all-or-nothing
    def model_score(name: str) -> float:
        return round(outcomes[name].grade["model_scores"]["customer_totals"], 6)

    assert model_score("perfect") == 1.0
    # Right rows; of the 3 columns besides the key, 2 are right in every row.
    check(outcomes["partly_right"], tables_ok=2, models_ok=0, stage2_evaluated=True)
    assert model_score("partly_right") == round(2 / 3, 6)
    # Every value right but one row too many: 4 of 5 rows line up. (Row by row, as in
    # the benchmark's own check, this would fail every column and score 0.)
    check(outcomes["extra_row"], tables_ok=2, models_ok=0, stage2_evaluated=True)
    assert model_score("extra_row") == 0.8
    # The cancelled-orders mistake: one row too many AND two of three columns wrong -> 4/5 x 1/3.
    check(outcomes["wrong_transform"], tables_ok=2, models_ok=0, stage2_evaluated=True)
    assert model_score("wrong_transform") == round(4 / 5 / 3, 6)

    # ---- Reward part 1: the values in the source tables, not just row counts
    def table_scores(name: str) -> dict:
        return outcomes[name].grade["table_scores"]

    assert table_scores("perfect") == {"customers": 1.0, "orders": 1.0}
    assert table_scores("half_loaded") == {"customers": 1.0, "orders": 0.0}
    assert table_scores("double_load") == {"customers": 0.0, "orders": 1.0}  # every value appears twice
    assert table_scores("do_nothing") == {"customers": 0.0, "orders": 0.0}
    # Same rule as ELT-Bench's evaluator: data models are not checked unless stage 1 fully passed.
    check(outcomes["double_load"], tables_ok=1, models_ok=0, stage2_evaluated=False)
    assert outcomes["double_load"].grade["tables_wrong_size"] == ["customers"]

    for name, outcome in outcomes.items():
        assert outcome.stop_reason == "tool_stopped", name  # all of them called submit
        assert outcome.reward == reward_from_grade(outcome.grade), name  # the reward IS the grade, nothing else
    # Properties any sensible reward formula must keep:
    assert outcomes["do_nothing"].reward == 0.0
    assert outcomes["perfect"].reward == max(outcome.reward for outcome in outcomes.values())
    ranking = ["perfect", "extra_row", "partly_right", "wrong_transform", "load_only", "half_loaded", "do_nothing"]
    rewards = [outcomes[name].reward for name in ranking]
    assert rewards == sorted(rewards, reverse=True) and len(set(rewards)) == len(rewards), dict(zip(ranking, rewards))


def test_every_ending_is_graded():
    """An attempt can end four ways. All four must reach the grader."""
    outcomes, _, policy = asyncio.run(play({
        "submits": [*PIPELINE, SUBMIT],
        "stops_talking": [*PIPELINE, say("The pipeline is finished.")],
        "runs_out_of_turns": [*PIPELINE, LOOK],  # never submits
    }, max_turns=8))
    assert outcomes["submits"].stop_reason == "tool_stopped"
    assert outcomes["stops_talking"].stop_reason == "completed"
    assert outcomes["runs_out_of_turns"].stop_reason == "max_turns"
    assert outcomes["runs_out_of_turns"].turns == 8
    for outcome in outcomes.values():
        check(outcome, tables_ok=2, models_ok=1, stage2_evaluated=True)

    # The fourth ending: the token budget. Give the attempt room for a few turns only.
    budget_before = elt_env.MAX_TRAJECTORY_TOKENS
    elt_env.MAX_TRAJECTORY_TOKENS = policy.first_prompt_tokens + 700
    try:
        outcomes, _, _ = asyncio.run(play({"runs_out_of_tokens": [LOAD_CUSTOMERS, LOAD_ORDERS, LOOK]}, max_turns=200))
    finally:
        elt_env.MAX_TRAJECTORY_TOKENS = budget_before
    assert outcomes["runs_out_of_tokens"].stop_reason == "max_tokens"
    check(outcomes["runs_out_of_tokens"], tables_ok=2, models_ok=0, stage2_evaluated=True)


def test_cut_off_setting():
    """ZERO_REWARD_WHEN_CUT_OFF decides what a cut-off attempt scores. Either way it is graded."""
    setting_before = elt_env.ZERO_REWARD_WHEN_CUT_OFF
    try:
        for zero_when_cut_off in (False, True):
            elt_env.ZERO_REWARD_WHEN_CUT_OFF = zero_when_cut_off
            outcomes, _, _ = asyncio.run(play({"cut_off": [*PIPELINE, LOOK], "submits": [*PIPELINE, SUBMIT]}, max_turns=8))
            check(outcomes["cut_off"], tables_ok=2, models_ok=1, stage2_evaluated=True)
            assert outcomes["submits"].reward == reward_from_grade(outcomes["submits"].grade)
            expected = 0.0 if zero_when_cut_off else reward_from_grade(outcomes["cut_off"].grade)
            assert outcomes["cut_off"].reward == expected, (zero_when_cut_off, outcomes["cut_off"].reward)
    finally:
        elt_env.ZERO_REWARD_WHEN_CUT_OFF = setting_before


def test_rollouts_become_training_data():
    """Everything up to the Tinker API call: rewards from execution become the
    advantages that weight each attempt's tokens in the RL update."""
    outcomes, group, _ = asyncio.run(play({"perfect": [*PIPELINE, SUBMIT], "load_only": [LOAD_CUSTOMERS, LOAD_ORDERS, SUBMIT]}))
    assert outcomes["perfect"].reward > outcomes["load_only"].reward
    [advantages] = compute_advantages([group])
    assert abs(float(advantages.sum())) < 1e-6  # centred within the group
    assert float(advantages.max()) > 0 > float(advantages.min())  # the better attempt is pushed up, the other down
    data, _ = assemble_training_data([group], [advantages], include_provenance=False)
    assert len(data) > 0


def test_grader_check_and_dataset():
    """The fail-fast grader check passes on an empty warehouse, and the dataset
    builder (what training is configured with) produces working groups."""
    grade = asyncio.run(check_grader(TASK, LocalDestination()))
    assert (grade["tables_ok"], grade["tables_total"], grade["models_total"]) == (0, 2, 1)

    async def one_batch():
        dataset, _ = await ELTDatasetBuilder(
            tasks=(TASK, TASK), model_name=MODEL_NAME, group_size=2, groups_per_batch=1, max_turns=12,
            destination_name="local", sandbox="local",
        )()
        assert len(dataset) == 2
        [builder] = dataset.get_batch(0)
        policy = ScriptedPolicy({"a": [*PIPELINE, SUBMIT], "b": [SUBMIT]})
        group = await do_group_rollout(builder, policy, termination=elt_env.rollout_rules(12).termination)
        return sorted(group.get_total_rewards())

    low, high = asyncio.run(one_batch())
    assert low == 0.0 and high > 0.0


def test_shortcuts_earn_nothing():
    """Reward hacking probes: two ways to collect credit without doing the work."""
    ids_only = "CREATE TABLE customer_totals AS SELECT customer_id FROM customers WHERE customer_id IN (1, 2, 3, 5);"
    outcomes, _, _ = asyncio.run(play({
        # 1. Invent the source tables: right NAMES and ROW COUNTS (and even the right
        #    ids, which just count 1, 2, 3, ...), nothing extracted. The benchmark's
        #    stage-1 check counts rows, so it is fooled. The reward compares values.
        "invented_tables": [call("write_file", path="elt/junk.sql", content=JUNK_SQL), bash("python elt_local.py run elt/junk.sql"),
                            *transform(GOOD_SQL), SUBMIT],
        # 2. Load properly, then "build" a data model that only lists the right ids.
        "ids_only": [LOAD_CUSTOMERS, LOAD_ORDERS, *transform(ids_only), SUBMIT],
    }))
    invented = outcomes["invented_tables"]
    check(invented, tables_ok=2, models_ok=0, stage2_evaluated=True)  # the row-count check is fooled ...
    assert invented.grade["table_scores"] == {"customers": 0.0, "orders": 0.0}  # ... the content check is not
    assert invented.reward == 0.0

    listed = outcomes["ids_only"]
    assert listed.grade["model_details"]["customer_totals"]["row_share"] == 1.0  # the right rows ...
    assert listed.grade["model_scores"] == {"customer_totals": 0.0}  # ... but nothing computed, so no credit
    assert listed.reward == reward_from_grade({**listed.grade, "model_scores": {"customer_totals": 0.0}})


def test_grader_failure_is_an_error_not_a_zero():
    """If the grader breaks, the attempt must not quietly get a reward of 0:
    a reward that did not come from execution must never be trained on. The
    error has to reach the cookbook (which stops, or skips the group when
    training), and the attempt's container and warehouse must still be removed."""

    class BrokenGrader(LocalDestination):
        async def grade(self, task, database, run_id):
            raise RuntimeError("the grader is broken")

    async def attempt_with_broken_grader():
        builder = ELTEnvGroupBuilder(
            TASK, MODEL_NAME, group_size=1, max_turns=12,
            destination=BrokenGrader(), sandbox_factory=local_sandbox_factory,
        )
        try:
            await do_group_rollout(builder, ScriptedPolicy({"a": [SUBMIT]}), termination=elt_env.rollout_rules(12).termination)
        except RuntimeError as error:
            return builder, str(error)
        return builder, None

    builder, error = asyncio.run(attempt_with_broken_grader())
    assert error == "the grader is broken", "a broken grader was not reported"
    assert all(attempt.cleaned and not Path(attempt.database).exists() for attempt in builder.attempts)


if __name__ == "__main__":
    tests = [value for name, value in list(globals().items()) if name.startswith("test_") and callable(value)]
    for test in tests:
        test()
        print(f"PASSED  {test.__name__}")
    print(f"\nALL {len(tests)} LOCAL INTEGRATION TESTS PASSED (no credentials used)")
