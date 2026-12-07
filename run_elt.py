"""Run the real ELT-Bench environment.

Three commands, from the elt-rl-env folder:

    uv run run_elt.py scripted   no model: fixed commands through the real environment
    uv run run_elt.py rollout    a Tinker model attempts the task (nothing is trained)
    uv run run_elt.py train      RL training step(s) on the task

All three need Docker Desktop running with Airbyte and the source containers,
and the Snowflake setup. `rollout` and `train` also need Tinker access.
"""

import asyncio
import json
import logging
import sys
from datetime import datetime

from tinker_cookbook.renderers.base import Message, ToolCall, get_text_content

from elt_env import (
    ELTDatasetBuilder, ELTEnvGroupBuilder, check_grader, hide_secrets, load_score, make_destination,
    reward_from_grade, rollout_rules, transform_score,
)

# --------------------------------------------------------------------------
# SETTINGS
# --------------------------------------------------------------------------

TASK = "books"  # an official ELT-Bench task whose source data is loaded (see the README)
DESTINATION = "snowflake"  # a warehouse name known to destinations.make_destination
MODEL_NAME = "thinkingmachines/Inkling-2-Mini:peft:65536:free"

MAX_TURNS = 80  # most model messages per attempt
MAX_TOKENS = 4096  # most tokens the model may write in one message
ROLLOUT_GROUP_SIZE = 1  # attempts made by the rollout command

TRAIN_GROUP_SIZE = 2  # attempts per group when training (they run at the same time)
TRAIN_GROUPS_PER_BATCH = 1
TRAIN_STEPS = 1
LEARNING_RATE = 1e-5


def call(name: str, **arguments) -> Message:
    """Build the message a model would send to call one tool."""
    tool_call = ToolCall(function=ToolCall.FunctionBody(name=name, arguments=json.dumps(arguments)))
    return {"role": "assistant", "content": "", "tool_calls": [tool_call]}


def print_grade(attempt) -> None:
    grade = attempt.reward.last_grade if attempt.reward else None
    if not grade:
        print("[grade]       (the grader did not run)")
        return
    total = grade["tables_total"]
    print(f"[grade]       loading, row counts:  {grade['tables_ok']}/{total} tables"
          f" (the benchmark's stage 1 passed: {grade['stage1_ok']})")
    if grade.get("content_checked"):
        print(f"[grade]       loading, values:      {grade['tables_identical']}/{total} tables fully right,"
              f" score {load_score(grade):.2f}")
        for table, detail in sorted((grade.get("tables_not_identical") or {}).items()):
            print(f"[grade]         {table}: {detail}")
        if grade.get("content_error"):
            print(f"[grade]         checker problem: {hide_secrets(str(grade['content_error']))[:400]}")
    else:
        print(f"[grade]       loading, values:      NOT CHECKED, scored by row counts ({load_score(grade):.2f})."
              f" Reason: {hide_secrets(str(grade.get('content_error', '')))[:300]}")
    print(f"[grade]       transforming:         {grade['models_ok']}/{grade['models_total']} data models fully right,"
          f" score {transform_score(grade):.2f} (evaluated: {grade['stage2_evaluated']})")
    for name, detail in sorted((grade.get("model_details") or {}).items()):
        print(f"[grade]         {name}: rows {detail['row_share']:.2f} x columns {detail['column_share']:.2f}"
              f" = {detail['score']:.2f}")
    if grade.get("evaluator_error"):
        print(f"[grade]       evaluator message: {hide_secrets(grade['evaluator_error'])[:300]}")


async def check_grader_first() -> None:
    """Grade an empty database before a long run, so a broken grader shows up
    in under a minute instead of at the very end."""
    print("Checking the grader on an empty database first (under a minute) ...")
    grade = await check_grader(TASK, make_destination(DESTINATION))
    print(f"Grader OK: an empty warehouse scores {grade['tables_ok']}/{grade['tables_total']} tables"
          f" and {grade['models_ok']}/{grade['models_total']} data models.")
    if grade.get("ground_truth"):
        print(f"Answer files read from: {grade['ground_truth']}")
    if grade.get("content_checked"):
        print("Content check OK: loading will be scored on the tables' values.\n")
    else:
        print("WARNING: the content check did not run, so loading will be scored by ROW COUNTS only."
              f"\n         Reason: {hide_secrets(str(grade.get('content_error', '')))[:400]}\n")


# --------------------------------------------------------------------------
# 1. SCRIPTED: the whole environment, without a model
# --------------------------------------------------------------------------


async def run_scripted() -> None:
    """A do-nothing 'agent': a few harmless commands, then submit.

    Expected: every step works and the reward is 0.0, because no data was
    loaded. This exercises the reset, the sandbox, the tools, the grader and
    the cleanup, end to end.
    """
    builder = ELTEnvGroupBuilder(
        TASK, MODEL_NAME, group_size=1, max_turns=10, destination=make_destination(DESTINATION))
    steps = [
        call("bash", command="ls"),
        call("bash", command="grep -A3 '" + DESTINATION + ":' config.yaml | grep -v password; head -4 data_model.yaml"),
        call("write_file", path="elt/notes.txt", content="hello from the scripted check\n"),
        call("bash", command="cat elt/notes.txt"),
        call("bash", command="cd elt && terraform init -input=false 2>&1 | tail -4"),
        call("submit"),
    ]
    print("Preparing one attempt (resetting the warehouse, starting a sandbox) ...")
    try:
        await builder.make_envs()
        attempt = builder.attempts[0]
        print(f"Attempt {attempt.run_id}: database {attempt.database}, sandbox {attempt.sandbox.sandbox_id}\n")
        message_env = attempt.env.message_env
        await message_env.initial_observation()
        result = None
        for message in steps:
            result = await message_env.step(message)
            tool_call = message["tool_calls"][0]
            print(f"[action]      {tool_call.function.name}({hide_secrets(tool_call.function.arguments)[:90]})")
            print(f"[observation] {hide_secrets(str(result.next_messages[-1]['content']))[:400]}\n")
            if result.episode_done:
                break
        # Grading is done for the whole group once every attempt has stopped.
        [(reward, _metrics)] = await builder.compute_group_rewards([], [attempt.env])
        print_grade(attempt)
        print(f"[reward]      {reward}")
        ok = result.episode_done and reward == 0.0 and attempt.reward.last_grade.get("tables_total", 0) > 0
    finally:
        print("\nCleaning up (removing the sandbox, dropping the database) ...")
        await builder.cleanup()
    for attempt in builder.attempts:
        for note in attempt.notes:
            print(f"[cleanup note] {hide_secrets(str(note))}")
    print("\nSCRIPTED CHECK PASSED" if ok else "\nSCRIPTED CHECK FAILED: see the output above")


# --------------------------------------------------------------------------
# 2. ROLLOUT: a real model attempts the task
# --------------------------------------------------------------------------


STOP_REASONS = {
    "tool_stopped": "the model called submit",
    "completed": "the model stopped calling tools",
    "max_turns": "CUT OFF: the turn limit was reached",
    "max_tokens": "CUT OFF: the token budget was used up",
    "max_tool_calls": "CUT OFF: the tool-call limit was reached",
    "context_overflow": "CUT OFF: the conversation no longer fits in the model's context",
    "parse_error": "the model's tool calls could not be read",
}


def print_attempt(number: int, attempt, reward: float, trajectory=None) -> None:
    print(f"\n=== attempt {number} ({attempt.run_id}) ===")
    for message in attempt.env.message_env.history:
        if message["role"] == "assistant":
            # Secrets are hidden before shortening, so a cut cannot expose part of one.
            text = hide_secrets((get_text_content(message) or "").strip())
            if text:
                print(f"[model says]  {text[:200]}")
            for tool_call in message.get("tool_calls") or []:
                print(f"[action]      {tool_call.function.name}({hide_secrets(tool_call.function.arguments)[:120]})")
        elif message["role"] == "tool":
            print(f"[observation] {hide_secrets(str(message['content']))[:160]}")
    if trajectory is not None:
        reason = STOP_REASONS.get(trajectory.stop_reason, trajectory.stop_reason)
        print(f"[ended]       after {len(trajectory.transitions)} model turns: {reason}")
    print_grade(attempt)
    grade = attempt.reward.last_grade if attempt.reward else None
    graded = reward_from_grade(grade) if grade else None
    if graded is not None and abs(graded - reward) > 1e-9:
        print(f"[reward]      {reward}  (the grade was worth {graded:.3f}; set to 0 because the attempt was cut off)")
    else:
        print(f"[reward]      {reward}")


async def run_rollout() -> None:
    import tinker
    from tinker_cookbook.completers import TinkerTokenCompleter
    from tinker_cookbook.rl.rollouts import do_group_rollout

    await check_grader_first()
    service_client = tinker.ServiceClient()
    sampling_client = await service_client.create_sampling_client(base_model=MODEL_NAME)
    policy = TinkerTokenCompleter(sampling_client, max_tokens=MAX_TOKENS)

    builder = ELTEnvGroupBuilder(
        TASK, MODEL_NAME, group_size=ROLLOUT_GROUP_SIZE, max_turns=MAX_TURNS,
        destination=make_destination(DESTINATION))
    print(f"Starting {ROLLOUT_GROUP_SIZE} attempt(s) at '{TASK}' with up to {MAX_TURNS} turns each.")
    print("Each command the model runs is logged below as it happens. This can take a long time.\n")
    group = await do_group_rollout(builder, policy, termination=rollout_rules(MAX_TURNS).termination)

    rewards = group.get_total_rewards()
    attempts = zip(builder.attempts, rewards, group.trajectories_G)
    for number, (attempt, reward, trajectory) in enumerate(attempts, start=1):
        print_attempt(number, attempt, reward, trajectory)
    print(f"\nRewards for the group: {rewards}")


# --------------------------------------------------------------------------
# 3. TRAIN: RL optimization step(s) with rewards from real execution
# --------------------------------------------------------------------------


class NoTranscripts(logging.Filter):
    """Keeps the full transcripts that the cookbook's training loop logs off the terminal."""

    def filter(self, record: logging.LogRecord) -> bool:
        return "====== Trajectory Group ======" not in record.getMessage()


async def run_train() -> None:
    from tinker_cookbook.rl import train

    logging.getLogger("tinker_cookbook.rl.train").addFilter(NoTranscripts())
    await check_grader_first()
    log_path = f"runs/elt_{TASK}/{datetime.now().strftime('%Y-%m-%d-%H-%M-%S')}"
    config = train.Config(
        model_name=MODEL_NAME,
        recipe_name="elt_bench_rl",
        dataset_builder=ELTDatasetBuilder(
            tasks=(TASK,) * (TRAIN_GROUPS_PER_BATCH * TRAIN_STEPS),
            model_name=MODEL_NAME,
            group_size=TRAIN_GROUP_SIZE,
            groups_per_batch=TRAIN_GROUPS_PER_BATCH,
            max_turns=MAX_TURNS,
            destination_name=DESTINATION,
        ),
        learning_rate=LEARNING_RATE,
        max_tokens=MAX_TOKENS,
        log_path=log_path,
        max_steps=TRAIN_STEPS,
        termination=rollout_rules(MAX_TURNS).termination,
        eval_every=0,
        save_every=0,
    )
    await train.main(config)
    print(f"\nDone. Logs and metrics are in {log_path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("elt_env").setLevel(logging.INFO)  # show each command as it runs

    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    commands = {"scripted": run_scripted, "rollout": run_rollout, "train": run_train}
    if mode not in commands:
        raise SystemExit("Usage: uv run run_elt.py scripted | rollout | train")
    asyncio.run(commands[mode]())
