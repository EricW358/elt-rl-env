"""Step 3: a real model on the toy task, then one RL training step.

This file reuses your tools, reward and warehouse from elt_tool_env.py and
toy_elt_env.py unchanged. It adds the cookbook's training plumbing around them.

Needs Tinker access. Log in once with:
    uv run tinker auth login

Two commands:
    uv run elt_rl.py rollout     the model attempts the task a few times; nothing is trained
    uv run elt_rl.py train       RL training steps (TRAIN_STEPS of them) using rewards from new attempts

Adapted from the cookbook's Harbor recipe (recipes/harbor_rl/harbor_env.py and
train.py in your clone). Reading those next to this file shows where each
piece comes from.
"""

import asyncio
import csv
import sys
import tempfile
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import chz
import tinker
from tinker_cookbook import model_info, tokenizer_utils
from tinker_cookbook.completers import TinkerTokenCompleter
from tinker_cookbook.renderers import get_renderer
from tinker_cookbook.renderers.base import get_text_content
from tinker_cookbook.rl import train
from tinker_cookbook.rl.rollout_presets import RolloutConfig, default_rollout_config_for_model
from tinker_cookbook.rl.rollouts import do_group_rollout
from tinker_cookbook.rl.types import Env, EnvGroupBuilder, RLDataset, RLDatasetBuilder
from tinker_cookbook.tool_use import build_agent_tool_env

from elt_tool_env import ELTReward, ELTTools
from toy_elt_env import INSTRUCTION, SOURCE_ROWS, SQLiteWarehouse

# --------------------------------------------------------------------------
# SETTINGS: placeholders. Each one is a decision you can change and defend.
# --------------------------------------------------------------------------

# The free model on Tinker's price list. Any model id from that list works here.
MODEL_NAME = "thinkingmachines/Inkling-2-Mini:peft:65536:free"

MAX_TURNS = 15  # most model messages per attempt

# Part of the prompt. The tool descriptions are added automatically from the
# docstrings in ELTTools. The model is told its turn budget, because an attempt
# that is cut off by the limit gets no credit.
SYSTEM_PROMPT = (
    "You are a data engineer working in a data warehouse. "
    "Use the tools to complete the task described by the user. "
    f"You have at most {MAX_TURNS} turns. An attempt that runs out of turns "
    "without calling submit gets no credit, so call submit as soon as the "
    "pipeline is finished."
)

GROUP_SIZE = 4  # attempts at the same task whose rewards are compared with each other
GROUPS_PER_BATCH = 2  # groups used for one training step
TRAIN_STEPS = 3  # optimization steps for the train command
MAX_TOKENS = 2048  # most tokens the model may write in one message
LEARNING_RATE = 1e-5  # the Harbor recipe's value; fine for a short demonstration


def rollout_rules(model_name: str, max_turns: int) -> RolloutConfig:
    """This model's default rollout rules, with our own turn limit.

    For Inkling models the cookbook applies a preset that includes a 10-turn
    cap enforced by the rollout loop itself. Passing max_turns to
    build_agent_tool_env alone does not lift that cap, so the limit is set
    inside the rules here.
    """
    rules = default_rollout_config_for_model(model_name)
    return chz.replace(rules, limits=chz.replace(rules.limits, max_turns=max_turns))


# --------------------------------------------------------------------------
# 1. ENV GROUP BUILDER: makes several fresh attempts at the same task
# --------------------------------------------------------------------------
# RL compares attempts at the SAME task: the ones that scored above the group
# average are reinforced, the ones below are discouraged. So the cookbook asks
# for environments in groups. Each environment still gets its own folder and
# its own warehouse, exactly like make_env() in elt_tool_env.py.


class ToyELTEnvGroupBuilder(EnvGroupBuilder):
    def __init__(self, model_name: str, group_size: int, max_turns: int):
        self.model_name = model_name
        self.group_size = group_size
        self.max_turns = max_turns
        self.envs: list = []  # kept so the attempts can be printed afterwards

    async def make_envs(self) -> Sequence[Env]:
        # The renderer turns messages into the model's tokens and back.
        tokenizer = tokenizer_utils.get_tokenizer(self.model_name)
        renderer_name = model_info.get_recommended_renderer_name(self.model_name)
        renderer = get_renderer(renderer_name, tokenizer)

        self.envs = []
        for _ in range(self.group_size):
            # A fresh, isolated attempt: new folder, new source file, new warehouse.
            workdir = Path(tempfile.mkdtemp(prefix="elt_env_"))
            with open(workdir / "orders.csv", "w", newline="") as file:
                csv.writer(file).writerows([("customer", "amount"), *SOURCE_ROWS])
            warehouse = SQLiteWarehouse(workdir / "warehouse.db")

            tools = ELTTools(warehouse, workdir)
            tool_list = [tools.load, tools.sql, tools.submit]

            # System prompt + tool descriptions, in the format this model expects.
            prefix = renderer.create_conversation_prefix_with_tools(
                tools=[tool.to_spec() for tool in tool_list],
                system_prompt=SYSTEM_PROMPT,
            )
            self.envs.append(
                # The same environment class as before (AgentToolMessageEnv),
                # wrapped so it speaks tokens instead of messages.
                build_agent_tool_env(
                    renderer=renderer,
                    tools=tool_list,
                    initial_messages=prefix + [{"role": "user", "content": INSTRUCTION}],
                    reward_fn=ELTReward(warehouse),
                    rollout_config=rollout_rules(self.model_name, self.max_turns),
                )
            )
        return self.envs

    def logging_tags(self) -> list[str]:
        return ["toy_elt"]


# --------------------------------------------------------------------------
# 2. DATASET: hands the trainer batches of group builders
# --------------------------------------------------------------------------
# There is only one toy task, so every group is the same task. With real
# ELT-Bench tasks, each group would be a different task.


class ToyELTDataset(RLDataset):
    def __init__(self, builders: list[ToyELTEnvGroupBuilder], batch_size: int):
        self.builders = builders
        self.batch_size = batch_size

    def get_batch(self, index: int) -> Sequence[EnvGroupBuilder]:
        start = index * self.batch_size
        return self.builders[start : start + self.batch_size]

    def __len__(self) -> int:
        return len(self.builders) // self.batch_size


@chz.chz
class ToyELTDatasetBuilder(RLDatasetBuilder):
    model_name: str
    group_size: int
    groups_per_batch: int
    max_turns: int
    num_batches: int = 1

    async def __call__(self) -> tuple[RLDataset, RLDataset | None]:
        builders = [
            ToyELTEnvGroupBuilder(self.model_name, self.group_size, self.max_turns)
            for _ in range(self.groups_per_batch * self.num_batches)
        ]
        return ToyELTDataset(builders, self.groups_per_batch), None  # no test set


# --------------------------------------------------------------------------
# 3. ROLLOUT: let the model attempt the task (no training)
# --------------------------------------------------------------------------


def print_attempt(number: int, history: list, reward: float) -> None:
    """Print what the model did in one attempt, in the same style as before."""
    print(f"\n=== attempt {number} ===")
    for message in history:
        if message["role"] == "assistant":
            text = (get_text_content(message) or "").strip()
            if text:
                print(f"[model says]  {text[:200]}")
            for tool_call in message.get("tool_calls") or []:
                print(f"[action]      {tool_call.function.name}({tool_call.function.arguments[:80]})")
        elif message["role"] == "tool":
            print(f"[observation] {str(message['content'])[:100]}")
    print(f"[reward]      {reward}")


async def run_rollout() -> None:
    service_client = tinker.ServiceClient()
    sampling_client = await service_client.create_sampling_client(base_model=MODEL_NAME)
    # The "policy" is the model: given the tokens so far, it samples the next message.
    policy = TinkerTokenCompleter(sampling_client, max_tokens=MAX_TOKENS)

    builder = ToyELTEnvGroupBuilder(MODEL_NAME, GROUP_SIZE, MAX_TURNS)
    # The cookbook's loop: make the envs, let the model act until each is done.
    # `termination` applies the same reward rule the trainer uses for this
    # model: an attempt that is cut off by a limit (for example max turns)
    # has its reward capped at 0, even if the warehouse ended up correct.
    group = await do_group_rollout(
        builder,
        policy,
        termination=rollout_rules(MODEL_NAME, MAX_TURNS).termination,
    )

    rewards = group.get_total_rewards()
    for number, (env, reward) in enumerate(zip(builder.envs, rewards), start=1):
        print_attempt(number, env.message_env.history, reward)
    print(f"\nRewards for the group: {rewards}")


# --------------------------------------------------------------------------
# 4. TRAIN: one RL optimization step
# --------------------------------------------------------------------------


async def run_train() -> None:
    log_path = f"runs/toy_elt/{datetime.now().strftime('%Y-%m-%d-%H-%M-%S')}"
    config = train.Config(
        model_name=MODEL_NAME,
        recipe_name="toy_elt_rl",
        dataset_builder=ToyELTDatasetBuilder(
            model_name=MODEL_NAME,
            group_size=GROUP_SIZE,
            groups_per_batch=GROUPS_PER_BATCH,
            max_turns=MAX_TURNS,
            num_batches=TRAIN_STEPS,
        ),
        learning_rate=LEARNING_RATE,
        max_tokens=MAX_TOKENS,
        log_path=log_path,
        max_steps=TRAIN_STEPS,
        eval_every=0,  # no evaluation runs
        save_every=0,  # no periodic checkpoints
    )
    # Samples GROUPS_PER_BATCH groups of attempts, grades them with your reward
    # function, and sends one policy-gradient update to Tinker.
    await train.main(config)
    print(f"\nDone. Logs and metrics are in {log_path}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "rollout":
        asyncio.run(run_rollout())
    elif mode == "train":
        asyncio.run(run_train())
    else:
        print("Usage: uv run elt_rl.py rollout   |   uv run elt_rl.py train")