"""The ELT environment for tinker-cookbook RL.

One attempt at one ELT task:

    1. an empty namespace in the warehouse    (Destination.reset)
    2. a sandbox holding the task files       (Docker, or a folder in the local test)
    3. the model works with three tools       (ELTTools: bash, write_file, submit)
    4. the warehouse is graded by execution   (Destination.grade -> reward_from_grade)
    5. everything is deleted                  (cleanup)

Nothing here is warehouse-specific; that lives in destinations.py.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import shutil
import tempfile
import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any

import chz
import yaml
from tinker_cookbook import model_info, tokenizer_utils
from tinker_cookbook.renderers import get_renderer
from tinker_cookbook.renderers.base import Message
from tinker_cookbook.rl.rollout_presets import RolloutConfig, agentic
from tinker_cookbook.rl.types import Env, EnvGroupBuilder, RLDataset, RLDatasetBuilder
from tinker_cookbook.sandbox import SandboxInterface
from tinker_cookbook.tool_use import ToolResult, build_agent_tool_env, simple_tool_result, tool

from destinations import Destination, HostOpError, make_destination
from docker_sandbox import DockerSandbox
from local_sandbox import LocalSandbox

logger = logging.getLogger(__name__)

WORKSPACE = "/workspace"  # the model's working folder inside every sandbox

# ==========================================================================
# SECRETS: the task's config.yaml holds real passwords and tokens. The model
# needs them, but they must not appear in what this machine prints or logs.
# ==========================================================================

SECRET_KEY_WORDS = ("password", "secret", "token")
MIN_SECRET_LENGTH = 10  # shorter values are local dummies; hiding them would garble the output
_known_secrets: set[str] = set()


def remember_secrets(config: Any) -> None:
    """Record every long password / secret / token value found in a config.

    A password next to a user name is also recorded in its base64
    "user:password" form (the HTTP Basic header), which can be decoded back.
    """
    if isinstance(config, dict):
        users = [
            value for key, value in config.items()
            if isinstance(value, str) and any(word in str(key).lower() for word in ("user", "login", "email"))
        ]
        for key, value in config.items():
            is_secret_key = any(word in str(key).lower() for word in SECRET_KEY_WORDS)
            if is_secret_key and isinstance(value, str) and len(value) >= MIN_SECRET_LENGTH:
                _known_secrets.add(value)
                for user in users:
                    _known_secrets.add(base64.b64encode(f"{user}:{value}".encode()).decode())
            else:
                remember_secrets(value)
    elif isinstance(config, list):
        for item in config:
            remember_secrets(item)


def hide_secrets(text: str) -> str:
    """Replace every recorded secret that appears in `text`."""
    for secret in sorted(_known_secrets, key=len, reverse=True):
        text = text.replace(secret, "[secret hidden]")
    return text


def _hide_secrets_in_all_logs() -> None:
    """Pass every log line, from any library, through hide_secrets. (The
    cookbook's training loop logs transcripts, which contain the passwords.)"""
    make_record = logging.getLogRecordFactory()
    if getattr(make_record, "hides_secrets", False):
        return

    def make_clean_record(*args, **kwargs):
        record = make_record(*args, **kwargs)
        if _known_secrets:
            try:
                message = record.getMessage()
            except Exception:
                return record
            cleaned = hide_secrets(message)
            if cleaned != message:
                record.msg, record.args = cleaned, None
        return record

    make_clean_record.hides_secrets = True
    logging.setLogRecordFactory(make_clean_record)


_hide_secrets_in_all_logs()

# ==========================================================================
# SETTINGS
# ==========================================================================

COMMAND_TIMEOUT_SECONDS = 600  # longest one shell command may run (ELT-Bench's own runner uses 600)
MAX_TOOL_OUTPUT_CHARS = 2000  # tool output shown to the model; longer output is cut in the middle
MAX_TRAJECTORY_TOKENS = 65536  # total tokens one attempt may use (the free model's context is 64K)

# What an attempt scores when a limit stops it before it calls `submit`.
#   False: whatever is in the warehouse at that moment is graded.
#   True:  0 (the cookbook's default).
ZERO_REWARD_WHEN_CUT_OFF = False

# The prompt states the rule, so it must match the setting above.
CUT_OFF_RULE_TEXT = {
    True: "An attempt that a limit cuts off before it calls submit gets no credit, so submit as soon as the pipeline is finished.",
    False: "Your work is graded when you call submit or when a limit cuts the attempt off, whichever comes first, so get the data loaded and transformed early.",
}


def reward_from_grade(grade: dict[str, Any]) -> float:
    """The reward: one number from 0 to 1, from what the grader found in the warehouse.

    Half for loading: the share of source tables in which every value is right.
    Half for transforming: per data model, row share x column share with rows
    lined up by the model's key (the key earns nothing), averaged over the
    data models. As in ELT-Bench, data models count only if its stage-1 check
    (row counts) passed.
    """
    return 0.5 * load_score(grade) + 0.5 * transform_score(grade)


def load_score(grade: dict[str, Any]) -> float:
    """The share of source tables in which every value is right (0 to 1)."""
    scores = grade.get("table_scores")
    if not scores:
        return grade["tables_ok"] / max(grade["tables_total"], 1)
    return sum(scores.values()) / len(scores)


def transform_score(grade: dict[str, Any]) -> float:
    """Average over the data models of row share x column share (0 to 1)."""
    scores = grade.get("model_scores")
    if not scores:
        return grade["models_ok"] / max(grade["models_total"], 1)
    return sum(scores.values()) / len(scores)


def rollout_rules(max_turns: int) -> RolloutConfig:
    """The cookbook's "agentic" rollout rules, with this environment's limits
    and cut-off setting."""
    rules = agentic()
    limits = chz.replace(
        rules.limits,
        max_turns=max_turns,
        max_tool_calls=max(30, 2 * max_turns),
        max_trajectory_tokens=MAX_TRAJECTORY_TOKENS,
    )
    termination = chz.replace(rules.termination, zero_reward_on_limit=ZERO_REWARD_WHEN_CUT_OFF)
    return chz.replace(rules, limits=limits, termination=termination)


# ==========================================================================
# PROMPT: the destination supplies the job description and the task steps;
# the part about tools and limits is the same for every task.
# ==========================================================================

TOOLS_AND_RULES = """
TOOL USAGE:
  - bash: run a shell command inside the container (terraform, dbt, python, cat, ls, grep, head, tail). A command is stopped after {command_minutes} minutes. Output longer than {max_output_chars} characters is cut in the middle, so prefer targeted commands such as grep or head.
  - write_file: create or overwrite a file with the given content. Use this for all file edits.
  - submit: call this exactly once when the pipeline is finished, or when you are giving up. Your work is graded after you submit.

You have at most {max_turns} turns. {cut_off_rule}
Everything you write and read also counts against a total budget of about {token_budget} tokens, and the attempt is cut off when it is used up. Read only what you need: search long files with grep instead of printing them whole.
A reply without a tool call ends the attempt, so keep calling tools until you submit.
First state briefly what you are going to do next, then make the tool call, and wait for the result before continuing.
"""


def build_prompts(destination: Destination, task: str, max_turns: int) -> tuple[str, str]:
    """The system prompt and the first user message for one attempt."""
    names = {
        "destination": destination.display_name,
        "task": task,
        "max_turns": max_turns,
        "cut_off_rule": CUT_OFF_RULE_TEXT[ZERO_REWARD_WHEN_CUT_OFF],
        "max_output_chars": f"{MAX_TOOL_OUTPUT_CHARS:,}",
        "command_minutes": COMMAND_TIMEOUT_SECONDS // 60,
        "token_budget": f"{MAX_TRAJECTORY_TOKENS:,}",
    }
    system_prompt = (destination.system_intro + TOOLS_AND_RULES).format(**names)
    return system_prompt, destination.task_instruction.format(**names)


# ==========================================================================
# TOOLS: what the model is allowed to do
# ==========================================================================


def clip_middle(text: str, limit: int) -> str:
    """Keep the start and the end of long output, and say what was cut."""
    if len(text) <= limit:
        return text
    half = limit // 2
    omitted = len(text) - 2 * half
    return f"{text[:half]}\n[... {omitted} characters omitted from the middle ...]\n{text[-half:]}"


class ELTTools:
    """The tools of one attempt. They act on that attempt's sandbox."""

    def __init__(self, sandbox: SandboxInterface, label: str = ""):
        self.sandbox = sandbox
        self.label = label

    @tool
    async def bash(
        self,
        command: Annotated[str, "The shell command to run. It runs in /workspace."],
    ) -> ToolResult:
        """Run a shell command inside the container and return its exit code and output."""
        # Secrets are hidden before shortening, so a cut cannot expose part of one.
        logger.info("[%s] $ %s", self.label, hide_secrets(command).replace("\n", " ")[:160])
        result = await self.sandbox.run_command(command, workdir=WORKSPACE, timeout=COMMAND_TIMEOUT_SECONDS)
        output = f"exit code: {result.exit_code}\n--- stdout ---\n{result.stdout}"
        if result.stderr.strip():
            output += f"\n--- stderr ---\n{result.stderr}"
        return simple_tool_result(clip_middle(output, MAX_TOOL_OUTPUT_CHARS))

    @tool
    async def write_file(
        self,
        path: Annotated[str, "File path. Relative paths are inside /workspace."],
        content: Annotated[str, "The full content of the file."],
    ) -> ToolResult:
        """Create or overwrite a file with the given content."""
        target = path if path.startswith("/") else f"{WORKSPACE}/{path}"
        logger.info("[%s] write %s (%d chars)", self.label, target, len(content))
        result = await self.sandbox.write_file(target, content)
        if result.exit_code != 0:
            return simple_tool_result(f"WRITE FAILED: {result.stderr.strip()[:500]}")
        return simple_tool_result(f"Wrote {len(content)} characters to {target}")

    @tool
    async def submit(self) -> ToolResult:
        """Finish the task. The pipeline is graded after this and cannot be changed."""
        logger.info("[%s] submit", self.label)
        return simple_tool_result("Submitted.", should_stop=True)


# ==========================================================================
# REWARD: every attempt is graded once, after it has stopped
# ==========================================================================


async def graded_later(history: list[Message]) -> tuple[float, dict[str, float]]:
    """The env-level reward hook, unused. The cookbook does not call it when the
    token budget stops an attempt, so all grading is done in
    ELTEnvGroupBuilder.compute_group_rewards, which it calls for every attempt."""
    return 0.0, {}


class ELTReward:
    """Grades one attempt with its destination's grader."""

    def __init__(self, destination: Destination, task: str, database: str, run_id: str):
        self.destination = destination
        self.task = task
        self.database = database
        self.run_id = run_id
        self.last_grade: dict[str, Any] | None = None  # kept so it can be printed afterwards

    async def grade(self) -> tuple[float, dict[str, float]]:
        # No try/except: a grader failure must not become a silent reward of 0.
        # The error reaches the cookbook, which stops (rollout) or skips the group (train).
        grade = await self.destination.grade(self.task, self.database, self.run_id)
        self.last_grade = grade
        if not (grade.get("ok", True) and grade.get("task_graded", True)):
            reason = grade.get("evaluator_error") or "it wrote no verdict for the task"
            raise HostOpError(f"[{self.run_id}] the evaluator did not grade this attempt: {reason}")
        reward = reward_from_grade(grade)
        metrics = {
            "stage1_ok": float(grade["stage1_ok"]),
            "tables_ok_frac": grade["tables_ok"] / max(grade["tables_total"], 1),
            "models_ok_frac": grade["models_ok"] / max(grade["models_total"], 1),
            "load_score": load_score(grade),
            "transform_score": transform_score(grade),
            # 0.0: the content check could not run, so loading was scored by row counts
            "content_checked": float(grade.get("content_checked", False)),
            # tables the content checker could not compare (they score 0)
            "content_check_errors": float(grade.get("content_check_errors", 0)),
            "stage2_evaluated": float(grade["stage2_evaluated"]),
        }
        logger.info("[%s] graded: reward=%.3f %s", self.run_id, reward, metrics)
        return reward, metrics


# ==========================================================================
# ENV GROUP BUILDER: makes several isolated attempts at one task
# ==========================================================================

SandboxFactory = Callable[[Path], Awaitable[SandboxInterface]]


async def docker_sandbox_factory(workspace: Path) -> SandboxInterface:
    """Real runs: a Docker container with a copy of the task files."""
    return await DockerSandbox.create(workspace_source=workspace, workspace_target=WORKSPACE)


async def local_sandbox_factory(workspace: Path) -> SandboxInterface:
    """Tests only: a plain folder on this machine. No isolation."""
    return await LocalSandbox.create(workspace_source=workspace)


SANDBOX_FACTORIES: dict[str, SandboxFactory] = {"docker": docker_sandbox_factory, "local": local_sandbox_factory}


@dataclass
class Attempt:
    """Everything that belongs to one attempt, so it can be inspected and cleaned up."""

    run_id: str
    database: str
    staging: Path
    sandbox: SandboxInterface | None = None
    reward: ELTReward | None = None
    env: Any = None
    cleaned: bool = False
    notes: list[str] = field(default_factory=list)


def prepare_workspace(destination: Destination, task: str, database: str, schema: str) -> Path:
    """Copy the task's files to a staging folder for one attempt."""
    source = destination.task_dir(task)
    if not source.is_dir():
        raise FileNotFoundError(f"Task inputs not found: {source}")
    staging = Path(tempfile.mkdtemp(prefix="elt_rl_"))
    workspace = staging / "workspace"
    # *_credential.json is the admin login for reset and grading; it never goes into the sandbox.
    shutil.copytree(source, workspace, ignore=shutil.ignore_patterns("*_credential.json"))
    (workspace / "elt").mkdir(exist_ok=True)
    destination.write_namespace(workspace / "config.yaml", database, schema)
    remember_secrets(yaml.safe_load((workspace / "config.yaml").read_text()))
    return staging


async def check_grader(task: str, destination: Destination | None = None) -> dict:
    """Grade an empty database before any real attempt.

    A broken grader then shows up in under a minute instead of after a long
    rollout, and this checks that doing nothing scores nothing.
    """
    destination = destination or make_destination("snowflake")
    run_id = "check" + uuid.uuid4().hex[:6]
    database, schema = destination.namespace_for(task, run_id)
    staging = prepare_workspace(destination, task, database, schema)
    try:
        await destination.reset(staging / "workspace", database, schema)
        grade = await destination.grade(task, database, run_id)
    finally:
        try:
            await destination.drop(database)
        except Exception as error:
            logger.warning("could not drop the check database %s: %s", database, error)
        shutil.rmtree(staging, ignore_errors=True)

    if not grade.get("ok") or not grade.get("task_graded"):
        raise HostOpError(f"The evaluator did not grade '{task}': {grade.get('evaluator_error') or grade}")
    if grade["tables_total"] == 0 or grade["models_total"] == 0:
        raise HostOpError(f"The evaluator found nothing to check for '{task}': {grade}")
    if grade["tables_ok"] or grade["models_ok"] or reward_from_grade(grade) != 0.0:
        raise HostOpError(f"An empty database got credit, so the reward is wrong: {grade}")
    return grade


class ELTEnvGroupBuilder(EnvGroupBuilder):
    def __init__(
        self,
        task: str,
        model_name: str,
        group_size: int,
        max_turns: int,
        destination: Destination | None = None,
        sandbox_factory: SandboxFactory | None = None,
    ):
        self.task = task
        self.model_name = model_name
        self.group_size = group_size
        self.max_turns = max_turns
        self.destination = destination or make_destination("snowflake")
        self.sandbox_factory = sandbox_factory or docker_sandbox_factory
        self.attempts: list[Attempt] = []

    async def make_envs(self) -> Sequence[Env]:
        tokenizer = tokenizer_utils.get_tokenizer(self.model_name)
        renderer = get_renderer(model_info.get_recommended_renderer_name(self.model_name), tokenizer)
        system_prompt, task_instruction = build_prompts(self.destination, self.task, self.max_turns)

        # The cookbook may call make_envs again to retry a crashed attempt, so
        # earlier attempts stay in self.attempts (cleanup must still reach
        # them) and a failure here removes only what this call created.
        created: list[Attempt] = []
        try:
            for _ in range(self.group_size):
                run_id = uuid.uuid4().hex[:8]
                database, schema = self.destination.namespace_for(self.task, run_id)
                staging = prepare_workspace(self.destination, self.task, database, schema)
                attempt = Attempt(run_id=run_id, database=database, staging=staging)
                created.append(attempt)
                self.attempts.append(attempt)

                # 1. an empty namespace in the warehouse
                await self.destination.reset(attempt.staging / "workspace", database, schema)
                # 2. a sandbox with the task files
                attempt.sandbox = await self.sandbox_factory(attempt.staging / "workspace")
                # 3. tools and grader for this attempt only
                tools = ELTTools(attempt.sandbox, label=run_id)
                tool_list = [tools.bash, tools.write_file, tools.submit]
                attempt.reward = ELTReward(self.destination, self.task, database, run_id)
                prefix = renderer.create_conversation_prefix_with_tools(
                    tools=[t.to_spec() for t in tool_list],
                    system_prompt=system_prompt,
                )
                attempt.env = build_agent_tool_env(
                    renderer=renderer,
                    tools=tool_list,
                    initial_messages=prefix + [{"role": "user", "content": task_instruction}],
                    reward_fn=graded_later,
                    rollout_config=rollout_rules(self.max_turns),
                )
                logger.info("[%s] attempt ready: database %s, sandbox %s", run_id, database, attempt.sandbox.sandbox_id)
        except BaseException:
            for attempt in created:  # do not leave half-built attempts behind
                await self._cleanup_attempt(attempt)
            raise
        return [attempt.env for attempt in created]

    async def compute_group_rewards(self, trajectory_group: list, env_group: Sequence[Env]) -> list:
        """Grade every attempt: one (reward, metrics) pair each. The cookbook
        calls this once all attempts have stopped, however they ended, and
        before cleanup. It is the only place rewards come from."""
        attempt_of = {id(attempt.env): attempt for attempt in self.attempts}
        return list(await asyncio.gather(*(attempt_of[id(env)].reward.grade() for env in env_group)))

    async def cleanup(self) -> None:
        """Remove everything the attempts created. Each step is best effort."""
        await asyncio.gather(*(self._cleanup_attempt(attempt) for attempt in self.attempts))

    async def _cleanup_attempt(self, attempt: Attempt) -> None:
        if attempt.cleaned:
            return
        attempt.cleaned = True
        if attempt.sandbox is not None:
            if self.destination.sandbox_cleanup_command:
                try:
                    # for ELT-Bench: removes what the model created in Airbyte
                    result = await attempt.sandbox.run_command(
                        self.destination.sandbox_cleanup_command, workdir=WORKSPACE, timeout=300
                    )
                    lines = hide_secrets(f"{result.stdout}\n{result.stderr}").strip().splitlines()
                    if result.exit_code == 0:
                        # logged, so every run records what was removed
                        logger.info("[%s] cleanup in the sandbox: %s", attempt.run_id, (lines or ["(no output)"])[-1][:200])
                    else:
                        attempt.notes.append(
                            f"sandbox cleanup command failed (exit code {result.exit_code}): {' | '.join(lines[-3:])[:400]}"
                        )
                except Exception as error:
                    attempt.notes.append(f"sandbox cleanup command failed: {error}")
            try:
                await attempt.sandbox.cleanup()
            except Exception as error:
                attempt.notes.append(f"sandbox cleanup failed: {error}")
            attempt.sandbox = None
        try:
            await self.destination.drop(attempt.database)
        except Exception as error:
            attempt.notes.append(f"database drop failed: {error}")
        shutil.rmtree(attempt.staging, ignore_errors=True)
        for note in attempt.notes:
            logger.warning("[%s] %s", attempt.run_id, note)

    def logging_tags(self) -> list[str]:
        return ["elt", self.destination.name, self.task]


# ==========================================================================
# DATASET: one group builder per task
# ==========================================================================


class ELTDataset(RLDataset):
    def __init__(self, builders: list[ELTEnvGroupBuilder], groups_per_batch: int):
        self.builders = builders
        self.groups_per_batch = groups_per_batch

    def get_batch(self, index: int) -> Sequence[EnvGroupBuilder]:
        start = index * self.groups_per_batch
        return self.builders[start : start + self.groups_per_batch]

    def __len__(self) -> int:
        return len(self.builders) // self.groups_per_batch


@chz.chz
class ELTDatasetBuilder(RLDatasetBuilder):
    tasks: tuple[str, ...]  # task names, for example ("books",): one group of attempts per entry
    model_name: str
    group_size: int
    groups_per_batch: int
    max_turns: int
    destination_name: str = "snowflake"  # a name known to destinations.make_destination
    sandbox: str = "docker"  # "docker" for real runs, "local" for the credential-free test

    async def __call__(self) -> tuple[RLDataset, RLDataset | None]:
        builders = [
            ELTEnvGroupBuilder(
                task=task,
                model_name=self.model_name,
                group_size=self.group_size,
                max_turns=self.max_turns,
                destination=make_destination(self.destination_name),
                sandbox_factory=SANDBOX_FACTORIES[self.sandbox],
            )
            for task in self.tasks
        ]
        return ELTDataset(builders, self.groups_per_batch), None
