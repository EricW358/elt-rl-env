# ELT-Bench RL environment

A reinforcement learning environment with execution-based rewards for
[ELT-Bench](https://github.com/uiuc-kang-lab/ELT-Bench), built on
[tinker-cookbook](https://github.com/thinking-machines-lab/tinker-cookbook).

In each attempt, a model gets one ELT-Bench task inside a Docker container and
builds the pipeline with three tools (`bash`, `write_file`, `submit`):
Terraform and Airbyte for loading, dbt for transformation. When the attempt
stops, the warehouse is graded and the result is the reward.

## Commands

| Check | Command | Needs |
| --- | --- | --- |
| Credential-free local integration test | `uv run tests/test_local_integration.py` | Nothing: no Docker, Snowflake, Airbyte, Tinker key or network (once `uv` has installed the packages) |
| Credentialed rollout on an official task | `uv run run_elt.py rollout` | The setup below |
| One Tinker RL optimization step | `uv run run_elt.py train` | The setup below |

Three more:

- `uv run run_elt.py scripted` runs a few harmless commands instead of a model
  on the real setup. It checks the reset, the container, the tools, the grader
  and the cleanup. The expected reward is 0.
- `uv run tests/break_it_on_purpose.py` checks the local test itself: it breaks
  one rule at a time (for example, scoring loading by row count) and confirms
  that the local test then fails. It takes a few minutes.
- `uv run test_docker_sandbox.py` checks the Docker sandbox on its own.

The local test also runs under pytest: `uv run --with pytest pytest tests -q`.

## How the local test works

It runs the same environment code as the real runs (group builder, tools,
prompt builder, limits, reward function, cleanup) through the cookbook's own
rollout function, with four stand-ins:

| Real run | Local test |
| --- | --- |
| Snowflake | a SQLite file (`destinations.LocalDestination`) |
| ELT-Bench's evaluators, called by `elt_host_ops.py` | a SQLite grader with the same rules, in `destinations.py` |
| Docker container | a folder on this machine (`local_sandbox.LocalSandbox`) |
| The model | scripted messages (`ScriptedPolicy` in the test file) |

So the Snowflake grader in `elt_host_ops.py` is only exercised by the
credentialed commands. The task is `local_tasks/shop`: two CSV files to load
and one data model to build. Its answers are in `local_answers/shop`, outside
the task folder, so they are never copied into an attempt's workspace.

## Files

| File | What it holds |
| --- | --- |
| `elt_env.py` | The environment: tools, prompt rules, reward, the group builder that sets up and tears down each attempt, the dataset builder |
| `destinations.py` | The warehouse interface and its two implementations: Snowflake (through ELT-Bench's code) and SQLite |
| `elt_host_ops.py` | Runs on the host with ELT-Bench's Python: reset, grade and drop for one attempt. The only code that uses the admin login |
| `docker_sandbox.py` | A Docker container as a cookbook `SandboxInterface` |
| `local_sandbox.py` | A folder as a `SandboxInterface`, for the local test only |
| `run_elt.py` | The commands `scripted`, `rollout` and `train`, and their settings |
| `tests/` | The local integration test and the break-it check |
| `test_docker_sandbox.py` | A check of `docker_sandbox.py` against a real Docker daemon |
| `local_tasks/`, `local_answers/` | The small task used by the local test, and its answers |

## Reward

A number from 0 to 1, computed once after the attempt has stopped, only from
what is in the warehouse:

    reward = 0.5 x loading + 0.5 x transforming

- **Loading** is the share of source tables in which every value is right,
  checked with ELT-Bench's content checker (`evaluation/eva_stage1_stored.py`).
  If that checker fails as a whole, loading falls back to row counts: `rollout`
  prints this and `train` logs `content_checked = 0`. If it fails for one
  table, that table scores 0.
- **Transforming** is, for each data model, (keys found on both sides / the
  larger row count) x (non-key columns right on every lined-up row / non-key
  columns), with rows lined up by the model's key. It is averaged over the
  data models.
- Data models are scored only if every source table is present with the right
  row count, which is the gate in ELT-Bench's `eva.py`. ELT-Bench++ reports its
  results with the stricter content check as the gate. This code does not use
  that gate yet.
- An attempt that a limit cuts off is still graded
  (`ZERO_REWARD_WHEN_CUT_OFF` in `elt_env.py`). The cookbook's default would
  score it 0.
- If the grader itself fails, the error is raised instead of giving a reward
  of 0: `rollout` stops and `train` skips that group of attempts.

## Setup for the credentialed commands

1. **ELT-Bench.** Clone it next to this repository, or set `ELT_BENCH_DIR`.
   Set up at least one task as its README describes: Airbyte running, the
   source containers up with the task's data loaded, `inputs/<task>/`
   generated, and `setup/destination/snowflake_credential.json` in place.
   ELT-Bench's `setup/elt_setup.sh` loads all 100 tasks. I loaded only `books`,
   by running the same steps for that one task.
2. **ELT-Bench's Python.** `elt_host_ops.py` runs ELT-Bench's own reset and
   evaluation code, so it needs a Python with ELT-Bench's requirements. By
   default it uses `ELT-Bench/setup/.venv/bin/python`, which I created with
   `cd ELT-Bench/setup && uv venv --python 3.11 && uv pip install -r requirements.txt`.
   Those requirements were enough for the evaluators on my machine; ELT-Bench
   also lists `evaluation/requirements.txt`. Set `ELT_BENCH_PYTHON` to use
   another Python.
3. **The answer files.** They are looked for in this order: the folder named
   by `ELT_BENCH_GROUND_TRUTH`, then `ELT-Bench/ground_truth/gt_snowflake` (the
   Hugging Face download in ELT-Bench's README), then under
   `ELT-Bench/evaluation/` (where `setup/elt_setup.sh` unpacks `gt.zip`). Every
   `rollout` and `train` prints the folder it uses.
4. **The task image.** From the ELT-Bench root:
   `docker build -t elt-swe agents/SWE-agent/docker/elt-swe`
5. **This repository.** `uv sync`, then `uv run tinker auth login`.

The task, warehouse, model, turn limit and group sizes are settings at the top
of `run_elt.py`. The token budget, output limit and cut-off rule are at the top
of `elt_env.py`.

I developed against ELT-Bench's `elt_bench++` branch (December 2026), Airbyte
1.5.1, Snowflake and tinker-cookbook 0.7.1. My Snowflake trial account blocks
password logins by programs, so I used service users with programmatic access
tokens. A token goes wherever ELT-Bench expects the password.

## What each attempt creates and removes

- A Snowflake database named `ELT_RL_` plus 8 random characters, dropped after
  grading.
- A Docker container named `elt-rl-` plus 10 random characters, removed after
  grading.
- Sources, a destination and connections in Airbyte. Before the container is
  deleted, `terraform destroy` runs in `/workspace/elt`. Its last line is
  logged, and a failure is logged as a warning.

Each `rollout` or `train` also creates and drops one database named
`ELT_RL_CHECK...`, to grade an empty warehouse before any attempt starts.

## Credentials

- The admin login (`setup/destination/snowflake_credential.json`) is used only
  on the host, for reset, grading and cleanup. It is never copied into the
  model's container.
- The model does see the task's `config.yaml`, which holds the Airbyte password
  and the warehouse login of the loading user. ELT-Bench works the same way:
  the task cannot be done without them.
- Passwords, secrets and tokens of 10 characters or more from `config.yaml` are
  replaced with `[secret hidden]` in what this code prints and in log messages.
  Shorter values, user names and Python tracebacks are not filtered.
- The cookbook's own files under `runs/` are not filtered and can contain full
  transcripts, so `runs/` is in `.gitignore`. Do not share it.

## Known limits

- Only Snowflake and the `books` task have been run, with the free-tier
  Inkling-2-Mini model.
- No real attempt has built a correct data model, so the transforming half of
  the reward has only produced non-zero scores in the local test.
- Only the warehouse is checked, so a model that loads the right data without
  Airbyte would still get the loading credit.
- The container has internet access, and ELT-Bench's answer files are public.
- Attempts share the source databases, the Airbyte login and one Snowflake
  role.
- If the model keeps its Terraform state outside `/workspace/elt`, nothing is
  removed from Airbyte. I have not verified that the Airbyte cleanup removes
  everything.
- I used the answer files that ELT-Bench's setup script downloads and have not
  compared them with the Hugging Face set.
