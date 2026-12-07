"""Does the local integration test actually notice a broken environment?

A test that always passes proves nothing. Each entry in BREAKS below damages
one rule of the environment on purpose and then runs the local integration
test. Every break must make at least one test fail, and the unbroken code must
pass. (ELT-Bench checks its own stage 2 verifier the same way, with mutated
queries.)

    uv run tests/break_it_on_purpose.py

Needs no credentials. Each break runs in its own Python process, so the damage
never leaks into the next one.
"""

from __future__ import annotations

import inspect
import shutil
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # the repository's top folder
sys.path.insert(0, str(HERE))


def edited(function, old: str, new: str, module):
    """Return a copy of `function` with one piece of its source code replaced."""
    source = textwrap.dedent(inspect.getsource(function))
    assert old in source, f"{function.__name__} no longer contains: {old}"
    namespace: dict = {}
    exec(source.replace(old, new), module.__dict__, namespace)
    return namespace[function.__name__]


def apply(name: str) -> None:
    """Damage the environment in the way BREAKS[name] describes."""
    import chz
    from tinker_cookbook.rl.types import EnvGroupBuilder

    import destinations
    import elt_env

    if name == "attempts are never graded":
        elt_env.ELTEnvGroupBuilder.compute_group_rewards = EnvGroupBuilder.compute_group_rewards
    elif name == "nothing is cleaned up":
        async def no_cleanup(self) -> None:
            return None
        elt_env.ELTEnvGroupBuilder.cleanup = no_cleanup
    elif name == "loading is scored by row count":
        def by_row_count(connection, table, source_csv) -> float:
            rows = connection.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
            return 1.0 if rows == sum(1 for _ in open(source_csv)) - 1 else 0.0
        destinations._table_content_score = by_row_count
    elif name == "data models count even if loading failed":
        destinations.LocalDestination.grade = edited(
            destinations.LocalDestination.grade, "if stage1_ok:", "if True:", destinations)
    elif name == "the key column earns credit":
        destinations._key_aligned_score = edited(
            destinations._key_aligned_score,
            "value_columns = [column for column in wanted if column not in keys]",
            "value_columns = list(wanted)", destinations)
    elif name == "an extra row costs nothing":
        destinations._key_aligned_score = edited(
            destinations._key_aligned_score,
            "row_share = len(shared) / max(len(truth), len(rows))", "row_share = 1.0", destinations)
    elif name == "the reward ignores the data models":
        elt_env.reward_from_grade = lambda grade: 0.5 * elt_env.load_score(grade)
    elif name == "cut-off attempts always score 0":
        real_rules = elt_env.rollout_rules

        def strict_rules(max_turns: int):
            rules = real_rules(max_turns)
            return chz.replace(rules, termination=chz.replace(rules.termination, zero_reward_on_limit=True))
        elt_env.rollout_rules = strict_rules
    elif name != "nothing (the code as it is)":
        raise SystemExit(f"unknown break: {name}")


BREAKS = [
    "nothing (the code as it is)",
    "attempts are never graded",
    "nothing is cleaned up",
    "loading is scored by row count",
    "data models count even if loading failed",
    "the key column earns credit",
    "an extra row costs nothing",
    "the reward ignores the data models",
    "cut-off attempts always score 0",
]


def run_tests_with(name: str) -> None:
    """Child process: apply one break, run every test, print the ones that failed."""
    apply(name)
    import test_local_integration as tests  # imported AFTER the break, so it sees the damaged code

    failed = []
    for test_name in sorted(n for n in dir(tests) if n.startswith("test_")):
        try:
            getattr(tests, test_name)()
        except Exception:
            failed.append(test_name)
    print("FAILED " + " ".join(failed) if failed else "FAILED none")


def leftovers() -> set[Path]:
    """Files and folders the environment puts in the temp folder for an attempt."""
    temp = Path(tempfile.gettempdir())
    return set((temp / "elt_rl_local_warehouses").glob("*.db")) | {
        path for path in temp.glob("elt_rl_*") if path.name != "elt_rl_local_warehouses"}


def main() -> None:
    all_as_expected = True
    there_before = leftovers()
    for name in BREAKS:
        output = subprocess.run([sys.executable, __file__, name], capture_output=True, text=True).stdout
        verdict = next((line for line in reversed(output.splitlines()) if line.startswith("FAILED ")), "FAILED ?")
        failed = [] if verdict == "FAILED none" else verdict.split()[1:]
        unbroken = name == BREAKS[0]
        as_expected = (not failed) if unbroken else bool(failed) and failed != ["?"]
        all_as_expected &= as_expected
        result = "all tests pass" if not failed else f"{len(failed)} test(s) fail"
        print(f"{'ok ' if as_expected else 'BAD'}  break: {name:42s} -> {result}")
    for path in leftovers() - there_before:  # the "nothing is cleaned up" break leaves these
        shutil.rmtree(path, ignore_errors=True) if path.is_dir() else path.unlink(missing_ok=True)
    print("\nTHE TEST NOTICES EVERY BREAK" if all_as_expected else "\nPROBLEM: see the lines marked BAD")
    sys.exit(0 if all_as_expected else 1)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run_tests_with(sys.argv[1])
    else:
        main()
