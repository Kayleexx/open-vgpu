#!/usr/bin/env python3
"""Zero-dependency parallel Python unittest executor with LPT scheduling.

Schedules test modules across isolated worker subprocesses in
Longest-Processing-Time-First (LPT) order so heavy suites start immediately
at t=0 across CPU cores instead of straggling at the tail of a serial run.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

HEAVY_MODULES_PRIORITY: tuple[str, ...] = (
    "tests.test_native_observation_runner",
    "tests.test_security_hardening",
    "tests.test_distribution",
    "tests.test_api",
    "tests.test_crypto_and_exploit_hardening",
    "tests.test_telemetry_and_fleet",
    "tests.test_partition_authority",
    "tests.test_partition_policy",
    "tests.test_handback",
    "tests.test_slice_ledger",
)

_PRIORITY_RANK: dict[str, int] = {
    mod: idx for idx, mod in enumerate(HEAVY_MODULES_PRIORITY)
}
_RAN_RE = re.compile(r"^Ran\s+(\d+)\s+tests?\s+in\s+([0-9.]+)s", re.MULTILINE)


@dataclasses.dataclass(frozen=True)
class ModuleResult:
    module: str
    returncode: int
    tests_ran: int
    elapsed: float
    stdout: str
    stderr: str


def normalize_module_name(raw: str) -> str:
    cleaned = raw.strip().replace("\\", "/").lstrip("./")
    if cleaned.endswith(".py"):
        cleaned = cleaned[:-3]
    return cleaned.replace("/", ".")


def discover_test_modules(root: Path = ROOT) -> list[str]:
    tests_dir = root / "tests"
    return [f"tests.{p.stem}" for p in sorted(tests_dir.glob("test_*.py"))]


def module_file_size(module: str, root: Path = ROOT) -> int:
    candidate = root / Path(*module.split(".")).with_suffix(".py")
    try:
        return candidate.stat().st_size
    except OSError:
        return 0


def order_modules_lpt(modules: list[str], root: Path = ROOT) -> list[str]:
    deduped: list[str] = []
    seen: set[str] = set()
    for raw in modules:
        mod = normalize_module_name(raw)
        if mod and mod not in seen:
            seen.add(mod)
            deduped.append(mod)

    def sort_key(mod: str) -> tuple[int, int, int, str]:
        size = module_file_size(mod, root)
        if mod in _PRIORITY_RANK:
            return (0, _PRIORITY_RANK[mod], -size, mod)
        return (1, 0, -size, mod)

    return sorted(deduped, key=sort_key)


def resolve_worker_count(cli_workers: int | None) -> int:
    if cli_workers is not None:
        if cli_workers < 1:
            raise ValueError("--workers must be >= 1")
        return cli_workers
    env_raw = os.environ.get("OPEN_VGPU_TEST_WORKERS", "").strip()
    if env_raw:
        parsed = int(env_raw)
        if parsed < 1:
            raise ValueError("OPEN_VGPU_TEST_WORKERS must be >= 1")
        return parsed
    return min(os.cpu_count() or 4, 8)


def parse_ran_count(stderr: str) -> int:
    matches = _RAN_RE.findall(stderr)
    if not matches:
        return 0
    return sum(int(count) for count, _ in matches)


def build_child_env(root: Path = ROOT) -> dict[str, str]:
    env = dict(os.environ)
    src_str = str(root / "src")
    existing = env.get("PYTHONPATH", "").strip()
    if existing:
        parts = existing.split(os.pathsep)
        if src_str not in parts:
            env["PYTHONPATH"] = f"{src_str}{os.pathsep}{existing}"
    else:
        env["PYTHONPATH"] = src_str
    return env


def _run_single_module(
    module: str,
    *,
    verbose: bool,
    env: dict[str, str],
    root: Path,
) -> ModuleResult:
    cmd = [sys.executable, "-m", "unittest"]
    if verbose:
        cmd.append("-v")
    cmd.append(module)
    started = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(root),
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
    )
    elapsed = time.perf_counter() - started
    tests_ran = parse_ran_count(proc.stderr)
    return ModuleResult(
        module=module,
        returncode=proc.returncode,
        tests_ran=tests_ran,
        elapsed=elapsed,
        stdout=proc.stdout,
        stderr=proc.stderr,
    )


def run_parallel_suite(
    modules: list[str],
    *,
    workers: int,
    verbose: bool = False,
    root: Path = ROOT,
) -> int:
    if not modules or modules == ["discover"]:
        target_modules = discover_test_modules(root)
    else:
        expanded: list[str] = []
        for item in modules:
            if item.strip() == "discover":
                expanded.extend(discover_test_modules(root))
            else:
                expanded.append(item)
        target_modules = expanded

    if not target_modules:
        print("No test modules discovered.", file=sys.stderr)
        return 1

    ordered = order_modules_lpt(target_modules, root)
    effective_workers = max(1, min(workers, len(ordered)))
    child_env = build_child_env(root)

    suite_started = time.perf_counter()
    results: list[ModuleResult] = []
    failed: list[ModuleResult] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=effective_workers) as pool:
        future_map = {
            pool.submit(
                _run_single_module,
                mod,
                verbose=verbose,
                env=child_env,
                root=root,
            ): mod
            for mod in ordered
        }
        for future in concurrent.futures.as_completed(future_map):
            res = future.result()
            results.append(res)
            noun = "test" if res.tests_ran == 1 else "tests"
            if res.returncode == 0:
                print(
                    f"[PASS {res.elapsed:5.2f}s] {res.module} ({res.tests_ran} {noun})",
                    flush=True,
                )
            else:
                failed.append(res)
                print(
                    f"[FAIL {res.elapsed:5.2f}s] {res.module} ({res.tests_ran} {noun}, exit={res.returncode})",
                    flush=True,
                )

    wall_elapsed = time.perf_counter() - suite_started
    cumulative_elapsed = sum(r.elapsed for r in results)
    total_tests = sum(r.tests_ran for r in results)
    passed_count = len(results) - len(failed)
    speedup = (cumulative_elapsed / wall_elapsed) if wall_elapsed > 0 else 1.0

    for res in failed:
        print(f"\n{'=' * 72}", file=sys.stderr)
        print(f"FAILED MODULE: {res.module} (exit {res.returncode})", file=sys.stderr)
        print(f"{'=' * 72}", file=sys.stderr)
        if res.stdout.strip():
            print("--- stdout ---", file=sys.stderr)
            print(res.stdout.rstrip(), file=sys.stderr)
        if res.stderr.strip():
            print("--- stderr ---", file=sys.stderr)
            print(res.stderr.rstrip(), file=sys.stderr)

    print(
        f"Summary: {passed_count}/{len(results)} modules passed, "
        f"{total_tests} tests in {wall_elapsed:.2f}s wall "
        f"({cumulative_elapsed:.2f}s cumulative, {speedup:.2f}x parallel speedup, "
        f"workers={effective_workers})",
        flush=True,
    )

    if failed:
        return 1
    if ordered and total_tests < 1:
        print("Error: 0 tests executed across requested modules.", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="number of parallel worker subprocesses (defaults to OPEN_VGPU_TEST_WORKERS or min(cpu_count, 8))",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="enable verbose unittest output inside worker subprocesses",
    )
    parser.add_argument(
        "modules",
        nargs="*",
        help="test modules to run, or 'discover' (default) to run all tests/test_*.py modules",
    )
    args = parser.parse_args(argv)
    try:
        workers = resolve_worker_count(args.workers)
    except ValueError as exc:
        print(f"invalid worker configuration: {exc}", file=sys.stderr)
        return 2
    return run_parallel_suite(args.modules, workers=workers, verbose=args.verbose)


if __name__ == "__main__":
    raise SystemExit(main())
