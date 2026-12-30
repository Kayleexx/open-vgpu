"""Regression tests for surgical multi-surface CI planning and parallel test execution."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]


def _load_tool(module_name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(module_name, ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


affected_tests = _load_tool("affected_tests_tool", "tools/affected_tests.py")
parallel_unittest = _load_tool("parallel_unittest_tool", "tools/parallel_unittest.py")


class TestCISurgicalImpactPlanner(unittest.TestCase):
    def test_shim_only_change_runs_shim_and_contract_tests_without_other_runtimes(self) -> None:
        plan = affected_tests.plan_ci(["shim/openvgpu.c"])
        self.assertEqual(plan["mode"], "affected")
        self.assertTrue(plan["expect_shim"])
        self.assertTrue(plan["expect_packaging"])
        self.assertTrue(plan["expect_test"])
        self.assertFalse(plan["expect_go"])
        self.assertFalse(plan["expect_rust"])
        self.assertFalse(plan["expect_helm"])
        self.assertFalse(plan["expect_web"])
        for expected_mod in (
            "tests.test_shim_accounting",
            "tests.test_shim_arrays",
            "tests.test_shim_async_devices",
            "tests.test_security_hardening",
            "tests.test_slice_ledger",
            "tests.test_repo_governance",
        ):
            self.assertIn(expected_mod, plan["tests"])

    def test_web_only_change_isolates_web_surface_and_aeo_contract_tests(self) -> None:
        plan = affected_tests.plan_ci(["web/vgpu-site/src/ui_fleet.mjs"])
        self.assertEqual(plan["mode"], "affected")
        self.assertTrue(plan["expect_web"])
        self.assertTrue(plan["expect_test"])
        self.assertFalse(plan["expect_go"])
        self.assertFalse(plan["expect_rust"])
        self.assertFalse(plan["expect_helm"])
        self.assertFalse(plan["expect_shim"])
        self.assertFalse(plan["expect_packaging"])
        self.assertIn("tests.test_aeo_guides", plan["tests"])
        self.assertIn("tests.test_telemetry_and_fleet", plan["tests"])
        self.assertIn("tests.test_repo_governance", plan["tests"])

    def test_go_k8s_plugin_only_change_isolates_go_surface(self) -> None:
        plan = affected_tests.plan_ci(["integrations/k8s-device-plugin/pkg/plugin/server.go"])
        self.assertEqual(plan["mode"], "affected")
        self.assertTrue(plan["expect_go"])
        self.assertTrue(plan["expect_test"])
        self.assertFalse(plan["expect_rust"])
        self.assertFalse(plan["expect_web"])
        self.assertFalse(plan["expect_shim"])
        self.assertFalse(plan["expect_helm"])
        self.assertFalse(plan["expect_packaging"])
        self.assertIn("tests.test_kubernetes", plan["tests"])
        self.assertIn("tests.test_cdi", plan["tests"])
        self.assertIn("tests.test_repo_governance", plan["tests"])

    def test_rust_only_change_isolates_rust_surface(self) -> None:
        plan = affected_tests.plan_ci(["rust/src/main.rs"])
        self.assertEqual(plan["mode"], "affected")
        self.assertTrue(plan["expect_rust"])
        self.assertTrue(plan["expect_test"])
        self.assertFalse(plan["expect_go"])
        self.assertFalse(plan["expect_web"])
        self.assertFalse(plan["expect_shim"])
        self.assertFalse(plan["expect_helm"])
        self.assertFalse(plan["expect_packaging"])
        self.assertIn("tests.test_security_hardening", plan["tests"])
        self.assertIn("tests.test_license_and_pr_audit", plan["tests"])
        self.assertIn("tests.test_repo_governance", plan["tests"])

    def test_helm_chart_only_change_isolates_helm_surface(self) -> None:
        plan = affected_tests.plan_ci(["charts/open-vgpu/templates/webhook.yaml"])
        self.assertEqual(plan["mode"], "affected")
        self.assertTrue(plan["expect_helm"])
        self.assertTrue(plan["expect_test"])
        self.assertFalse(plan["expect_go"])
        self.assertFalse(plan["expect_rust"])
        self.assertFalse(plan["expect_web"])
        self.assertFalse(plan["expect_shim"])
        self.assertFalse(plan["expect_packaging"])
        self.assertIn("tests.test_comprehensive_gaps", plan["tests"])
        self.assertIn("tests.test_repo_governance", plan["tests"])

    def test_docs_migrate_only_change_skips_heavy_language_runtimes_and_runs_aeo_guides(self) -> None:
        plan = affected_tests.plan_ci(["docs/migrate/from-hami-core.md"])
        self.assertEqual(plan["mode"], "affected")
        self.assertTrue(plan["expect_test"])
        self.assertFalse(plan["expect_go"])
        self.assertFalse(plan["expect_rust"])
        self.assertFalse(plan["expect_helm"])
        self.assertFalse(plan["expect_web"])
        self.assertFalse(plan["expect_shim"])
        self.assertFalse(plan["expect_packaging"])
        self.assertIn("tests.test_aeo_guides", plan["tests"])
        self.assertIn("tests.test_repo_governance", plan["tests"])

    def test_workflow_pyproject_tools_and_full_flag_force_full_multi_surface_verification(self) -> None:
        full_cases = [
            ([".github/workflows/ci.yml"], False),
            (["pyproject.toml"], False),
            (["build_backend.py"], False),
            (["tools/parallel_unittest.py"], False),
            (["scripts/smoke.sh"], False),
            (["docs/migrate/from-hami-core.md"], True),
            ([], True),
        ]
        for files, force_full in full_cases:
            with self.subTest(files=files, full=force_full):
                plan = affected_tests.plan_ci(files, full=force_full)
                self.assertEqual(plan["mode"], "full")
                self.assertEqual(len(plan["tests"]), plan["total_tests"])
                for surface in (
                    "run_tests",
                    "expect_test",
                    "expect_shim",
                    "expect_packaging",
                    "expect_go",
                    "expect_rust",
                    "expect_helm",
                    "expect_web",
                ):
                    self.assertTrue(plan[surface], f"{surface} must be True for {files} (full={force_full})")

    def test_python_ast_reverse_graph_and_cross_test_imports_are_exact(self) -> None:
        cdi_plan = affected_tests.plan_ci(["src/open_vgpu/cdi.py"])
        self.assertEqual(cdi_plan["mode"], "affected")
        self.assertTrue(cdi_plan["expect_packaging"])
        self.assertFalse(cdi_plan["expect_shim"])
        self.assertFalse(cdi_plan["expect_go"])
        self.assertFalse(cdi_plan["expect_rust"])
        self.assertIn("tests.test_cdi", cdi_plan["tests"])
        self.assertIn("tests.test_repo_governance", cdi_plan["tests"])
        self.assertLess(len(cdi_plan["tests"]), cdi_plan["total_tests"])

        # test_distribution imports Backend and Clock from tests.test_authority
        auth_test_plan = affected_tests.plan_ci(["tests/test_authority.py"])
        self.assertIn("tests.test_authority", auth_test_plan["tests"])
        self.assertIn("tests.test_distribution", auth_test_plan["tests"])

        # Shared non-test_*.py fixture in tests/ fails safe to all Python tests without Go/Rust/Web
        fixture_plan = affected_tests.plan_ci(["tests/bridge_fixture.py"])
        self.assertEqual(len(fixture_plan["tests"]), fixture_plan["total_tests"])
        self.assertFalse(fixture_plan["expect_go"])
        self.assertFalse(fixture_plan["expect_rust"])
        self.assertFalse(fixture_plan["expect_web"])

    def test_github_output_format_and_unknown_git_diff_failsafe(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_full = Path(td) / "gh_full.txt"
            with mock.patch.object(affected_tests, "changed_files_with_status", return_value=([], False)):
                rc = affected_tests.main(["--github-output", str(out_full)])
            self.assertEqual(rc, 0)
            kv_full = dict(
                line.split("=", 1)
                for line in out_full.read_text(encoding="utf-8").strip().splitlines()
            )
            self.assertEqual(kv_full["mode"], "full")
            self.assertEqual(kv_full["tests"], "discover")
            for key in (
                "run_tests",
                "expect_test",
                "expect_shim",
                "expect_packaging",
                "expect_go",
                "expect_rust",
                "expect_helm",
                "expect_web",
            ):
                self.assertEqual(kv_full[key], "true")

            out_web = Path(td) / "gh_web.txt"
            rc = affected_tests.main([
                "--files",
                "web/vgpu-site/src/ui_fleet.mjs",
                "--github-output",
                str(out_web),
            ])
            self.assertEqual(rc, 0)
            kv_web = dict(
                line.split("=", 1)
                for line in out_web.read_text(encoding="utf-8").strip().splitlines()
            )
            self.assertEqual(kv_web["mode"], "affected")
            self.assertIn("tests.test_aeo_guides", kv_web["tests"].split())
            self.assertEqual(kv_web["expect_web"], "true")
            self.assertEqual(kv_web["expect_go"], "false")
            self.assertEqual(kv_web["expect_rust"], "false")
            self.assertEqual(kv_web["expect_helm"], "false")
            self.assertEqual(kv_web["expect_shim"], "false")
            self.assertEqual(kv_web["expect_packaging"], "false")


class TestParallelUnittestExecutor(unittest.TestCase):
    def test_lpt_ordering_schedules_heavy_modules_first(self) -> None:
        sample = [
            "tests.test_simple_serve_workload",
            "tests.test_slice_ledger",
            "tests.test_cdi",
            "tests.test_native_observation_runner",
            "tests.test_distribution",
        ]
        ordered = parallel_unittest.order_modules_lpt(sample)
        self.assertEqual(
            ordered[:3],
            [
                "tests.test_native_observation_runner",
                "tests.test_distribution",
                "tests.test_slice_ledger",
            ],
        )

    def test_parallel_executor_runs_multi_module_subset_cleanly(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "tools" / "parallel_unittest.py"),
                "--workers",
                "3",
                "tests.test_cdi",
                "tests.test_privacy",
                "tests.test_repo_governance",
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
        self.assertIn("[PASS ", proc.stdout)
        self.assertIn("tests.test_cdi", proc.stdout)
        self.assertIn("tests.test_privacy", proc.stdout)
        self.assertIn("tests.test_repo_governance", proc.stdout)
        self.assertIn("3/3 modules passed", proc.stdout)


if __name__ == "__main__":
    unittest.main()
