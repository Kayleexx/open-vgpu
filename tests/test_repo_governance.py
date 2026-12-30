"""Tests for open-vgpu repository governance, Model A licensing docs, and deterministic CLA checker."""
from __future__ import annotations

import importlib.util
import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("check_cla", ROOT / "tools" / "check_cla.py")
assert _SPEC and _SPEC.loader
check_cla = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(check_cla)


class TestRepoGovernanceAndCLA(unittest.TestCase):
    def test_governance_licensing_and_cla_files_exist_and_align(self) -> None:
        for rel in ("CLA.md", "LICENSING.md", "GOVERNANCE.md", "MAINTAINERS.md", ".github/cla-signatures.json", ".github/workflows/cla.yml"):
            p = ROOT / rel
            self.assertTrue(p.is_file(), f"missing {rel}")

        db = check_cla.load_cla_db()
        phrase = db["required_phrase"]
        self.assertIn(phrase, (ROOT / "CLA.md").read_text(encoding="utf-8"))
        self.assertIn(phrase, (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8"))

        lic = (ROOT / "LICENSING.md").read_text(encoding="utf-8")
        self.assertIn("Apache-2.0", lic)
        self.assertIn("Nodus Fabric Enterprise", lic)
        self.assertIn("Model A", lic)

    def test_cla_verification_exempt_unsigned_and_signed_flows(self) -> None:
        db = check_cla.load_cla_db()
        phrase = db["required_phrase"]

        # 1. Maintainer & bots pass automatically
        ok, _ = check_cla.verify_cla("vk1815918", db)
        self.assertTrue(ok)
        ok, _ = check_cla.verify_cla("dependabot[bot]", db)
        self.assertTrue(ok)

        # 2. New external contributor without signature fails closed with helpful instructions
        ok, msg = check_cla.verify_cla("new-contributor", db, comments=[{"author": "someone-else", "body": phrase}])
        self.assertFalse(ok)
        self.assertIn(phrase, msg)

        # 3. Same external contributor signing via PR comment passes
        ok, _ = check_cla.verify_cla("new-contributor", db, comments=[{"author": "New-Contributor", "body": f"Thanks! {phrase}"}])
        self.assertTrue(ok)

        # 4. Signing in PR body or recorded in signed_contributors passes
        ok, _ = check_cla.verify_cla("new-contributor", db, pr_body=f"Summary\n\n{phrase}")
        self.assertTrue(ok)
        db_with_record = {**db, "signed_contributors": [{"login": "recorded-dev", "signed_at": "2026-12-22"}]}
        ok, _ = check_cla.verify_cla("recorded-dev", db_with_record)
        self.assertTrue(ok)

    def test_ci_cla_and_helm_webhook_workflows_are_hardened(self) -> None:
        cla_wf = (ROOT / ".github" / "workflows" / "cla.yml").read_text(encoding="utf-8")
        self.assertNotIn(
            "pull_request_target",
            cla_wf,
            "cla.yml must use pull_request with base.sha checkout rather than pull_request_target",
        )
        self.assertIn("pull_request:", cla_wf)
        self.assertIn("github.event.pull_request.base.sha", cla_wf)

        ci_wf = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        self.assertNotIn("allow-skip", ci_wf, "ci-ok must require every verification job strictly")
        for job_name in ("scope:", "test:", "test-k8s-go:", "test-rust:", "lint-helm:", "test-web:"):
            self.assertIn(job_name, ci_wf)
        self.assertIn("wrangler@4 deploy --dry-run", ci_wf)
        self.assertIn("cache-dependency-path: integrations/k8s-device-plugin/go.sum", ci_wf)

        fork_safe_runner = (
            "vars.NODUS_CI_RUNNER != '' && "
            "(github.event_name != 'pull_request' || github.event.pull_request.head.repo.full_name == github.repository)"
        )
        self.assertEqual(
            ci_wf.count(fork_safe_runner),
            7,
            "every CI job must enforce the fork-safe vars.NODUS_CI_RUNNER guard",
        )

        ci_ok_section = ci_wf.split("  ci-ok:\n", 1)[1]
        for expect_expr in (
            "needs.scope.outputs.expect_test",
            "needs.scope.outputs.expect_go",
            "needs.scope.outputs.expect_rust",
            "needs.scope.outputs.expect_helm",
            "needs.scope.outputs.expect_web",
        ):
            self.assertIn(expect_expr, ci_ok_section)

        m_gate = re.search(r"run:\s*\|\n((?: {10}.*\n?)+)", ci_ok_section)
        self.assertIsNotNone(m_gate, "could not locate ci-ok bash gate script")
        raw_gate = "\n".join(line[10:] for line in m_gate.group(1).splitlines())  # type: ignore[union-attr]

        def render_gate(
            scope_res: str = "success",
            results: dict[str, tuple[str, str]] | None = None,
        ) -> subprocess.CompletedProcess[str]:
            mapping = {
                "${{ needs.scope.result }}": scope_res,
            }
            defaults = {
                "test": ("success", "expect_test", "true"),
                "test-k8s-go": ("skipped", "expect_go", "false"),
                "test-rust": ("skipped", "expect_rust", "false"),
                "lint-helm": ("success", "expect_helm", "true"),
                "test-web": ("skipped", "expect_web", "false"),
            }
            overrides = results or {}
            for job, (def_res, flag_name, def_flag) in defaults.items():
                act_res, exp_flag = overrides.get(job, (def_res, def_flag))
                mapping[f"${{{{ needs.{job}.result }}}}"] = act_res
                mapping[f"${{{{ needs.scope.outputs.{flag_name} }}}}"] = exp_flag
            rendered = raw_gate
            for k, v in mapping.items():
                rendered = rendered.replace(k, v)
            return subprocess.run(["bash", "-c", rendered], capture_output=True, text=True)

        # Exact match passes when expected jobs succeed and unaffected jobs skip cleanly
        res_ok = render_gate()
        self.assertEqual(res_ok.returncode, 0, res_ok.stderr)

        # Fail-closed when an expected job skips, fails, or cancels
        for bad_state in ("skipped", "failure", "cancelled", ""):
            res_skip = render_gate(results={"test": (bad_state, "true")})
            self.assertNotEqual(res_skip.returncode, 0, f"ci-ok must fail closed when expected job is {bad_state!r}")

        # Fail-closed when an unexpected job fails or runs out of contract, or when scope fails or emits empty flag
        self.assertNotEqual(render_gate(results={"test-k8s-go": ("failure", "false")}).returncode, 0)
        self.assertNotEqual(render_gate(results={"test-k8s-go": ("skipped", "")}).returncode, 0)
        self.assertNotEqual(render_gate(scope_res="failure").returncode, 0)

        publish_wf = (ROOT / ".github" / "workflows" / "publish-k8s-plugin.yml").read_text(encoding="utf-8")
        self.assertIn(fork_safe_runner, publish_wf)
        self.assertIn("cache-from: type=gha", publish_wf)
        self.assertIn("cache-to: type=gha,mode=max", publish_wf)

        webhook_tpl = (ROOT / "charts" / "open-vgpu" / "templates" / "webhook.yaml").read_text(encoding="utf-8")
        self.assertIn(
            "(has(request.subResource) && request.subResource == 'ephemeralcontainers')",
            webhook_tpl,
            "webhook.yaml CEL matchConditions must guard optional request.subResource with has()",
        )


if __name__ == "__main__":
    unittest.main()
