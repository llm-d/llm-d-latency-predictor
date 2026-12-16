#!/usr/bin/env python3
"""Tests for Latency Predictor release evidence."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from generate_release_evidence import EvidenceError, generate_evidence


class ReleaseEvidenceTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.requirements = Path(self.temporary.name) / "requirements.txt"
        self.requirements.write_text("fastapi==1.0.0\n", encoding="utf-8")

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def generate(self, digests=None):
        return generate_evidence(
            repository="llm-d/llm-d-latency-predictor",
            version="v1.2.3-rc.1",
            source_sha="a" * 40,
            plan_sha256="b" * 64,
            workflow_run_url=(
                "https://github.com/llm-d/llm-d-latency-predictor/actions/runs/1"
            ),
            digests=digests or {},
            requirements=self.requirements,
        )

    def test_complete_evidence_records_three_images_and_dependencies(self):
        evidence = self.generate(
            {
                "prediction": "sha256:" + "1" * 64,
                "training": "sha256:" + "2" * 64,
                "test": "sha256:" + "3" * 64,
            }
        )

        self.assertEqual(evidence["evidence_status"], "complete")
        self.assertFalse(evidence["published"])
        self.assertEqual(len(evidence["artifacts"]), 3)
        self.assertEqual(evidence["dependencies"]["entries"], ["fastapi==1.0.0"])

    def test_missing_digests_are_explicitly_partial(self):
        evidence = self.generate()

        self.assertEqual(evidence["evidence_status"], "partial")
        self.assertTrue(
            all(artifact["digest"] is None for artifact in evidence["artifacts"])
        )

    def test_invalid_digest_is_rejected(self):
        with self.assertRaisesRegex(EvidenceError, "invalid digest"):
            self.generate({"prediction": "not-a-digest"})


if __name__ == "__main__":
    unittest.main()
