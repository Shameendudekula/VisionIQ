"""Offline regression checks for private release-file generation."""

import json
import tempfile
import unittest
from pathlib import Path

from prepare_release import LEGACY, REQUIRED, prepare


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.source = Path(directory.name) / "old.json"
        self.target = self.source.with_name("new.json")
        self.params = {k: {"value": "fixture"} for k in REQUIRED}
        self.params.update(
            redisUrl={"value": "rediss://cache.invalid:6379/0"},
            redisHost={"value": "cache.invalid"},
            backendImage={"value": "obsolete"},
            mlImage={"value": "obsolete"},
            inferencePaused={"value": False},
            registrationInviteOnly={"value": False},
            downloadCheckpoints={"value": True},
        )
        self.save()

    def save(self):
        self.source.write_text(json.dumps({"parameters": self.params}))
        self.source.chmod(0o600)

    def test_locked_output(self):
        old = self.source.read_bytes()
        prepare(self.source, self.target, "a" * 64, "b" * 64)
        self.assertEqual(self.source.read_bytes(), old)
        self.assertEqual(self.target.stat().st_mode & 0o777, 0o600)
        result = json.loads(self.target.read_text())["parameters"]
        self.assertNotIn("backendImage", result)
        self.assertNotIn("mlImage", result)
        self.assertTrue(result["inferencePaused"]["value"])
        self.assertTrue(result["registrationInviteOnly"]["value"])
        self.assertFalse(result["downloadCheckpoints"]["value"])
        with self.assertRaises(FileExistsError):
            prepare(self.source, self.target, "a" * 64, "b" * 64)

    def test_legacy_or_invalid_digests(self):
        for bad in ["latest", "g" * 64, "b" * 64, *(s.ljust(64, "0") for s in LEGACY)]:
            with self.assertRaises(ValueError):
                prepare(self.source, self.target, bad, "b" * 64)
        self.assertFalse(self.target.exists())

    def test_insecure_input(self):
        for field, value in [
            ("redisHost", "wrong.invalid"),
            ("redisUrl", "redis://cache.invalid:6379/0"),
            ("apiRequestsPerMinute", 999),
        ]:
            original = self.params.get(field)
            self.params[field] = {"value": value}
            self.save()
            with self.assertRaises(ValueError):
                prepare(self.source, self.target, "a" * 64, "b" * 64)
            if original is not None:
                self.params[field] = original
        self.assertFalse(self.target.exists())
