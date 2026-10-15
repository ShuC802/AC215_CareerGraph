import os
import subprocess
import sys
import unittest
from pathlib import Path


SCHEMAS = Path(__file__).resolve().parents[1]
IMAGE = os.environ.get("CAREERGRAPH_TEST_IMAGE")


class ParserSmokeTests(unittest.TestCase):
    def test_cli_help_works_without_credentials(self):
        result = subprocess.run(
            [sys.executable, str(SCHEMAS / "parse_jobs.py"), "--help"],
            env={}, capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--limit", result.stdout)
        self.assertIn("--output", result.stdout)

    @unittest.skipUnless(IMAGE, "Set CAREERGRAPH_TEST_IMAGE to test a built image")
    def test_container_help_and_parser_work_without_network(self):
        run = ["docker", "run", "--rm", "--pull=never", "--network=none"]
        commands = [
            run + [IMAGE, "--help"],
            run + ["--entrypoint", "python", IMAGE, "-m", "unittest", "discover",
                   "-s", "tests", "-p", "test_parser.py", "-v"],
        ]
        for command in commands:
            with self.subTest(command=command):
                result = subprocess.run(command, capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
