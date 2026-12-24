import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from run_batch import run_one  # noqa: E402


class BatchTests(unittest.TestCase):
    def test_hung_process_is_killed_and_retried(self):
        r = run_one([sys.executable, '-c', 'import time; time.sleep(30)'], timeout=0.5)
        self.assertEqual((r['status'], r['attempts']), ('timeout', 2))

    def test_failure_is_reported(self):
        self.assertEqual(run_one([sys.executable, '-c', 'raise SystemExit(3)'], 10)['status'], 'exit 3')

    def test_success_runs_once(self):
        r = run_one([sys.executable, '-c', 'pass'], 10)
        self.assertEqual((r['status'], r['attempts']), ('ok', 1))


if __name__ == '__main__':
    unittest.main()
