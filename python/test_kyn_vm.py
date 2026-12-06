import tempfile
import unittest
from pathlib import Path

from kyn_vm import KynVM


class TestKynVMBridge(unittest.TestCase):
    def setUp(self) -> None:
        self.vm = KynVM()

    def test_run_completed(self) -> None:
        res = self.vm.run('print("hello_from_py", 2 + 3)\n', sandbox=True)
        self.assertEqual(res.status, "completed")
        self.assertIn("hello_from_py 5", res.stdout)

    def test_preempt_inspect_fork_resume(self) -> None:
        code = "total = 0\nfor i in range(100):\n    total += i\nprint('SUM=', total)\n"
        with tempfile.TemporaryDirectory() as tmp:
            src_path = Path(tmp) / "loop.kyn"
            src_path.write_text(code, encoding="utf-8")
            snap_path = str(Path(tmp) / "loop.ksnap")
            fork_path = str(Path(tmp) / "branch.ksnap")

            res = self.vm.run(code, max_steps=50, preempt=True, freeze_path=snap_path)
            self.assertEqual(res.status, "suspended")
            self.assertIsNotNone(res.bytes)
            self.assertGreater(res.bytes, 0)

            meta = self.vm.inspect(snap_path)
            self.assertEqual(meta["format"], "ksnap")
            self.assertEqual(meta["reason"], "preempt")

            self.vm.fork(snap_path, fork_path)
            self.assertTrue(Path(fork_path).exists())

            resumed = self.vm.resume(fork_path, source_path=str(src_path))
            self.assertEqual(resumed.status, "completed")
            self.assertIn("SUM= 4950", resumed.stdout)


if __name__ == "__main__":
    unittest.main()
