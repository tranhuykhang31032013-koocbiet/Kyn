import os
import shlex
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from kyn_vm import KynVM


def _make_executable_script(tmp_dir: str, name: str, python_body: str) -> str:
    tmp = Path(tmp_dir)
    impl_path = tmp / f"{name}_impl.py"
    impl_path.write_text(python_body, encoding="utf-8")

    if os.name == "nt":
        wrapper = tmp / f"{name}.cmd"
        wrapper.write_text(
            f'@echo off\r\n"{sys.executable}" "{impl_path}" %*\r\n',
            encoding="utf-8",
        )
    else:
        wrapper = tmp / name
        wrapper.write_text(
            f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(impl_path))} "$@"\n',
            encoding="utf-8",
        )
        wrapper.chmod(0o755)
    return str(wrapper)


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

    def test_missing_cli_path_and_kyn_bin_raise_runtime_error(self) -> None:
        vm_bad_cli = KynVM(cli_path="/nonexistent/cli.mjs")
        with self.assertRaises(RuntimeError) as cli_ctx:
            vm_bad_cli.run("print(1)\n")
        self.assertIn("kyn-engine", str(cli_ctx.exception))

        vm_bad_bin = KynVM(kyn_bin="nonexistent-kyn-bin-xyz")
        with self.assertRaises(RuntimeError) as bin_ctx:
            vm_bad_bin.run("print(1)\n")
        self.assertIn("kyn-engine", str(bin_ctx.exception))

        with self.assertRaises(RuntimeError) as inspect_ctx:
            vm_bad_bin.inspect("missing.ksnap")
        self.assertIn("kyn-engine", str(inspect_ctx.exception))

    def test_kyn_bin_executable_and_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            echo_script = (
                "import sys\n"
                "print('MOCK_KYN_ARGS=' + ' '.join(sys.argv[1:]))\n"
                "sys.exit(0)\n"
            )
            mock_bin = _make_executable_script(tmp, "kyn_mock_bin", echo_script)

            vm_mock = KynVM(kyn_bin=mock_bin)
            self.assertEqual(vm_mock.kyn_bin, mock_bin)
            self.assertIsNone(vm_mock.cli_path)
            mock_res = vm_mock.run("print(1)\n", sandbox=True)
            self.assertEqual(mock_res.status, "completed")
            self.assertIn("--sandbox", mock_res.stdout)

            with mock.patch.dict(os.environ, {"KYN_BIN": mock_bin}, clear=False):
                vm_env_bin = KynVM()
                self.assertEqual(vm_env_bin.kyn_bin, mock_bin)
                self.assertIsNone(vm_env_bin.cli_path)

            if self.vm.cli_path and Path(self.vm.cli_path).exists():
                passthrough_script = (
                    "import subprocess\n"
                    "import sys\n"
                    f"proc = subprocess.run([{self.vm.node_bin!r}, {self.vm.cli_path!r}, *sys.argv[1:]], check=False)\n"
                    "sys.exit(proc.returncode)\n"
                )
                real_wrapper = _make_executable_script(tmp, "kyn_real_wrapper", passthrough_script)

                vm_real_bin = KynVM(kyn_bin=real_wrapper)
                res_bin = vm_real_bin.run('print("from_kyn_bin", 6 * 7)\n', sandbox=True)
                self.assertEqual(res_bin.status, "completed")
                self.assertIn("from_kyn_bin 42", res_bin.stdout)

                vm_cli = KynVM(cli_path=self.vm.cli_path)
                self.assertEqual(vm_cli.cli_path, str(Path(self.vm.cli_path).resolve()))
                self.assertIsNone(vm_cli.kyn_bin)
                res_cli = vm_cli.run('print("from_cli_path")\n', sandbox=True)
                self.assertEqual(res_cli.status, "completed")
                self.assertIn("from_cli_path", res_cli.stdout)

                env_updates = {"KYN_CLI_PATH": self.vm.cli_path}
                with mock.patch.dict(os.environ, env_updates, clear=False):
                    os.environ.pop("KYN_BIN", None)
                    vm_env_cli = KynVM()
                    self.assertEqual(vm_env_cli.cli_path, str(Path(self.vm.cli_path).resolve()))
                    self.assertIsNone(vm_env_cli.kyn_bin)

    def test_resume_returns_suspend_value_and_bytes_when_suspended_again(self) -> None:
        script_body = (
            "import json\n"
            "import sys\n"
            "from pathlib import Path\n"
            "\n"
            "args = sys.argv[1:]\n"
            "if args and args[0] == 'resume':\n"
            "    freeze_path = None\n"
            "    if '--freeze' in args:\n"
            "        idx = args.index('--freeze')\n"
            "        freeze_path = args[idx + 1]\n"
            "    if freeze_path:\n"
            "        Path(freeze_path).write_bytes(b'KSNAP_NEXT_DATA')\n"
            "    print('paused again')\n"
            "    sys.exit(2)\n"
            "if len(args) >= 3 and args[0] == 'snap' and args[1] == 'inspect':\n"
            "    print(json.dumps({\n"
            "        'format': 'ksnap',\n"
            "        'reason': 'suspend',\n"
            "        'suspendValue': {'step': 2, 'prompt': 'confirm'},\n"
            "        'bytes': 512,\n"
            "    }))\n"
            "    sys.exit(0)\n"
            "sys.exit(1)\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            fake_bin = _make_executable_script(tmp, "kyn_suspend_resume", script_body)
            vm = KynVM(kyn_bin=fake_bin)

            initial_snap = str(Path(tmp) / "initial.ksnap")
            Path(initial_snap).write_bytes(b"KSNAP_INIT")
            next_snap = str(Path(tmp) / "next.ksnap")

            res = vm.resume(initial_snap, resume_val={"ok": True}, freeze_path=next_snap)
            self.assertEqual(res.status, "suspended")
            self.assertEqual(res.exit_code, 2)
            self.assertEqual(res.snapshot_path, next_snap)
            self.assertEqual(res.suspend_value, {"step": 2, "prompt": "confirm"})
            self.assertEqual(res.bytes, 512)
            self.assertIn("paused again", res.stdout)
            self.assertTrue(Path(next_snap).exists())

            res_no_freeze = vm.resume(initial_snap)
            self.assertEqual(res_no_freeze.status, "suspended")
            self.assertEqual(res_no_freeze.exit_code, 2)
            self.assertIsNone(res_no_freeze.snapshot_path)
            self.assertIsNone(res_no_freeze.suspend_value)
            self.assertIsNone(res_no_freeze.bytes)


if __name__ == "__main__":
    unittest.main()
