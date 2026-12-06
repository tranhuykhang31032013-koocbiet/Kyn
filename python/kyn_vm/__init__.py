from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional


@dataclass
class KynRunResult:
    status: str
    stdout: str
    stderr: str
    exit_code: int
    snapshot_path: Optional[str] = None
    suspend_value: Any = None
    bytes: Optional[int] = None


class KynVM:
    """Zero-dependency Python Host Bridge for Kyn's Continuation VM (.ksnap)."""

    def __init__(
        self,
        node_bin: str = "node",
        cli_path: Optional[str] = None,
        timeout: int = 30,
        kyn_bin: Optional[str] = None,
    ) -> None:
        self.node_bin = node_bin
        self.timeout = timeout
        self.cli_path: Optional[str]
        self.kyn_bin: Optional[str]

        if kyn_bin:
            self.kyn_bin = kyn_bin
            self.cli_path = None
        elif cli_path:
            self.cli_path = str(Path(cli_path).resolve())
            self.kyn_bin = None
        elif os.environ.get("KYN_BIN"):
            self.kyn_bin = os.environ["KYN_BIN"]
            self.cli_path = None
        elif os.environ.get("KYN_CLI_PATH"):
            self.cli_path = str(Path(os.environ["KYN_CLI_PATH"]).resolve())
            self.kyn_bin = None
        else:
            repo_cli = Path(__file__).resolve().parents[2] / "engine" / "cli.mjs"
            if repo_cli.exists():
                self.cli_path = str(repo_cli)
                self.kyn_bin = None
            else:
                found_bin = shutil.which("kyn") or shutil.which("ky")
                if found_bin:
                    self.kyn_bin = found_bin
                    self.cli_path = None
                else:
                    self.cli_path = str(repo_cli)
                    self.kyn_bin = None

    def _exec(self, args: list[str]) -> subprocess.CompletedProcess[str]:
        if self.kyn_bin:
            resolved_bin = str(self.kyn_bin)
            if not Path(resolved_bin).exists():
                which_bin = shutil.which(resolved_bin)
                if which_bin is None:
                    raise RuntimeError(
                        f"Kyn binary not found: {self.kyn_bin}. Install via 'npm install -g kyn-engine'."
                    )
                resolved_bin = which_bin
            if os.name == "nt" and resolved_bin.lower().endswith((".cmd", ".bat")):
                cmd = ["cmd.exe", "/c", resolved_bin, *args]
            else:
                cmd = [resolved_bin, *args]
        else:
            if not self.cli_path or not Path(self.cli_path).exists():
                raise RuntimeError(
                    f"Kyn CLI not found at {self.cli_path}. Install kyn-engine ('npm install -g kyn-engine') or pass cli_path/kyn_bin."
                )
            cmd = [self.node_bin, self.cli_path, *args]

        return subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=self.timeout,
            check=False,
        )

    def run(
        self,
        source: str,
        *,
        max_steps: Optional[int] = None,
        preempt: bool = False,
        freeze_path: Optional[str] = None,
        sandbox: bool = False,
        include_chunks: bool = False,
    ) -> KynRunResult:
        with tempfile.NamedTemporaryFile("w", suffix=".kyn", delete=False, encoding="utf-8") as tmp:
            tmp.write(source)
            tmp_path = tmp.name

        try:
            args: list[str] = []
            if sandbox:
                args.append("--sandbox")
            if max_steps is not None:
                args.extend(["--max-steps", str(max_steps)])
            if preempt:
                args.append("--preempt")
            if freeze_path:
                args.extend(["--freeze", str(freeze_path)])
            if include_chunks:
                args.append("--include-chunks")
            args.append(tmp_path)

            proc = self._exec(args)
            if proc.returncode == 0:
                return KynRunResult(
                    status="completed",
                    stdout=proc.stdout,
                    stderr=proc.stderr,
                    exit_code=0,
                )
            if proc.returncode == 2:
                suspend_val = None
                snap_bytes = None
                if freeze_path and Path(freeze_path).exists():
                    meta = self.inspect(freeze_path)
                    suspend_val = meta.get("suspendValue")
                    snap_bytes = meta.get("bytes")
                return KynRunResult(
                    status="suspended",
                    stdout=proc.stdout,
                    stderr=proc.stderr,
                    exit_code=2,
                    snapshot_path=freeze_path,
                    suspend_value=suspend_val,
                    bytes=snap_bytes,
                )
            return KynRunResult(
                status="error",
                stdout=proc.stdout,
                stderr=proc.stderr,
                exit_code=proc.returncode,
            )
        finally:
            try:
                Path(tmp_path).unlink(missing_ok=True)
            except OSError:
                pass

    def resume(
        self,
        snapshot_path: str,
        *,
        source_path: Optional[str] = None,
        resume_val: Any = None,
        freeze_path: Optional[str] = None,
        include_chunks: bool = False,
    ) -> KynRunResult:
        args = ["resume", str(snapshot_path)]
        if source_path:
            args.append(str(source_path))
        if resume_val is not None:
            args.extend(["--resume-val", json.dumps(resume_val)])
        if freeze_path:
            args.extend(["--freeze", str(freeze_path)])
        if include_chunks:
            args.append("--include-chunks")

        proc = self._exec(args)
        if proc.returncode == 0:
            return KynRunResult(status="completed", stdout=proc.stdout, stderr=proc.stderr, exit_code=0)
        if proc.returncode == 2:
            suspend_val = None
            snap_bytes = None
            if freeze_path and Path(freeze_path).exists():
                meta = self.inspect(freeze_path)
                suspend_val = meta.get("suspendValue")
                snap_bytes = meta.get("bytes")
            return KynRunResult(
                status="suspended",
                stdout=proc.stdout,
                stderr=proc.stderr,
                exit_code=2,
                snapshot_path=freeze_path,
                suspend_value=suspend_val,
                bytes=snap_bytes,
            )
        return KynRunResult(status="error", stdout=proc.stdout, stderr=proc.stderr, exit_code=proc.returncode)

    def fork(self, snapshot_path: str, out_path: str) -> str:
        proc = self._exec(["snap", "fork", str(snapshot_path), "-o", str(out_path)])
        if proc.returncode != 0:
            raise RuntimeError(f"Kyn snap fork failed: {proc.stderr or proc.stdout}")
        return str(out_path)

    def inspect(self, snapshot_path: str) -> dict[str, Any]:
        proc = self._exec(["snap", "inspect", str(snapshot_path), "--json"])
        if proc.returncode != 0:
            raise RuntimeError(f"Kyn snap inspect failed: {proc.stderr or proc.stdout}")
        return json.loads(proc.stdout)
