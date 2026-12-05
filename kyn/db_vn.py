# -*- coding: utf-8 -*-
"""Cơ sở dữ liệu JSON gọn nhẹ hỗ trợ giao dịch ACID cho Kyn (`kyn/db_vn.py`)."""

from __future__ import annotations

import copy
import json
import os
import pathlib
import threading
from contextlib import contextmanager
from typing import Any, Callable, Iterator


class CơSởDữLiệu:
    """Lưu trữ bảng dữ liệu trong bộ nhớ hoặc đồng bộ nguyên tử ra tệp JSON."""

    def __init__(self, đường_dẫn: str | pathlib.Path | None = None) -> None:
        self._path = pathlib.Path(đường_dẫn) if đường_dẫn is not None else None
        self._tables: dict[str, list[dict[str, Any]]] = {}
        self._in_tx = False
        self._lock = threading.RLock()
        if self._path is not None and self._path.exists():
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._tables = {str(k): list(v) for k, v in raw.items() if isinstance(v, list)}

    def _flush(self) -> None:
        if self._path is None or self._in_tx:
            return
        with self._lock:
            self._path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            tmp = self._path.with_suffix(self._path.suffix + f".tmp.{os.urandom(6).hex()}")
            payload = json.dumps(self._tables, ensure_ascii=False, indent=2).encode("utf-8")
            def _open_600(p: str, f: int) -> int:
                return os.open(p, f | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
            with open(tmp, "wb", opener=_open_600) as fh:
                fh.write(payload)
            os.replace(tmp, self._path)

    def tạo_bảng(self, tên_bảng: str) -> None:
        if tên_bảng not in self._tables:
            self._tables[tên_bảng] = []
            self._flush()

    def chèn(self, tên_bảng: str, bản_ghi: dict[str, Any]) -> dict[str, Any]:
        if tên_bảng not in self._tables:
            self._tables[tên_bảng] = []
        row = copy.deepcopy(dict(bản_ghi))
        self._tables[tên_bảng].append(row)
        self._flush()
        return copy.deepcopy(row)

    def truy_vấn(
        self,
        tên_bảng: str,
        điều_kiện: Callable[[dict[str, Any]], bool] | None = None,
    ) -> list[dict[str, Any]]:
        rows = self._tables.get(tên_bảng, [])
        if điều_kiện is None:
            return [copy.deepcopy(r) for r in rows]
        return [copy.deepcopy(r) for r in rows if điều_kiện(r)]

    def cập_nhật(
        self,
        tên_bảng: str,
        giá_trị_mới: dict[str, Any],
        điều_kiện: Callable[[dict[str, Any]], bool] | None = None,
    ) -> int:
        rows = self._tables.get(tên_bảng, [])
        updated = 0
        for row in rows:
            if điều_kiện is None or điều_kiện(row):
                row.update(copy.deepcopy(giá_trị_mới))
                updated += 1
        if updated:
            self._flush()
        return updated

    def xóa(
        self,
        tên_bảng: str,
        điều_kiện: Callable[[dict[str, Any]], bool] | None = None,
    ) -> int:
        rows = self._tables.get(tên_bảng, [])
        if điều_kiện is None:
            removed = len(rows)
            self._tables[tên_bảng] = []
        else:
            kept = [r for r in rows if not điều_kiện(r)]
            removed = len(rows) - len(kept)
            self._tables[tên_bảng] = kept
        if removed:
            self._flush()
        return removed

    @contextmanager
    def giao_dịch(self) -> Iterator["CơSởDữLiệu"]:
        snapshot = copy.deepcopy(self._tables)
        prev_tx = self._in_tx
        self._in_tx = True
        try:
            yield self
        except Exception:
            self._tables = snapshot
            self._in_tx = prev_tx
            raise
        else:
            self._in_tx = prev_tx
            self._flush()


__all__ = ["CơSởDữLiệu"]
