# -*- coding: utf-8 -*-
"""Kiểm thử cho các module stdlib tiếng Việt mới: regex_vn, graph_vn, db_vn, ml.metrics_extra."""

from __future__ import annotations

import pathlib

import pytest

from kyn.db_vn import CơSởDữLiệu
from kyn.graph_vn import ĐồThị
from kyn.ml.metrics_extra import (
    cosine_similarity,
    ma_trận_nhầm_lẫn,
    r2_score,
    top_k_accuracy,
)
from kyn.regex_vn import (
    MẪU_EMAIL,
    MẪU_SDT_VN,
    BiểuThứcChínhQuy,
    khớp_mẫu,
    thay_thế_mẫu,
)


def test_regex_vn_patterns_and_operations() -> None:
    rx = BiểuThứcChínhQuy(MẪU_EMAIL)
    assert rx.khớp("khang@kyn.dev")
    assert not rx.khớp("khong-hop-le")
    assert rx.tìm_tất_cả("a@b.vn và c@d.com") == ["a@b.vn", "c@d.com"]
    assert khớp_mẫu(MẪU_SDT_VN, "0912345678")
    assert thay_thế_mẫu(r"\d+", "#", "a1b22") == "a#b#"


def test_graph_vn_bfs_dfs_dijkstra_and_topo() -> None:
    g = ĐồThị(có_hướng=True)
    g.thêm_cạnh("A", "B", 2.0)
    g.thêm_cạnh("B", "C", 3.0)
    g.thêm_cạnh("A", "C", 10.0)
    assert g.bfs("A") == ["A", "B", "C"]
    assert g.dfs("A") == ["A", "B", "C"]
    dist, path = g.đường_đi_ngắn_nhất("A", "C")
    assert dist == 5.0
    assert path == ["A", "B", "C"]
    assert g.sắp_xếp_topo() == ["A", "B", "C"]


def test_db_vn_acid_transaction_and_persistence(tmp_path: pathlib.Path) -> None:
    db_file = tmp_path / "test_db.json"
    db = CơSởDữLiệu(db_file)
    db.tạo_bảng("người_dùng")
    db.chèn("người_dùng", {"id": 1, "tên": "An"})
    assert len(db.truy_vấn("người_dùng")) == 1

    with pytest.raises(RuntimeError):
        with db.giao_dịch():
            db.chèn("người_dùng", {"id": 2, "tên": "Bình"})
            raise RuntimeError("hủy giao dịch")
    # Rollback đảm bảo bản ghi id=2 không bị lưu
    assert len(db.truy_vấn("người_dùng")) == 1

    with db.giao_dịch():
        db.cập_nhật("người_dùng", {"tên": "An Nguyễn"}, lambda r: r["id"] == 1)

    db2 = CơSởDữLiệu(db_file)
    assert db2.truy_vấn("người_dùng")[0]["tên"] == "An Nguyễn"


def test_ml_metrics_extra() -> None:
    cm = ma_trận_nhầm_lẫn([0, 1, 1, 0], [0, 1, 0, 0])
    assert cm == [[2, 0], [1, 1]]
    assert r2_score([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == 1.0
    assert abs(cosine_similarity([1.0, 0.0], [1.0, 0.0]) - 1.0) < 1e-9
    assert top_k_accuracy([0, 2], [[0.8, 0.1, 0.1], [0.2, 0.5, 0.3]], k=2) == 1.0
