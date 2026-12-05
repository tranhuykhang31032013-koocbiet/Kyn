"""Hồi quy hardening cho DataFrame, Tensor/MaTrận và API MLP tương thích."""

from __future__ import annotations

import json
import math
import random

import pytest

from kyn.ai import LớpNơRon, MạngNơRon
from kyn.dataframe import KhungDữLiệu
from kyn.ml import tensor
from kyn.tensor import MaTrận, MảngSố, softmax, tạo_ma_trận_đơn_vị


def test_dataframe_subset_setitem_and_indexing() -> None:
    frame = KhungDữLiệu({"a": [1, 2], "b": [3, 4], "c": [5, 6]})
    assert frame[["a", "c"]].các_cột == ["a", "c"]
    frame["d"] = [7, 8]
    assert frame["d"] == [7, 8]
    frame["a"] = [9, 10]
    assert frame["a"] == [9, 10]
    with pytest.raises(ValueError):
        frame["d"] = [1]


def test_dataframe_from_records_validates_and_fills_missing() -> None:
    frame = KhungDữLiệu.từ_danh_sách([{"a": 1}, {"b": 2}])
    assert frame.các_cột == ["a", "b"]
    assert frame["a"] == [1, None]
    assert frame["b"] == [None, 2]
    with pytest.raises(ValueError):
        KhungDữLiệu.từ_danh_sách([{"a": 1}, 3])


def test_dataframe_sort_mixed_types_reports_clear_error() -> None:
    frame = KhungDữLiệu({"x": [1, "hai", 3]})
    with pytest.raises(ValueError):
        frame.sắp_xếp_theo("x")


def test_dataframe_json_rejects_nan_and_csv_is_strict(tmp_path) -> None:
    frame = KhungDữLiệu({"x": [1.0, float("nan")]})
    with pytest.raises(ValueError):
        frame.xuất_json(tmp_path / "bad.json")
    good = KhungDữLiệu({"x": [1, 2], "y": ["a", "b"]})
    target = good.xuất_json(tmp_path / "good.json")
    assert json.loads(target.read_text(encoding="utf-8"))[1]["y"] == "b"

    broken = tmp_path / "broken.csv"
    broken.write_bytes(b"x\n\xff\xfe\n")
    with pytest.raises(UnicodeDecodeError):
        KhungDữLiệu.từ_csv(broken)


def test_dataframe_csv_roundtrip(tmp_path) -> None:
    frame = KhungDữLiệu({"tên": ["An", "Bình"], "tuổi": [20, 21]})
    path = tmp_path / "data.csv"
    frame.xuất_csv(path)
    loaded = KhungDữLiệu.từ_csv(path)
    assert loaded.các_cột == ["tên", "tuổi"]
    assert loaded["tuổi"] == [20, 21]


def test_legacy_matrix_operations_and_errors() -> None:
    matrix = MaTrận([[2.0, 1.0], [1.0, 3.0]])
    assert matrix.shape == (2, 2)
    inverse = matrix.nghịch_đảo()
    assert (matrix @ inverse).to_list()[0][0] == pytest.approx(1.0)
    solution = matrix.giải_hệ_phương_trình([5.0, 7.0])
    assert solution.to_list() == pytest.approx([1.6, 1.8])
    assert tạo_ma_trận_đơn_vị(2).to_list() == [[1.0, 0.0], [0.0, 1.0]]
    with pytest.raises(ValueError):
        MaTrận([[1.0, 2.0], [2.0]])
    with pytest.raises(ValueError):
        MaTrận([[1.0, 2.0], [2.0, 4.0]]).nghịch_đảo()


def test_legacy_vector_softmax_is_stable() -> None:
    values = MảngSố([1000.0, 1001.0, 999.0])
    probabilities = softmax(values)
    assert sum(probabilities.to_list()) == pytest.approx(1.0)
    assert all(math.isfinite(v) for v in probabilities.to_list())
    assert softmax(MảngSố([])).to_list() == []


def test_legacy_network_does_not_touch_global_random_state() -> None:
    random.seed(1234)
    expected = [random.random() for _ in range(3)]
    random.seed(1234)
    first = random.random()
    MạngNơRon([2, 3, 1], hạt_giống=9)
    remaining = [random.random() for _ in range(2)]
    assert [first, *remaining] == expected


def test_legacy_network_save_load_atomic_and_validated(tmp_path) -> None:
    model = MạngNơRon([2, 3, 1], hạt_giống=5)
    path = tmp_path / "model.json"
    model.lưu_mô_hình(path)
    assert not list(tmp_path.glob("*.tmp"))
    restored = MạngNơRon([1, 1])
    restored.nạp_mô_hình(path)
    assert model.dự_đoán([0.2, 0.7]) == restored.dự_đoán([0.2, 0.7])
    assert model.số_tham_số == 2 * 3 + 3 + 3 * 1 + 1

    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["cac_lop"][0]["trong_so"][0][0] = float("nan")
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        MạngNơRon([1, 1]).nạp_mô_hình(bad)
    with pytest.raises(ValueError):
        LớpNơRon.từ_trạng_thái(["không phải dict"])


def test_cache_detects_corruption_and_writes_atomically(tmp_path) -> None:
    from kyn.cache import KynCacheManager

    source = "x = 1 + 2\n"
    code = compile(source, "<cache-test>", "exec")
    manager = KynCacheManager()
    source_path = tmp_path / "demo.kyn"
    source_path.write_text(source, encoding="utf-8")
    manager.save_cached_code(source_path, source, code, ["cảnh báo"])
    entry = manager.get_cached_entry(source_path, source)
    assert entry is not None and entry[0] == code
    assert entry[1] == ["cảnh báo"]
    assert not list((tmp_path / ".kyn_cache").glob("*.tmp"))

    cache_files = list((tmp_path / ".kyn_cache").glob("*.pyc"))
    assert len(cache_files) == 1
    cache_files[0].write_bytes("marshal hỏng".encode("utf-8"))
    assert manager.get_cached_entry(source_path, source) is None
    assert not cache_files[0].exists()
    manager.save_cached_code(source_path, source, code)
    assert manager.get_cached_entry(source_path, source) is not None


def test_profiler_rejects_zero_repetitions_and_measures() -> None:
    from kyn.profiler import PhânTíchThờiGian, đo_thời_gian

    with pytest.raises(ValueError):
        đo_thời_gian(số_lần=0)
    with PhânTíchThờiGian() as timer:
        sum(range(100))
    assert timer.thời_gian >= 0.0
    assert timer.thời_gian_ms >= 0.0


def test_legacy_network_migrates_to_new_autograd_model() -> None:
    model = MạngNơRon([2, 4, 1], hạt_giống=11)
    migrated, warnings = model.sang_mô_hình_mới()
    assert warnings
    x = [[0.0, 1.0], [1.0, 0.0], [0.3, 0.7]]
    old = [row[0] for row in model.dự_đoán_hàng_loạt(x)]
    new = migrated(tensor(x)).tolist()
    for a, b in zip(old, (row[0] for row in new)):
        assert abs(a - b) < 1e-12


def test_legacy_network_evaluate_and_batch_predict() -> None:
    model = MạngNơRon([2, 2, 1], hạt_giống=3)
    rows = model.dự_đoán_hàng_loạt([[0.0, 1.0], [1.0, 0.0]])
    assert len(rows) == 2 and len(rows[0]) == 1
    metrics = model.đánh_giá([([0.0, 1.0], [1.0])])
    assert set(metrics) == {"mse", "độ_chính_xác"}
    assert math.isfinite(metrics["mse"])
