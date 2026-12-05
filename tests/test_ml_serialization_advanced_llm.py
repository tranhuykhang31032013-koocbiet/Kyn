"""Kiểm thử checkpoint/model serialization, tính năng nâng cao và LLM."""

from __future__ import annotations

import json
import math
import pathlib
import urllib.error

import pytest

from kyn.ml import (
    Adam,
    CheckpointError,
    Dense,
    ExperimentTracker,
    HyperparameterSearch,
    InferenceEngine,
    LLMClient,
    LLMConfig,
    LLMError,
    MockProvider,
    ModelRegistry,
    OpenAICompatibleProvider,
    RandomForestClassifier,
    Sequential,
    VotingClassifier,
    build_model,
    checkpoint_info,
    create_provider,
    dequantize_state_dict,
    distill,
    export_model,
    import_model,
    load_checkpoint,
    load_model,
    migrate_legacy_model,
    prune_model,
    pruning_report,
    quantization_report,
    quantize_state_dict,
    save_checkpoint,
    save_model,
    seed_everything,
    tensor,
)
from kyn.ml.serialization import CHECKPOINT_FORMAT


def _model() -> Sequential:
    return Sequential(Dense(3, 5), Dense(5, 2))


def test_checkpoint_roundtrip_includes_optimizer_and_metadata(tmp_path: pathlib.Path) -> None:
    seed_everything(1)
    model = _model()
    optimizer = Adam(model.parameters(), lr=0.02)
    x = tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    model(x).sum().backward()
    optimizer.step()
    path = tmp_path / "model.ckpt"
    saved = save_checkpoint(
        path,
        model,
        optimizer=optimizer,
        metadata={"epoch": 3, "note": "thử nghiệm"},
    )
    assert saved == path
    info = checkpoint_info(path)
    assert info["format"] == CHECKPOINT_FORMAT
    assert info["metadata"]["epoch"] == 3
    restored = _model()
    restored_optimizer = Adam(restored.parameters(), lr=0.02)
    loaded = load_checkpoint(path, model=restored, optimizer=restored_optimizer)
    assert loaded["metadata"]["note"] == "thử nghiệm"
    assert model(x).allclose(restored(x), atol=1e-12)
    assert restored_optimizer.param_groups[0]["lr"] == 0.02


def test_save_and_load_model_without_explicit_architecture(tmp_path: pathlib.Path) -> None:
    model = _model()
    path = save_model(tmp_path / "model.pt", model, metadata={"tên": "m"})
    clone = load_model(path)
    assert isinstance(clone, Sequential)
    x = tensor([[1.0, 2.0, 3.0]])
    assert model(x).allclose(clone(x), atol=1e-12)


def test_build_model_from_spec_roundtrip(tmp_path: pathlib.Path) -> None:
    spec = {
        "kind": "Sequential",
        "modules": [
            {"kind": "Linear", "in_features": 4, "out_features": 6},
            {"kind": "Activation", "name": "relu"},
            {"kind": "Linear", "in_features": 6, "out_features": 1},
        ],
    }
    model = build_model(spec)
    assert model(tensor([[1.0, 2.0, 3.0, 4.0]])).shape == (1, 1)
    path = tmp_path / "spec.ckpt"
    save_checkpoint(path, model, include_spec=True)
    clone = load_model(path)
    assert model(tensor([[1.0, 0.0, -1.0, 2.0]])).allclose(
        clone(tensor([[1.0, 0.0, -1.0, 2.0]])), atol=1e-12
    )


def test_corrupted_and_truncated_checkpoint_is_rejected(tmp_path: pathlib.Path) -> None:
    model = _model()
    path = save_checkpoint(tmp_path / "good.ckpt", model)
    raw = path.read_bytes()
    corrupted = tmp_path / "bad.ckpt"
    corrupted.write_bytes(raw[:-2] + b"xx")
    with pytest.raises((CheckpointError, ValueError, json.JSONDecodeError)):
        load_checkpoint(corrupted)
    truncated = tmp_path / "truncated.ckpt"
    truncated.write_bytes(raw[: len(raw) // 2])
    with pytest.raises((CheckpointError, ValueError, json.JSONDecodeError)):
        load_checkpoint(truncated)


def test_checkpoint_rejects_wrong_shape_and_oversized_payload(tmp_path: pathlib.Path) -> None:
    path = save_checkpoint(tmp_path / "m.ckpt", _model())
    wrong = Sequential(Dense(3, 5), Dense(5, 4))
    with pytest.raises(CheckpointError):
        load_checkpoint(path, model=wrong)
    huge = tmp_path / "huge.ckpt"
    with open(huge, "wb") as handle:
        handle.truncate(257 * 1024 * 1024)
    with pytest.raises(CheckpointError):
        load_checkpoint(huge)


def test_legacy_model_migration_transposes_weights() -> None:
    legacy = {
        "dinh_dang": "Kyn-NeuralNet-1.0",
        "cau_truc": [2, 2, 1],
        "kich_hoat_cac_lop": ["tanh", "sigmoid"],
        "hat_giong": 7,
        "cac_lop": [
            {
                "so_dau_vao": 2,
                "so_no_ron": 2,
                "kich_hoat": "tanh",
                "trong_so": [[0.1, 0.2], [0.3, 0.4]],
                "do_lech": [0.5, -0.5],
            },
            {
                "so_dau_vao": 2,
                "so_no_ron": 1,
                "kich_hoat": "sigmoid",
                "trong_so": [[1.0], [-1.0]],
                "do_lech": [0.25],
            },
        ],
    }
    migrated, notes = migrate_legacy_model(legacy)
    assert isinstance(migrated, Sequential)
    assert notes
    state = migrated.state_dict()
    assert state["0.weight"]["shape"] == [2, 2]
    assert state["0.weight"]["data"] == [[0.1, 0.3], [0.2, 0.4]]
    assert state["0.bias"]["data"] == [0.5, -0.5]


def test_export_import_model(tmp_path: pathlib.Path) -> None:
    model = _model()
    path = export_model(tmp_path / "export.json", model, metadata={"v": 1})
    clone = import_model(path)
    x = tensor([[0.2, -0.1, 0.7]])
    assert model(x).allclose(clone(x), atol=1e-12)


def test_registry_versions_and_delete(tmp_path: pathlib.Path) -> None:
    registry = ModelRegistry(tmp_path / "registry")
    first = registry.register("phân_loại", _model(), metadata={"score": 0.9})
    second = registry.register("phân_loại", _model(), metadata={"score": 0.95})
    assert first["version"] != second["version"]
    assert registry.latest("phân_loại") == second["version"]
    loaded, info = registry.get("phân_loại", version=second["version"])
    assert isinstance(loaded, Sequential)
    assert info["version"] == second["version"]
    assert len(registry.list()["phân_loại"]) >= 2
    registry.delete("phân_loại", second["version"])
    assert registry.latest("phân_loại") == first["version"]


def test_experiment_tracker_and_best_run(tmp_path: pathlib.Path) -> None:
    tracker = ExperimentTracker(tmp_path / "runs")
    run_a = tracker.start_run("a", params={"lr": 0.1})
    tracker.log({"loss": 0.5, "accuracy": 0.7})
    tracker.log({"loss": 0.2, "accuracy": 0.9})
    tracker.end()
    tracker.start_run("b", params={"lr": 0.01})
    tracker.log({"loss": 0.8, "accuracy": 0.6})
    tracker.end()
    runs = tracker.list_runs()
    assert len(runs) == 2
    best = tracker.best(metric="loss", mode="min")
    assert best["run"]["id"] == run_a["id"]
    loaded = tracker.load_run(run_a["id"])
    assert loaded["metrics"][-1]["loss"] == 0.2


def test_hyperparameter_search_grid_and_random() -> None:
    search = HyperparameterSearch(seed=2)
    seen: list[dict] = []

    def train(params: dict) -> float:
        seen.append(dict(params))
        return (params["a"] - 1) ** 2 + (params["b"] - 3) ** 2

    grid = search.run({"a": [0, 1, 2], "b": [2, 3, 4]}, train, mode="min")
    assert grid["best_params"] == {"a": 1, "b": 3}
    assert grid["best_score"] == 0.0
    assert len(seen) == 9
    random_result = search.run(
        {"a": [0, 1, 2], "b": [2, 3, 4]}, train, max_trials=4, mode="min"
    )
    assert random_result["best_score"] == 0.0


def test_voting_classifier_soft_and_hard() -> None:
    x = tensor([[0.0], [0.2], [0.4], [1.8], [2.0], [2.2]])
    y = tensor([0, 0, 0, 1, 1, 1], dtype="int64")
    estimators = [
        RandomForestClassifier(n_estimators=7, random_state=1),
        RandomForestClassifier(n_estimators=7, random_state=2),
    ]
    for voting in ("hard", "soft"):
        model = VotingClassifier(estimators, voting=voting).fit(x, y)
        assert list(model.predict(x)) == y.tolist()
        if voting == "soft":
            proba = tensor(model.predict_proba(x))
            assert proba.shape == (6, 2)
            assert proba.sum(axis=1).allclose(tensor([1.0] * 6))


def test_quantization_and_pruning_are_reversible_and_measured() -> None:
    model = _model()
    state = model.state_dict()
    quantized = quantize_state_dict(state, bits=8)
    report = quantization_report(state, quantized)
    assert report["compression_ratio"] > 1.0
    restored = dequantize_state_dict(quantized)
    assert set(restored) == set(state)
    masks = prune_model(model, amount=0.5, method="magnitude")
    pruning = pruning_report(model, masks)
    assert 0.0 < pruning["sparsity"] <= 1.0
    def _flat_values(value):
        if isinstance(value, list):
            for item in value:
                yield from _flat_values(item)
        else:
            yield value

    assert all(math.isfinite(v) for p in model.parameters() for v in _flat_values(p.tolist()))


def test_distillation_returns_finite_history() -> None:
    seed_everything(2)
    teacher = Sequential(Dense(2, 8), Dense(8, 2))
    student = Sequential(Dense(2, 4), Dense(4, 2))
    x = tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = tensor([0, 1, 1, 0], dtype="int64")
    history = distill(teacher, student, (x, y), epochs=4, batch_size=4, seed=2)
    assert len(history) == 4
    assert all(math.isfinite(row["loss"]) for row in history)


def test_inference_engine_predict_and_benchmark() -> None:
    engine = InferenceEngine(_model(), batch_size=2)
    x = tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    prediction = engine.predict(x)
    assert prediction.shape == (3, 2)
    engine.warmup(x)
    result = engine.benchmark(x, iterations=2)
    assert result["iterations"] == 2
    assert result["throughput_samples_per_second"] > 0


def test_mock_llm_client_and_errors() -> None:
    provider = MockProvider(response="xin chào")
    client = LLMClient(provider)
    assert client.chat("chào", system="ngắn gọn") == "xin chào"
    assert provider.calls[0][0]["role"] == "system"
    assert "".join(client.stream("chào")) == "xin chào"
    assert provider.calls[-1][-1]["content"] == "chào"
    with pytest.raises(ValueError):
        client.chat("")
    config = LLMConfig(provider="mock")
    assert isinstance(create_provider(config), MockProvider)


class _FakeResponse:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        self.closed = False
        self.lines = payload.splitlines(keepends=True)

    def read(self) -> bytes:
        return self.payload

    def __iter__(self):
        return iter(self.lines)

    def close(self) -> None:
        self.closed = True


def test_openai_compatible_retry_and_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KYN_TEST_KEY", "secret")
    config = LLMConfig(
        provider="openai",
        model="test-model",
        base_url="https://example.invalid/v1",
        api_key_env="KYN_TEST_KEY",
        max_retries=2,
    )
    calls = {"count": 0}
    complete_response = _FakeResponse(
        json.dumps({"choices": [{"message": {"content": "kết quả"}}]}).encode(
            "utf-8"
        )
    )
    responses = [
        urllib.error.HTTPError("https://x", 503, "busy", None, None),
        complete_response,
    ]

    def opener(request, timeout=0):
        calls["count"] += 1
        result = responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    provider = OpenAICompatibleProvider(config, opener=opener, sleeper=lambda _: None)
    assert provider.complete([{"role": "user", "content": "hỏi"}]) == "kết quả"
    assert calls["count"] == 2
    assert complete_response.closed

    stream_response = _FakeResponse(
        b'data: {"choices":[{"delta":{"content":"a"}}]}\n'
        b'data: {"choices":[{"delta":{"content":"b"}}]}\n'
        b"data: [DONE]\n"
    )
    provider = OpenAICompatibleProvider(
        config, opener=lambda *a, **k: stream_response, sleeper=lambda _: None
    )
    assert "".join(provider.stream([{"role": "user", "content": "x"}])) == "ab"
    assert stream_response.closed


def test_missing_api_key_is_reported_without_leaking(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KYN_MISSING_KEY", raising=False)
    config = LLMConfig(provider="openai", api_key_env="KYN_MISSING_KEY")
    provider = OpenAICompatibleProvider(config, opener=lambda *a, **k: None)
    with pytest.raises(LLMError) as error:
        provider.complete([{"role": "user", "content": "x"}])
    assert "KYN_MISSING_KEY" in str(error.value)
    assert "secret" not in str(error.value)
