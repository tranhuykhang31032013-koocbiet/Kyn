"""Regression tests cho đợt rà soát toàn bộ Kyn 9.1.0-dev."""

from __future__ import annotations

import json
import math
import pathlib
import sys
import types

import pytest

from kyn.ml import (
    PCA,
    RNN,
    SGD,
    AdaGrad,
    Adam,
    BatchNorm1d,
    EarlyStopping,
    ExperimentTracker,
    GaussianNB,
    History,
    HyperparameterSearch,
    InferenceEngine,
    KMeans,
    KNeighborsClassifier,
    LabelEncoder,
    Linear,
    LogisticRegression,
    MaxPool2d,
    ModelRegistry,
    MultiheadAttention,
    OneHotEncoder,
    Sequential,
    SimpleImputer,
    Trainer,
    VotingClassifier,
    accuracy,
    confusion_matrix,
    cross_entropy,
    dequantize_state_dict,
    load_model,
    matmul,
    negative_log_likelihood,
    ones,
    precision_recall_f1,
    quantize_state_dict,
    save_model,
    softmax,
    tensor,
    train_test_split,
    where,
)
from kyn.ml.classical import (
    DecisionTreeClassifier,
    RandomForestClassifier,
)
from kyn.ml.losses import categorical_cross_entropy
from kyn.ml.random import Generator
from kyn.ml.serialization import CheckpointError, build_model


def test_tensor_empty_and_dtype_contracts() -> None:
    empty = tensor([])
    assert empty.dtype == "float64"
    assert empty.sum().item() == 0.0
    assert empty.prod().item() == 1.0
    for operation in (empty.mean, empty.max, empty.min, empty.argmax, empty.softmax):
        with pytest.raises(ValueError):
            operation()
    assert tensor([0.0, 1.0, 2.0])[10:20].tolist() == []

    x = tensor([[1.0, 2.0], [3.0, 4.0]], dtype="float32")
    assert (x + 1.0).dtype == "float32"
    assert (1.0 + x).dtype == "float32"
    assert (x / 2.0).dtype == "float32"
    assert x.mean().dtype == "float32"
    assert matmul(x, x.T).dtype == "float32"
    assert where(x > 2.0, x, 0.0).dtype == "float32"

    with pytest.raises(Exception):
        tensor([1.0, 2.0]).reshape(True, 2)
    with pytest.raises(Exception):
        tensor([1.0, 2.0]).reshape(1.5, 2)
    with pytest.raises(Exception):
        tensor(1.0).sum(axis=0)
    with pytest.raises(Exception):
        softmax(tensor(1.0))


def test_nn_dtype_freeze_and_attention_shapes() -> None:
    layer = Linear(3, 4)
    layer.weight.requires_grad_(False)
    layer.to("float32")
    assert layer.weight.dtype == "float32"
    assert layer.weight.requires_grad is False
    layer.bias = None
    assert "bias" not in dict(layer.named_parameters())

    with pytest.raises(ValueError):
        BatchNorm1d(2, eps=-1.0)
    with pytest.raises(ValueError):
        BatchNorm1d(2, momentum=2.0)

    rnn = RNN(2, 3, num_layers=2, dropout=1.0, generator=Generator(1))
    output, hidden = rnn(ones(2, 4, 2))
    assert all(math.isfinite(value) for value in output._contiguous_data())
    assert all(math.isfinite(value) for value in hidden._contiguous_data())

    pool = MaxPool2d(5)
    with pytest.raises(Exception):
        pool(ones(1, 1, 2, 2))

    attention = MultiheadAttention(4, 2, batch_first=False)
    query = ones(3, 4)
    result, weights = attention(query, query, query)
    assert result.shape == (3, 4)
    assert weights.shape == (3, 3)
    assert math.isclose(float(weights.sum().item()), 3.0, rel_tol=1e-6)


def test_estimators_validate_and_logistic_regularizes() -> None:
    x = tensor([[0.0], [0.2], [1.8], [2.0]])
    y = tensor([0, 0, 1, 1], dtype="int64")
    for model in (
        LogisticRegression(learning_rate=0.1, max_iter=100),
        KNeighborsClassifier(n_neighbors=1),
        GaussianNB(),
        DecisionTreeClassifier(max_depth=2),
        RandomForestClassifier(n_estimators=3, random_state=1),
        KMeans(n_clusters=2, random_state=1, n_init=1),
    ):
        model.fit(x, y)
        with pytest.raises(ValueError):
            model.predict(tensor([[1.0, 2.0]]))

    with pytest.raises(RuntimeError):
        KNeighborsClassifier().predict(tensor([[1.0]]))
    with pytest.raises(RuntimeError):
        PCA().inverse_transform(tensor([[1.0]]))
    with pytest.raises(ValueError):
        GaussianNB().fit(tensor([]), tensor([]))
    with pytest.raises(ValueError):
        KNeighborsClassifier().fit(tensor([]), tensor([]))
    with pytest.raises(ValueError):
        DecisionTreeClassifier(max_features=0)
    with pytest.raises(ValueError):
        PCA().fit(tensor([[]]))

    plain = LogisticRegression(
        learning_rate=0.01, max_iter=1000, l2=0.0, fit_intercept=False, tol=1e-12
    ).fit(tensor([[10.0], [20.0]]), tensor([0, 1], dtype="int64"))
    regularized = LogisticRegression(
        learning_rate=0.01, max_iter=1000, l2=10.0, fit_intercept=False, tol=1e-12
    ).fit(tensor([[10.0], [20.0]]), tensor([0, 1], dtype="int64"))
    assert abs(regularized.coef_[0][0]) < abs(plain.coef_[0][0])


def test_metrics_handle_logits_one_hot_and_single_column() -> None:
    logits = tensor([[4.0, 0.0], [0.0, 3.0], [2.0, 0.0]])
    labels = tensor([0, 1, 1], dtype="int64")
    assert accuracy(logits, labels) == pytest.approx(2 / 3)
    assert confusion_matrix(logits, labels) == [[1, 0], [1, 1]]
    report = precision_recall_f1(logits, labels, average="macro")
    assert 0.0 <= report["f1"] <= 1.0

    one_hot = tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    assert accuracy(one_hot, one_hot) == 1.0
    probabilities = tensor([[0.9], [0.2], [0.7]])
    assert accuracy(probabilities, tensor([1, 0, 1], dtype="int64")) == 1.0


def test_losses_honor_vietnamese_reduction_and_validate_labels() -> None:
    logits = tensor([[2.0, 0.0], [0.0, 2.0]])
    labels = tensor([0, 1], dtype="int64")
    mean_loss = categorical_cross_entropy(logits, labels, reduction="trung_bình")
    sum_loss = categorical_cross_entropy(logits, labels, reduction="tổng")
    assert sum_loss.item() == pytest.approx(mean_loss.item() * 2)

    ignored = categorical_cross_entropy(
        logits, tensor([0, -1], dtype="int64"), reduction="trung_bình", ignore_index=-1
    )
    assert ignored.item() == pytest.approx(mean_loss.item())

    with pytest.raises(ValueError):
        negative_log_likelihood(logits.log_softmax(), tensor([5, 0], dtype="int64"))
    with pytest.raises(ValueError):
        negative_log_likelihood(logits.log_softmax(), tensor([-1, 0], dtype="int64"))


def test_data_and_preprocessing_edges() -> None:
    with pytest.raises(ValueError):
        train_test_split(tensor([[1.0]]), tensor([0], dtype="int64"), test_size=0.5)
    with pytest.raises(ValueError):
        train_test_split(tensor([]), tensor([]))

    encoder = OneHotEncoder().fit([["a", "x"], ["b", "y"]])
    with pytest.raises(ValueError):
        encoder.transform([["a"]])
    label_encoder = LabelEncoder()
    with pytest.raises(ValueError):
        label_encoder.fit([])
    with pytest.raises(RuntimeError):
        label_encoder.inverse_transform([0])
    with pytest.raises(ValueError):
        SimpleImputer().fit([[]])


def test_trainer_validation_split_and_early_stopping_restore() -> None:
    x = tensor([[float(i), float(i % 2)] for i in range(12)])
    y = tensor([i % 2 for i in range(12)], dtype="int64")
    weights = tensor([1.0] * 12)
    model = Sequential(Linear(2, 2))
    trainer = Trainer(
        model,
        optimizer=SGD(model.parameters(), lr=1e-3),
        loss_fn=cross_entropy,
        metrics={"accuracy": accuracy},
        verbose=False,
    )
    history = trainer.fit((x, y, weights), epochs=1, batch_size=4, validation_split=0.25)
    assert len(history) == 1
    assert "val_loss" in history.last()

    with pytest.raises(ValueError):
        trainer.fit((x, y), epochs=1, start_epoch=-1)

    early = EarlyStopping(monitor="loss", patience=10, restore_best_weights=True)
    early.best = 1.0
    early.best_state = model.state_dict()
    model[0].weight._data = [99.0] * model[0].weight.numel
    early.on_train_end(trainer)
    assert model.state_dict() == early.best_state

    with pytest.raises(ValueError):
        History().best("loss", mode="median")


def test_optimizer_state_restores_groups_and_step_count() -> None:
    parameter = tensor([1.0], requires_grad=True)
    optimizer = AdaGrad([parameter], lr=0.1, lr_decay=0.5)
    parameter.grad = tensor([1.0])
    optimizer.step()
    saved = optimizer.state_dict()

    fresh = tensor([1.0], requires_grad=True)
    restored = AdaGrad([fresh], lr=9.9, lr_decay=0.0)
    restored.load_state_dict(saved)
    assert restored._step_count == 1
    assert restored.param_groups[0]["lr"] == pytest.approx(0.1)
    assert restored.param_groups[0]["lr_decay"] == pytest.approx(0.5)

    with pytest.raises(ValueError):
        restored.load_state_dict({"kind": "adam", "param_groups": []})
    with pytest.raises(ValueError):
        Adam([parameter], betas=(1.0, 0.9))


def test_serialization_roundtrips_rnn_without_bias_and_validates_version(
    tmp_path: pathlib.Path,
) -> None:
    model = RNN(3, 4, bias=False)
    path = save_model(tmp_path / "rnn.ckpt", model)
    loaded = load_model(path)
    assert isinstance(loaded, RNN)
    assert loaded.bias is False
    assert len(list(loaded.parameters())) == len(list(model.parameters()))

    bad = json.loads(path.read_text(encoding="utf-8"))
    bad["format_version"] = "không-phải-số"
    path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(CheckpointError):
        load_model(path)

    with pytest.raises(CheckpointError):
        build_model({"kind": "Linear", "in_features": -1, "out_features": 2})


def test_quantization_preserves_non_float_state() -> None:
    state = {
        "weight": {"shape": [2], "dtype": "float32", "data": [1.0, -2.0]},
        "count": {"shape": [1], "dtype": "int64", "data": [7.0]},
    }
    quantized = quantize_state_dict(state)
    restored = dequantize_state_dict(quantized)
    assert restored["count"] == state["count"]
    assert set(restored) == set(state)


def test_registry_and_hpo_reject_unsafe_or_empty_inputs(tmp_path: pathlib.Path) -> None:
    model = Linear(2, 2)
    registry = ModelRegistry(tmp_path / "registry")
    with pytest.raises(ValueError):
        registry.register("../escape", model)
    with pytest.raises(ValueError):
        registry.register("safe", model, version="../escape")

    tracker = ExperimentTracker(tmp_path / "runs")
    with pytest.raises(ValueError):
        tracker.load_run("../escape")
    assert ExperimentTracker(tmp_path / "empty").best("loss") is None

    with pytest.raises(ValueError):
        HyperparameterSearch().run({"lr": []}, lambda params: 0.0)
    with pytest.raises(ValueError):
        HyperparameterSearch().run({}, lambda params: 0.0, max_trials=0)
    with pytest.raises(ValueError):
        VotingClassifier([KNeighborsClassifier()], weights=[0.0])


def test_inference_engine_rejects_empty_batch() -> None:
    model = Sequential(Linear(2, 2))
    engine = InferenceEngine(model)
    with pytest.raises(ValueError):
        engine.predict(tensor([]))
    with pytest.raises(ValueError):
        engine.warmup(ones(1, 2), iterations=0)


def test_gui_confirmation_dialog_failure_never_blocks_on_input(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Nếu Tk có mặt nhưng không mở được hộp thoại, phải trả mặc định thay vì input()."""
    import kyn.gui as gui

    def boom(*_args: object, **_kwargs: object) -> bool:
        raise RuntimeError("no display")

    fake = types.ModuleType("tkinter")
    fake.messagebox = types.SimpleNamespace(askyesno=boom)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "tkinter", fake)
    monkeypatch.setattr(gui, "_cho_phép_hộp_thoại", lambda: True)
    assert gui.HộpThoại.hỏi_đúng_sai("Xác nhận", "Tiếp tục?", mặc_định=True) is True
    assert "Không mở được hộp thoại" in capsys.readouterr().err
