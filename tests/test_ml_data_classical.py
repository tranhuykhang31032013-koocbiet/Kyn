"""Kiểm thử xử lý dữ liệu và các thuật toán học máy cổ điển."""

from __future__ import annotations

import math

import pytest

from kyn.dataframe import KhungDữLiệu
from kyn.ml import (
    PCA,
    DataLoader,
    DecisionTreeClassifier,
    GaussianNB,
    KMeans,
    KNeighborsClassifier,
    KNeighborsRegressor,
    LabelEncoder,
    LinearRegression,
    LogisticRegression,
    MinMaxScaler,
    OneHotEncoder,
    Pipeline,
    RandomForestClassifier,
    SimpleImputer,
    StandardScaler,
    Tensor,
    TensorDataset,
    accuracy,
    random_split,
    tensor,
    to_tensor,
    train_test_split,
)


def test_tensor_dataset_loader_shuffle_and_drop_last() -> None:
    x = tensor([[float(i), float(i + 1)] for i in range(7)])
    y = tensor([i % 2 for i in range(7)], dtype="int64")
    dataset = TensorDataset(x, y)
    assert len(dataset) == 7
    loader = DataLoader(dataset, batch_size=3, shuffle=False)
    batches = list(loader)
    assert [len(batch[0]) for batch in batches] == [3, 3, 1]
    dropped = DataLoader(dataset, batch_size=3, shuffle=False, drop_last=True)
    assert len(list(dropped)) == 2


def test_train_test_split_and_random_split_are_reproducible() -> None:
    x = tensor([[float(i)] for i in range(10)])
    y = tensor(list(range(10)), dtype="int64")
    a = train_test_split(x, y, test_size=0.3, seed=4)
    b = train_test_split(x, y, test_size=0.3, seed=4)
    assert [v.tolist() for v in a] == [v.tolist() for v in b]
    assert len(a[0]) == 7 and len(a[1]) == 7
    assert len(a[2]) == 3 and len(a[3]) == 3
    parts = random_split(TensorDataset(x, y), [6, 4], generator=None)
    assert [len(part) for part in parts] == [6, 4]


def test_scalers_imputer_and_encoder_roundtrip_state() -> None:
    x = tensor([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
    scaler = StandardScaler().fit(x)
    z = scaler.transform(x)
    assert abs(z.mean(axis=0).sum().item()) < 1e-12
    assert scaler.inverse_transform(z).allclose(x)
    state = scaler.state_dict()
    restored = StandardScaler()
    restored.load_state_dict(state)
    assert restored.transform(x).allclose(z)

    mm = MinMaxScaler().fit(x)
    assert mm.transform(x).min(axis=0).tolist() == [0.0, 0.0]
    assert mm.transform(x).max(axis=0).tolist() == [1.0, 1.0]

    dirty = tensor([[1.0, math.nan], [math.nan, 2.0], [3.0, 4.0]])
    filled = SimpleImputer(strategy="mean").fit_transform(dirty)
    assert not filled.has_nan()

    labels = LabelEncoder().fit(["b", "a", "b", "c"])
    encoded = labels.transform(["a", "c", "b"])
    assert labels.inverse_transform(encoded) == ["a", "c", "b"]
    onehot = OneHotEncoder().fit([["a"], ["b"], ["a"]])
    matrix = onehot.transform([["a"], ["b"]])
    assert matrix.shape == (2, 2)
    assert matrix.sum(axis=1).tolist() == [1.0, 1.0]


def test_pipeline_fits_transformers_and_estimator() -> None:
    x = tensor([[1.0], [2.0], [3.0], [4.0]])
    y = tensor([1.0, 2.0, 3.0, 4.0])
    pipeline = Pipeline([("scale", StandardScaler()), ("model", LinearRegression())])
    pipeline.fit(x, y)
    predictions = tensor(pipeline.predict(x)).reshape(4)
    assert predictions.allclose(y, atol=1e-8)


def test_dataframe_to_tensor_integration() -> None:
    frame = KhungDữLiệu(
        {
            "x1": [1.0, 2.0, 3.0],
            "x2": [4.0, 5.0, 6.0],
            "nhãn": [0, 1, 0],
        }
    )
    data = to_tensor(frame)
    assert isinstance(data, Tensor)
    assert data.shape == (3, 3)
    assert data.tolist()[1] == [2.0, 5.0, 1.0]


def test_linear_regression_recovers_parameters() -> None:
    x = tensor([[float(i)] for i in range(20)])
    y = x * 2.5 + 1.25
    model = LinearRegression().fit(x, y)
    assert abs(model.coef_[0][0] - 2.5) < 1e-8
    assert abs(model.intercept_[0] - 1.25) < 1e-8
    assert model.score(x, y) > 0.999


def test_logistic_regression_binary_and_multiclass() -> None:
    x = tensor([[i, i + 0.5] for i in range(-10, 10)])
    y = tensor([0 if i < 0 else 1 for i in range(-10, 10)], dtype="int64")
    binary = LogisticRegression(learning_rate=0.1, max_iter=300).fit(x, y)
    assert accuracy(binary.predict(x), y) >= 0.95

    xm = tensor([[2.0, 0.0], [0.0, 2.0], [-2.0, -2.0]] * 8)
    ym = tensor([0, 1, 2] * 8, dtype="int64")
    multi = LogisticRegression(learning_rate=0.2, max_iter=400).fit(xm, ym)
    assert accuracy(multi.predict(xm), ym) >= 0.95


def test_knn_nb_tree_and_forest() -> None:
    x = tensor([[0.0], [0.2], [0.4], [1.8], [2.0], [2.2]])
    y = tensor([0, 0, 0, 1, 1, 1], dtype="int64")
    for model in (
        KNeighborsClassifier(n_neighbors=1),
        GaussianNB(),
        DecisionTreeClassifier(max_depth=3),
        RandomForestClassifier(n_estimators=15, random_state=9),
    ):
        model.fit(x, y)
        assert accuracy(model.predict(x), y) >= 0.9
    reg = KNeighborsRegressor(n_neighbors=1).fit(x, tensor([0.0, 0.2, 0.4, 1.8, 2.0, 2.2]))
    assert len(reg.predict(tensor([[0.1]]))) == 1


def test_kmeans_and_pca() -> None:
    x = tensor([[0.0, 0.0], [0.1, 0.0], [0.0, 0.1], [10.0, 10.0], [10.1, 10.0], [10.0, 10.1]])
    model = KMeans(n_clusters=2, random_state=2, n_init=3).fit(x)
    labels = model.predict(x)
    assert len(set(labels)) == 2
    assert model.inertia_ < 0.1

    pca = PCA(n_components=1).fit(x)
    projected = tensor(pca.transform(x))
    assert projected.shape == (6, 1)
    assert pca.explained_variance_ratio_[0] > 0.99
    assert tensor(pca.inverse_transform(projected)).allclose(x, atol=0.2)


def test_data_edge_cases_are_rejected_clearly() -> None:
    from kyn.ml import MinMaxScaler, ShapeError, TensorDataset

    with pytest.raises(ShapeError):
        TensorDataset(tensor(1.0))
    with pytest.raises(ValueError):
        random_split(TensorDataset(tensor([[1.0], [2.0]])), [1.5, 0.5])
    with pytest.raises(RuntimeError):
        StandardScaler().inverse_transform(tensor([[1.0]]))
    with pytest.raises(RuntimeError):
        MinMaxScaler().inverse_transform(tensor([[1.0]]))
    imputer = SimpleImputer(strategy="mean").fit(tensor([[1.0, 2.0], [3.0, 4.0]]))
    with pytest.raises(ValueError):
        imputer.transform(tensor([[1.0]]))


def test_empty_and_invalid_data_are_rejected() -> None:
    with pytest.raises(ValueError):
        LinearRegression().fit(tensor([]), tensor([]))
    with pytest.raises(ValueError):
        KMeans(n_clusters=0)
    with pytest.raises(ValueError):
        StandardScaler().fit(tensor([]))
    with pytest.raises(ValueError):
        PCA(n_components=4).fit(tensor([[1.0, 2.0], [3.0, 4.0]]))


def test_classical_models_validate_features_and_fitted_state() -> None:
    x = tensor([[0.0], [0.2], [1.8], [2.0]])
    y = tensor([0, 0, 1, 1], dtype="int64")
    for model in (
        LogisticRegression(learning_rate=0.1, max_iter=100),
        KNeighborsClassifier(n_neighbors=1),
        GaussianNB(),
        DecisionTreeClassifier(max_depth=2),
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


def test_logistic_l2_regularizes_even_without_intercept() -> None:
    x = tensor([[10.0], [20.0]])
    y = tensor([0, 1], dtype="int64")
    plain = LogisticRegression(
        learning_rate=0.01, max_iter=1000, l2=0.0, fit_intercept=False, tol=1e-12
    ).fit(x, y)
    regularized = LogisticRegression(
        learning_rate=0.01, max_iter=1000, l2=10.0, fit_intercept=False, tol=1e-12
    ).fit(x, y)
    assert abs(regularized.coef_[0][0]) < abs(plain.coef_[0][0])


def test_logistic_divergence_is_reported_not_returned_as_nan() -> None:
    x = tensor([[10.0], [20.0]])
    y = tensor([0, 1], dtype="int64")
    with pytest.raises(RuntimeError, match="phân kỳ"):
        LogisticRegression(
            learning_rate=0.1, max_iter=2000, l2=100.0, fit_intercept=False, tol=1e-12
        ).fit(x, y)
