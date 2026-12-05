"""
Kyn ML — framework học máy của Kyn (phiên bản 1.0.0).

Kiến trúc
---------
- ``tensor``      : Tensor đa chiều, broadcasting, view, Autograd thật.
- ``nn``          : Module/Sequential và các lớp Dense, Conv, RNN, LSTM, GRU,
                    BatchNorm, Dropout, Embedding, Attention.
- ``losses``      : MSE/MAE/Huber/BCE/CE/CE-logits/Hinge/KL với reduction.
- ``optim``       : SGD, Momentum, Nesterov, AdaGrad, RMSprop, Adam, AdamW,
                    clipping và LR scheduler.
- ``data``        : Dataset, DataLoader, split, scaler, imputer, pipeline.
- ``trainer``     : Trainer với validation, early stopping, checkpoint, callback.
- ``classical``   : Linear/Logistic, KNN, Naive Bayes, Decision Tree, Random
                    Forest, K-Means, PCA.
- ``serialization``: checkpoint JSON có version, SHA-256, atomic save.
- ``advanced``    : registry, experiment tracking, HPO, ensemble, quantization,
                    pruning, distillation, inference engine.
- ``llm``         : adapter LLM riêng biệt (mock/OpenAI-compatible).
- ``backend``     : backend Python thuần + plugin NumPy tùy chọn.

Không có GPU backend trong phiên bản này; không có tuyên bố tăng tốc chưa đo.
"""

from __future__ import annotations

import sys as _sys

from .._version import ML_VERSION as __version__  # single source of truth
from . import (
    activations,
    advanced,
    backend,
    classical,
    data,
    llm,
    losses,
    metrics,
    nn,
    optim,
    random,
    serialization,
    trainer,
)
from .activations import (
    ACTIVATIONS,
    elu,
    gelu,
    get_activation,
    leaky_relu,
    linear,
    prelu,
    relu,
    sigmoid,
    silu,
    swish,
    tanh,
)
from .advanced import (
    AveragingRegressor,
    ExperimentTracker,
    HyperparameterSearch,
    InferenceEngine,
    ModelRegistry,
    VotingClassifier,
    VotingRegressor,
    dequantize_state_dict,
    dequantize_tensor,
    distill,
    export_model,
    import_model,
    prune_model,
    pruning_report,
    quantization_report,
    quantize_state_dict,
    quantize_tensor,
)
from .backend import (
    Backend,
    PurePythonBackend,
    available_backends,
    backend_capabilities,
    get_backend,
    set_default_backend,
)
from .classical import (
    PCA,
    BaseEstimator,
    DecisionTreeClassifier,
    GaussianNB,
    KMeans,
    KNeighborsClassifier,
    KNeighborsRegressor,
    LinearRegression,
    LogisticRegression,
    RandomForestClassifier,
)
from .data import (
    DataLoader,
    Dataset,
    LabelEncoder,
    MinMaxScaler,
    OneHotEncoder,
    Pipeline,
    SimpleImputer,
    StandardScaler,
    Subset,
    TensorDataset,
    from_tensor,
    normalize,
    random_split,
    standardize,
    to_tensor,
    train_test_split,
)
from .gradcheck import GradientCheckError, numerical_gradient
from .llm import (
    LLMClient,
    LLMConfig,
    LLMError,
    MockProvider,
    OpenAICompatibleProvider,
    Provider,
    create_provider,
)
from .losses import (
    BCELoss,
    BCEWithLogitsLoss,
    CrossEntropyLoss,
    HingeLoss,
    HuberLoss,
    KLDivLoss,
    MAELoss,
    MSELoss,
    NLLLoss,
    binary_cross_entropy,
    binary_cross_entropy_with_logits,
    categorical_cross_entropy,
    cross_entropy,
    get_loss,
    hinge_loss,
    huber_loss,
    kl_divergence,
    mae_loss,
    mse_loss,
    negative_log_likelihood,
)
from .metrics import (
    accuracy,
    binary_accuracy,
    confusion_matrix,
    f1_score,
    mae,
    mse,
    precision,
    precision_recall_f1,
    r2_score,
    recall,
    rmse,
    roc_auc,
    top_k_accuracy,
)
from .nn import (
    GRU,
    LSTM,
    RNN,
    Activation,
    AvgPool2d,
    BatchNorm1d,
    BatchNorm2d,
    Conv1d,
    Conv2d,
    Dense,
    Dropout,
    Embedding,
    Flatten,
    GRUCell,
    Identity,
    Linear,
    LSTMCell,
    MaxPool2d,
    Module,
    ModuleList,
    MultiheadAttention,
    RNNCell,
    ScaledDotProductAttention,
    Sequential,
    calculate_gain,
    kaiming_normal_,
    kaiming_uniform_,
    normal_,
    ones_,
    uniform_,
    xavier_normal_,
    xavier_uniform_,
    zeros_,
)
from .optim import (
    OPTIMIZERS,
    SGD,
    AdaGrad,
    Adam,
    AdamW,
    CosineAnnealingLR,
    ExponentialLR,
    LambdaLR,
    LinearLR,
    LRScheduler,
    Optimizer,
    ReduceLROnPlateau,
    RMSprop,
    StepLR,
    build_optimizer,
    clip_grad_norm_,
    clip_grad_value_,
)
from .random import Generator, fork_rng, get_rng_state, manual_seed, set_rng_state
from .serialization import (
    CHECKPOINT_FORMAT,
    CHECKPOINT_VERSION,
    CheckpointError,
    build_model,
    checkpoint_info,
    load_checkpoint,
    load_model,
    migrate_legacy_model,
    model_spec,
    save_checkpoint,
    save_model,
)
from .tensor import (
    DTYPES,
    ShapeError,
    Tensor,
    arange,
    broadcast_shapes,
    cat,
    concatenate,
    enable_grad,
    eye,
    full,
    gather_rows,
    is_grad_enabled,
    linspace,
    log_softmax,
    logsumexp,
    matmul,
    no_grad,
    one_hot,
    ones,
    rand,
    randint,
    randn,
    set_grad_enabled,
    softmax,
    stack,
    where,
    zeros,
)
from .trainer import Callback, EarlyStopping, History, LRSchedulerCallback, ModelCheckpoint, Trainer, seed_everything

# Bí danh tiếng Việt cho các thành phần cốt lõi.
MạngTuầnTự = Sequential
LớpTuyếnTính = Linear
LớpTíchChập2D = Conv2d
LớpTíchChập1D = Conv1d
LớpChuẩnHóaTheoLô1D = BatchNorm1d
LớpChuẩnHóaTheoLô2D = BatchNorm2d
LớpBỏNgẫuNhiên = Dropout
LớpNhúng = Embedding
BộDữLiệuTensor = TensorDataset
BộTảiDữLiệu = DataLoader
BộHuấnLuyện = Trainer
BộTốiƯuAdam = Adam
BộTốiƯuAdamW = AdamW
BộTốiƯuSGD = SGD
HồiQuyTuyếnTính = LinearRegression
HồiQuyLogistic = LogisticRegression
CâyQuyếtĐịnh = DecisionTreeClassifier
RừngNgẫuNhiên = RandomForestClassifier
PhânCụmKMeans = KMeans

__all__ = [
    "__version__",
    # submodules (re-export để `kyn.ml.<mod>` và `from kyn.ml import <mod>` hoạt động)
    "activations", "advanced", "backend", "classical", "data", "llm",
    "losses", "metrics", "nn", "optim", "random", "serialization", "trainer",
    # tensor
    "Tensor", "tensor", "zeros", "ones", "full", "arange", "linspace", "eye",
    "rand", "randn", "randint", "matmul", "concatenate", "cat", "stack",
    "where", "gather_rows", "one_hot", "softmax", "log_softmax", "logsumexp",
    "broadcast_shapes", "no_grad", "enable_grad", "is_grad_enabled",
    "set_grad_enabled", "ShapeError", "DTYPES",
    # nn
    "Module", "Sequential", "ModuleList", "Linear", "Identity", "Activation",
    "Flatten", "Dropout", "BatchNorm1d", "BatchNorm2d", "Embedding",
    "Conv1d", "Conv2d", "MaxPool2d", "AvgPool2d", "RNNCell", "LSTMCell",
    "GRUCell", "RNN", "LSTM", "GRU", "ScaledDotProductAttention",
    "MultiheadAttention",
    # init
    "xavier_uniform_", "xavier_normal_", "kaiming_uniform_",
    "kaiming_normal_", "uniform_", "normal_", "zeros_", "ones_",
    "calculate_gain",
    # activations
    "linear", "sigmoid", "relu", "leaky_relu", "prelu", "elu", "gelu",
    "silu", "swish", "tanh", "get_activation", "ACTIVATIONS",
    # losses
    "mse_loss", "mae_loss", "huber_loss", "binary_cross_entropy",
    "binary_cross_entropy_with_logits", "categorical_cross_entropy",
    "cross_entropy", "negative_log_likelihood", "hinge_loss",
    "kl_divergence", "MSELoss", "MAELoss", "HuberLoss", "BCELoss",
    "BCEWithLogitsLoss", "CrossEntropyLoss", "NLLLoss", "HingeLoss",
    "KLDivLoss", "get_loss",
    # optim
    "Optimizer", "SGD", "AdaGrad", "RMSprop", "Adam", "AdamW",
    "build_optimizer", "clip_grad_norm_", "clip_grad_value_",
    "LRScheduler", "StepLR", "ExponentialLR", "CosineAnnealingLR",
    "LinearLR", "LambdaLR", "ReduceLROnPlateau", "OPTIMIZERS",
    # data
    "Dataset", "TensorDataset", "Subset", "DataLoader", "random_split",
    "train_test_split", "StandardScaler", "MinMaxScaler", "SimpleImputer",
    "OneHotEncoder", "LabelEncoder", "Pipeline", "to_tensor", "from_tensor",
    "normalize", "standardize",
    # trainer
    "Trainer", "History", "Callback", "EarlyStopping", "ModelCheckpoint",
    "LRSchedulerCallback", "seed_everything",
    # classical
    "BaseEstimator", "LinearRegression", "LogisticRegression",
    "KNeighborsClassifier", "KNeighborsRegressor", "GaussianNB",
    "DecisionTreeClassifier", "RandomForestClassifier", "KMeans", "PCA",
    # metrics
    "accuracy", "binary_accuracy", "confusion_matrix", "precision_recall_f1",
    "precision", "recall", "f1_score", "top_k_accuracy", "mse", "mae",
    "rmse", "r2_score", "roc_auc",
    # serialization
    "CHECKPOINT_FORMAT", "CHECKPOINT_VERSION", "CheckpointError",
    "save_checkpoint", "load_checkpoint", "save_model", "load_model",
    "model_spec", "build_model", "checkpoint_info", "migrate_legacy_model",
    # advanced
    "ModelRegistry", "ExperimentTracker", "HyperparameterSearch",
    "VotingClassifier", "VotingRegressor", "AveragingRegressor",
    "quantize_tensor", "dequantize_tensor", "quantize_state_dict",
    "dequantize_state_dict", "quantization_report", "prune_model",
    "pruning_report", "distill", "InferenceEngine", "export_model",
    "import_model",
    # backend / random / gradcheck
    "Backend", "PurePythonBackend", "available_backends", "get_backend",
    "set_default_backend", "backend_capabilities", "Generator",
    "manual_seed", "fork_rng", "get_rng_state", "set_rng_state",
    "gradcheck", "numerical_gradient", "GradientCheckError",
    # llm
    "LLMConfig", "LLMError", "Provider", "OpenAICompatibleProvider",
    "MockProvider", "LLMClient", "create_provider",
    # Vietnamese aliases
    "MạngTuầnTự", "LớpTuyếnTính", "Dense", "LớpTíchChập2D", "LớpTíchChập1D",
    "LớpChuẩnHóaTheoLô1D", "LớpChuẩnHóaTheoLô2D", "LớpBỏNgẫuNhiên",
    "LớpNhúng", "BộDữLiệuTensor", "BộTảiDữLiệu", "BộHuấnLuyện",
    "BộTốiƯuAdam", "BộTốiƯuAdamW", "BộTốiƯuSGD", "HồiQuyTuyếnTính",
    "HồiQuyLogistic", "CâyQuyếtĐịnh", "RừngNgẫuNhiên", "PhânCụmKMeans",
]


# ``tensor`` và ``gradcheck`` là module có thể gọi được: giữ tương thích
# ``tensor(...)``/``gradcheck(...)`` đồng thời không che khuất module con.
tensor = _sys.modules[f"{__name__}.tensor"]
gradcheck = _sys.modules[f"{__name__}.gradcheck"]
