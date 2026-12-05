#!/usr/bin/env python3
"""Benchmark tái lập cho Tensor/MLP cũ và framework ``kyn.ml`` mới.

Chạy: python scripts/bench_ml.py [--json]
Số liệu là thời gian đo thật trên máy hiện tại; không phải cam kết tăng tốc.
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kyn.ai import MạngNơRon  # noqa: E402
from kyn.ml import (  # noqa: E402
    SGD,
    Activation,
    Linear,
    Sequential,
    TensorDataset,
    Trainer,
    get_backend,
    manual_seed,
    mse_loss,
    set_default_backend,
    tensor,
)
from kyn.tensor import MaTrận, MảngSố, softmax  # noqa: E402


def measure(function, repeats: int = 5) -> dict[str, float]:
    function()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        samples.append((time.perf_counter() - start) * 1000.0)
    return {"median_ms": statistics.median(samples), "min_ms": min(samples)}


XOR = [
    ([0.0, 0.0], [0.0]),
    ([0.0, 1.0], [1.0]),
    ([1.0, 0.0], [1.0]),
    ([1.0, 1.0], [0.0]),
]


def legacy_xor(epochs: int) -> float:
    model = MạngNơRon([2, 8, 1], kích_hoạt_các_lớp=["tanh", "sigmoid"], hạt_giống=7)
    start = time.perf_counter()
    model.huấn_luyện(XOR, số_kỷ_nguyên=epochs, tốc_độ_học=0.1, động_lượng=0.9)
    return (time.perf_counter() - start) * 1000.0


def modern_xor(epochs: int) -> float:
    manual_seed(7)
    model = Sequential(
        Linear(2, 8),
        Activation("tanh"),
        Linear(8, 1),
        Activation("sigmoid"),
    )
    optimizer = SGD(model.parameters(), lr=0.1, momentum=0.9)
    x = tensor([row[0] for row in XOR])
    y = tensor([row[1] for row in XOR])
    trainer = Trainer(model, optimizer, mse_loss, verbose=False, seed=7)
    start = time.perf_counter()
    trainer.fit(TensorDataset(x, y), epochs=epochs, batch_size=4, shuffle=False)
    return (time.perf_counter() - start) * 1000.0


def _requested_backend() -> str | None:
    if "--backend" in sys.argv:
        index = sys.argv.index("--backend")
        if index + 1 >= len(sys.argv):
            raise SystemExit("--backend cần tên backend, ví dụ: --backend numpy")
        return sys.argv[index + 1]
    return None


def main() -> None:
    requested = _requested_backend()
    if requested:
        set_default_backend(requested)
    size = 48
    legacy_left = MaTrận([[float((i + j) % 7) for j in range(size)] for i in range(size)])
    legacy_right = MaTrận([[float((i * j) % 5) for j in range(size)] for i in range(size)])
    modern_left = tensor(legacy_left.to_list())
    modern_right = tensor(legacy_right.to_list())

    vector = MảngSố([float(i % 17) for i in range(256)])
    modern_vector = tensor(vector.to_list())

    big = tensor([[float((i * 31 + j) % 101) for j in range(128)] for i in range(256)])
    weight = tensor([[float((i + j) % 13) / 13.0 for j in range(128)] for i in range(128)])
    autograd_model = Sequential(Linear(128, 64), Activation("relu"), Linear(64, 8))

    def autograd_step() -> None:
        autograd_model.zero_grad()
        loss = autograd_model(big).pow(2).mean()
        loss.backward()

    result = {
        "host": sys.version,
        "platform": sys.platform,
        "backend": get_backend().name,
        "matmul_48x48_legacy": measure(lambda: legacy_left @ legacy_right),
        "matmul_48x48_tensor": measure(lambda: modern_left @ modern_right),
        "softmax_256_legacy": measure(lambda: softmax(vector)),
        "softmax_256_tensor": measure(lambda: modern_vector.softmax()),
        "batch_matmul_256x128x128": measure(lambda: big @ weight),
        "autograd_mlp_forward_backward": measure(autograd_step),
        "xor_legacy_500_epochs": measure(lambda: legacy_xor(500), repeats=3),
        "xor_tensor_500_epochs": measure(lambda: modern_xor(500), repeats=3),
    }
    if "--json" in sys.argv:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        for key, value in result.items():
            if isinstance(value, dict):
                print(f"{key:34s} median={value['median_ms']:9.3f} ms  min={value['min_ms']:9.3f} ms")
            else:
                print(f"{key:34s} {value}")


if __name__ == "__main__":
    main()
