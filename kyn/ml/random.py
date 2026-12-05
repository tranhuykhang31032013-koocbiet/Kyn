"""Bộ sinh số ngẫu nhiên có kiểm soát cho Kyn ML.

Không dùng ``random`` toàn cục của Python để tránh ảnh hưởng chéo giữa các
module. Mọi thành phần (khởi tạo trọng số, shuffle, dropout) nhận một
``Generator`` hoặc dùng generator mặc định có thể đặt seed tường minh.
"""

from __future__ import annotations

import contextlib
import random as _random
from typing import Any, Iterator, MutableSequence, Sequence

__all__ = [
    "Generator",
    "default_generator",
    "manual_seed",
    "fork_rng",
    "get_rng_state",
    "set_rng_state",
]


class Generator:
    """Bọc ``random.Random`` với giao diện ổn định cho framework."""

    def __init__(self, seed: int | None = None) -> None:
        self.seed_value = seed
        self._rng = _random.Random(seed)

    def manual_seed(self, seed: int) -> "Generator":
        self.seed_value = int(seed)
        self._rng.seed(int(seed))
        return self

    def random(self) -> float:
        return self._rng.random()

    def uniform(self, low: float = 0.0, high: float = 1.0) -> float:
        return self._rng.uniform(low, high)

    def normal(self, mean: float = 0.0, std: float = 1.0) -> float:
        return self._rng.gauss(mean, std)

    def randint(self, low: int, high: int) -> int:
        return self._rng.randrange(low, high)

    def choice(self, values: Sequence[Any]) -> Any:
        return self._rng.choice(values)

    def shuffle(self, values: MutableSequence[Any]) -> None:
        self._rng.shuffle(values)

    def permutation(self, count: int) -> list[int]:
        result = list(range(count))
        self._rng.shuffle(result)
        return result

    def getstate(self) -> Any:
        return self._rng.getstate()

    def setstate(self, state: Any) -> None:
        self._rng.setstate(state)

    def __repr__(self) -> str:
        return f"Generator(seed={self.seed_value!r})"


_DEFAULT = Generator()


def default_generator() -> Generator:
    return _DEFAULT


def manual_seed(seed: int) -> Generator:
    return _DEFAULT.manual_seed(seed)


def get_rng_state() -> Any:
    return _DEFAULT.getstate()


def set_rng_state(state: Any) -> None:
    _DEFAULT.setstate(state)


@contextlib.contextmanager
def fork_rng() -> Iterator[Generator]:
    """Tạm thời tách trạng thái RNG mặc định và khôi phục sau khi thoát."""
    state = _DEFAULT.getstate()
    try:
        yield _DEFAULT
    finally:
        _DEFAULT.setstate(state)
