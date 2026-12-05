# -*- coding: utf-8 -*-
"""Nguồn phiên bản thống nhất cho toàn bộ hệ sinh thái Kyn.

Mọi nơi (``kyn/__init__.py``, ``KynTranspiler.VERSION``,
``pyproject.toml`` / ``package.json`` / ``engine/protocol.mjs``) đều đồng bộ
từ phiên bản sản phẩm duy nhất này.
"""

from __future__ import annotations

BRIDGE_VERSION = "1.0.1001"
ML_VERSION = "1.0.1001"
ENGINE_VERSION = "1.0.1001"
__version__ = BRIDGE_VERSION

__all__ = ["__version__", "BRIDGE_VERSION", "ML_VERSION", "ENGINE_VERSION"]
