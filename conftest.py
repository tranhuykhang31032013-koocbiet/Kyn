"""Cấu hình pytest gốc cho Kyn: bảo đảm gói `kyn` và `tests` luôn nạp được."""

import pathlib
import sys

ROOT_DIR = pathlib.Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
