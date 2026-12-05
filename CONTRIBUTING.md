# Đóng góp cho Kyn

## Workflow
1. Fork + tạo branch `feat/<mô-tả>` hoặc `fix/<mô-tả>`.
2. Sửa nhỏ, có test kèm theo. Mọt hàm ≤60 dòng (theo `kyn/transpiler.py`).
3. Chạy kiểm thử trước khi push:
   ```sh
   npm run lint
   npm test
   ruff check .
   python -m pytest -q
   python scripts/build_single.py --check
   python scripts/build_single_ml.py --check
   node engine/cli.mjs bench --json
   ```
4. Mọi thay đổi hành vi phải ghi vào `CHANGELOG.md` (Keep a Changelog).
   Phiên bản nằm ở **single source of truth** `kyn/_version.py` (đồng bộ
   `pyproject.toml`, `package.json`, `engine/protocol.mjs`).

## Style
- Python: UTF-8, `ruff` (line-length 120, `E,F,W,I`); docstring tiếng Việt, type hints.
- Mọi tệp text dùng **xuống dòng LF** (xem `.gitattributes`); chỉ `*.cmd` dùng CRLF.
- Mã mới chạy được trên Python 3.10+ (CI 3.10–3.14) và Windows/Linux/macOS;
  không dùng API 3.11+ nếu không có fallback.
- JS (engine): ESM Node 24+, 2-space, không dependency ngoài stdlib.
- Messages lỗi cho user dùng tiếng Việt, giữ code/test/artifact tiếng Anh.

## Test
- Bridge: `tests/test_*.py` (pytest). Lõi: `engine/tests/*.test.mjs` (`node --test`).
- Đừng pin cứng version cũ trong test mới; so với `kyn.__version__` /
  `kyn._version.BRIDGE_VERSION` để tránh drift.
- Mọi tính năng mới cần 1 test pass (`python -m kyn` hoặc `node engine/cli.mjs`)
  và 1 test fail (lỗi/edge case) nếu là validator.

## Review
- PR nhỏ (<400 dòng thay đổi net) dễ review; PR lớn tách thành stack.
- Không commit `__pycache__/`, `.kyn_cache/`, secrets (`.env`, `*.pem`...).
- `kyn_single.py`/`kyn_single_ml.pyz` là artifact sinh ra — chạy builder để
  regenerate, đừng sửa tay.

## Giấy phép
- Mọi đóng góp cho Kyn được phát hành theo giấy phép **MPL-2.0** (xem `LICENSE`).
