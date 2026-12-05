<p align="center">
  <img src="./assets/kyn-icon.png" alt="Kyn" width="96" />
</p>

# Kyn

> **Zero-Docker Python-Ergonomic Sandbox Runtime cho AI Agent & Edge Plugin — chạy thuần trên Node.js, Trình duyệt và WebAssembly với Capability Policy, `@wasm` Hybrid JIT, Execution Trace và ngân sách tài nguyên tất định.**

[![Kyn CI](https://github.com/tranhuykhang31032013-koocbiet/Kyn/actions/workflows/ci.yml/badge.svg)](https://github.com/tranhuykhang31032013-koocbiet/Kyn/actions/workflows/ci.yml)
[![CodeQL](https://github.com/tranhuykhang31032013-koocbiet/Kyn/actions/workflows/codeql.yml/badge.svg)](https://github.com/tranhuykhang31032013-koocbiet/Kyn/actions/workflows/codeql.yml)
[![Deploy Kyn Playground](https://github.com/tranhuykhang31032013-koocbiet/Kyn/actions/workflows/pages.yml/badge.svg)](https://github.com/tranhuykhang31032013-koocbiet/Kyn/actions/workflows/pages.yml)
[![npm version](https://img.shields.io/npm/v/kyn-engine.svg)](https://www.npmjs.com/package/kyn-engine)
[![Version](https://img.shields.io/badge/version-v1.1.1-blue.svg)](https://github.com/tranhuykhang31032013-koocbiet/Kyn/releases/tag/v1.1.1)
[![License: MPL 2.0](https://img.shields.io/badge/License-MPL_2.0-brightgreen.svg)](./LICENSE)

**Live Playground (ESM + WASM, không cần cài đặt):** [https://tranhuykhang31032013-koocbiet.github.io/Kyn/playground/](https://tranhuykhang31032013-koocbiet.github.io/Kyn/playground/)  
**Tài liệu:** [Đặc tả ngôn ngữ](./docs/SPEC.md) · [Hướng dẫn nhúng](./docs/EMBEDDING.md) · [FAQ](./docs/FAQ.md) · [Bảo mật](./SECURITY.md) · [Đóng góp](./CONTRIBUTING.md) · [English](./README.md)

---

## Kiến trúc hệ thống

Kyn tách biệt rõ ràng giữa lõi thực thi độc lập và module mở rộng AI/Python tùy chọn:

1. **Lõi Thực Thi Độc Lập (`engine/`, `kyn-engine`) — Không cần Python:**
   - **Lexer, Parser & Bytecode Compiler:** Hỗ trợ cú pháp tiếng Việt & tiếng Anh (chuẩn hóa Unicode NFC/NFD), số nguyên lớn `BigInt`, số thực `f64`, closure, generator, `async`/`await`, `match`/`case`, toán tử pipeline (`|>`), `defer`.
   - **Stack VM gia cố an toàn (`engine/vm.mjs`):** Giới hạn bước thực thi (`--max-steps`), giới hạn khung gọi (`--max-frames`), chống OOM (`--max-memory`, lỗi `E_MEMORY_LIMIT`), chế độ `--sandbox` và định dạng bytecode `.kbc`.
   - **Trình tối ưu Bytecode (`engine/optimizer.mjs`):** Gấp hằng số, loại bỏ mã chết, tối ưu Peephole (`CONST+POP`, `STORE+LOAD`, rút gọn chuỗi nhảy `JUMP`).
   - **Trình biên dịch WebAssembly (`engine/wasm_emitter.mjs`):** Xuất trực tiếp nhị phân `.wasm` thuần JS hỗ trợ `i32`, `f64`, chuỗi UTF-8 trong Linear Memory và hàm in `in(...)` / `print(...)`.
   - **Language Server (`engine/lsp.mjs`):** Hỗ trợ chẩn đoán lỗi, gợi ý code, hover, Go-to-Definition, tìm tham chiếu và Semantic Tokens.
   - **Browser Playground (`playground/`):** Chạy cả ESM VM và WebAssembly trực tiếp trên trình duyệt.

2. **Module Mở Rộng Tùy Chọn (`kyn/`, `kyn-lang` — Optional Python & AI Bridge):**
   - Cung cấp cầu nối Python 3.10+, dịch mã nguồn hai chiều `vi` ↔ `en` (`kyn translate <tệp.kyn> --from vi --to en`), linter, formatter và bộ thư viện học máy `kyn.ml` / `KhungDữLiệu`.

---

## Bắt đầu nhanh

```bash
# Chạy tệp .kyn bằng lõi độc lập hoặc lệnh tắt `ky` (Node.js >= 18)
node engine/cli.mjs demo_samples/demo_independent_engine.kyn
ky s -W --mem 64m --steps 5m --time 500ms demo_samples/demo_independent_engine.kyn

# Biên dịch sang bytecode .kbc hoặc WebAssembly .wasm
node engine/cli.mjs compile demo_samples/demo_modern_syntax.kyn -o app.kbc
node engine/cli.mjs build demo_samples/demo_independent_engine.kyn --target wasm -o app.wasm

# Dùng Bridge Python & AI (tùy chọn)
pip install -e .
kyn demo_samples/demo_ai_neural_net.kyn
kyn translate demo_samples/demo_modern_syntax.kyn --from vi --to en
```

---

## Kiểm thử

```bash
npm run lint
npm test
ruff check .
python -m pytest -q
python scripts/build_single.py --check
python scripts/build_single_ml.py --check
```

## Zero-Docker Sandbox Runtime cho AI Agent & Edge Plugins

- **`createSandbox(policy)` (`engine/index.mjs`, CLI `--policy policy.json`):** Phân quyền chi li `fs` (`read`/`write` chống path traversal & symlink escape), `net` (`allowDomains`, `maxRequests`, `timeoutMs`), `pyBridge` (`allowModules`), và `limits` (`maxSteps`, `maxFrames`, `maxMemoryBytes`, `maxWallTimeMs`).
- **Hybrid VM ↔ WASM (`@wasm`, `wasmOffload: true`, `--wasm-jit`):** Tự động offload hàm thuần số sang WebAssembly và fallback mượt về Stack VM khi gặp kiểu phức tạp.
- **Execution Trace & Telemetry (`trace: true`, `traceLimit`, `getStats()`, `getTrace()`):** Ghi dấu thực thi bằng ring buffer chống tràn RAM và theo dõi `steps`, `memoryBytes`, `wasmHits`, `wallTimeMs`.

---

## Benchmark thực tế

Đo bằng `node scripts/bench/run_bench.mjs --json` trên **Node.js v18.20.4 (`linux x64`)** và **Python 3.11.2** (trung vị 7 lần chạy sau 3 lần warmup):

| Tác vụ | Kyn WASM (`kyn wasm`) | Kyn Hybrid (`@wasm`) | Node.js V8 (JS) | Python 3.11 | Kyn Stack VM | RSS / Heap |
|---|---:|---:|---:|---:|---:|---:|
| `fib(25)` đệ quy | **`0.558 ms`** | **`4.542 ms`** | `0.759 ms` | `8.72 ms` | `269.54 ms` (`5,462,673` bước) | `78.2 MB` / `6.3 MB` |
| `sum(range(900_000))` vòng lặp | **`0.306 ms`** | **`1.304 ms`** | `0.607 ms` | `21.58 ms` | `498.93 ms` (`9,000,017` bước) | `80.2 MB` / `13.1 MB` |
