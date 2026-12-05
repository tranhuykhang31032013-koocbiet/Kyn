# Chính sách bảo mật Kyn

## Phạm vi
- Bridge Python (`kyn/`, `kyn.ml/`): transpiler, runtime, Web IDE và ML.
- Lõi độc lập Node (`engine/`): lexer, parser, compiler, VM, LSP và artifact.
- Tooling: `scripts/`, `kyn_single.py`, `kyn_single_ml.pyz`, CI.

## Báo cáo lỗ hổng
- Kênh chính: GitHub Private Vulnerability Reporting của repo (`Security` → `Report a vulnerability`). Không mở public issue cho lỗ hổng chưa sửa.
- Email dự phòng: `tranhuykhang31032013@gmail.com` hoặc mở [Security Advisory](https://github.com/tranhuykhang31032013-koocbiet/Kyn/security/advisories/new).
- Khi báo cáo, vui lòng kèm:
  1. Phiên bản (`kyn.__version__` / `node engine/cli.mjs --version`),
  2. Mẫu tái hiện nhỏ nhất (file `.kyn` và lệnh chạy),
  3. Mức độ ảnh hưởng (RCE, path traversal, rò rỉ dữ liệu, DoS...),
  4. Gợi ý bản vá nếu có.

## Mô hình đe dọa & ranh giới bảo mật
- **Bridge `exec()` (`execute_kyn_source` / `repl`) không phải sandbox.** Chỉ `kyn.sandbox.execute_sandboxed` mới áp dụng kiểm tra AST fail-closed, allowlist module, chống `str.format` traversal, chống DoS số lớn và bảo vệ ReDoS theo `timeout_sec`.
- **Lõi Node VM + Capability Policy (`createSandbox(policy)`):** Áp dụng chính sách quyền chi li (`fs.read`/`fs.write` kèm `realpathSync`, `net.allowDomains` chống SSRF, `pyBridge.allowModules`) và giới hạn tài nguyên (`maxSteps`, `maxFrames`, `maxMemoryBytes` bao gồm cả `fs.read`/`đọc_tệp`, `maxWallTimeMs` kèm bảo vệ ReDoS & WASM fuel metering). Khi chạy mã không tin cậy đa người dùng (multi-tenant), vẫn khuyến nghị kết hợp thêm cô lập tiến trình/OS/container ở tầng hạ tầng.
- **Checksum `.kbc` và chữ ký cache `.pyc`:** `.kbc` dùng SHA-256 nguồn để phát hiện hỏng tệp; cache `.pyc` dùng HMAC-SHA256 với khóa riêng người dùng để xác thực trước khi `marshal.loads`.
- **Web IDE (`kyn ide`) chỉ lắng nghe `127.0.0.1`:** Mỗi phiên sinh token ngẫu nhiên (`secrets.token_urlsafe(32)`), kiểm tra `Host`, `Origin`, `X-Kyn-Token` và `Content-Type: application/json`; giới hạn body 1 MB (413).
- **Crypto thuần stdlib (`kyn/crypto.py`):** Dùng PBKDF2-HMAC-SHA256 (600.000 vòng) + Encrypt-then-MAC; không thay thế `cryptography`/libsodium cho hệ thống yêu cầu chứng nhận bảo mật.

## Hỗ trợ phiên bản
- Chỉ phiên bản mới nhất (`1.0.1001` / dòng `1.0.1001+`) nhận bản vá bảo mật.
