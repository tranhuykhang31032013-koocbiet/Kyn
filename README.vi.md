<p align="center">
  <img src="./assets/kyn-icon.png" alt="Kyn" width="96" />
</p>

# Kyn

> **Process-as-a-Value: Zero-Replay Portable Continuation VM (`.ksnap`)** — Đóng băng (`freeze`), nhân nhánh (`fork`), và khôi phục (`resume`) tiến trình Kyn đang chạy dở giữa các process hoặc VM hoàn toàn mới mà không bao giờ chạy lại từ đầu.

[![Kyn CI](https://github.com/tranhuykhang31032013-koocbiet/Kyn/actions/workflows/ci.yml/badge.svg)](https://github.com/tranhuykhang31032013-koocbiet/Kyn/actions/workflows/ci.yml)
[![CodeQL](https://github.com/tranhuykhang31032013-koocbiet/Kyn/actions/workflows/codeql.yml/badge.svg)](https://github.com/tranhuykhang31032013-koocbiet/Kyn/actions/workflows/codeql.yml)
[![Deploy Kyn Playground](https://github.com/tranhuykhang31032013-koocbiet/Kyn/actions/workflows/pages.yml/badge.svg)](https://github.com/tranhuykhang31032013-koocbiet/Kyn/actions/workflows/pages.yml)
[![npm version](https://img.shields.io/npm/v/kyn-engine.svg)](https://www.npmjs.com/package/kyn-engine)
[![Version](https://img.shields.io/badge/version-v1.1.7-blue.svg)](https://github.com/tranhuykhang31032013-koocbiet/Kyn/releases/tag/v1.1.7)
[![License: MPL 2.0](https://img.shields.io/badge/License-MPL_2.0-brightgreen.svg)](./LICENSE)

**Live Playground (2 Ngăn Zero-Replay + Fork A/B):** [https://tranhuykhang31032013-koocbiet.github.io/Kyn/playground/](https://tranhuykhang31032013-koocbiet.github.io/Kyn/playground/)  
**Tài liệu:** [Đặc tả ngôn ngữ](./docs/SPEC.md) · [Hướng dẫn nhúng](./docs/EMBEDDING.md) · [FAQ](./docs/FAQ.md) · [Bảo mật](./SECURITY.md) · [Đóng góp](./CONTRIBUTING.md) · [English](./README.md)

---

## Tại sao cần Kyn?

Phần lớn runtime sandbox xem phiên thực thi là tạm bợ: khi một luồng AI Agent cần tạm dừng chờ con người phê duyệt (`human-in-the-loop`), chạm giới hạn bước (`--max-steps`), hoặc tách nhánh suy luận song song, bạn buộc phải giữ container OS chiếm RAM hoặc chạy lại từ bước 0.

Kyn giải quyết tận gốc ở tầng kiến trúc máy ảo:
- **Explicit Frame Stack & Trampoline Loop (`engine/vm.mjs`):** Loại bỏ hoàn toàn đệ quy V8 call-stack qua các lời gọi hàm Kyn, `try/except/finally`, `with`, `defer`, và hàm bậc cao (`map`, `filter`, `reduce`, `sorted`).
- **Định dạng Continuation Di động `.ksnap` (`engine/snapshot.mjs`):**
  - `vm.suspend(value)` / `vm.freeze({ includeChunks = false })` đóng băng toàn bộ trạng thái sống (khung gọi, `ip`, operand stack, lexical closure, chuỗi `defer`, iterator, đồ thị heap có vòng lặp) qua **Arena ID**.
  - Bản **Slim `.ksnap`** (`includeChunks: false`) chỉ nặng **~4.3 KB** (4,320 bytes so với 105,774 bytes bản tự chứa đầy đủ).
  - `snapshot.fork()` nhân bản tiến trình sống thành nhiều nhánh song song độc lập hoàn toàn.
  - `vm.resume(snapshot, resumeValue, { chunk })` khôi phục cây frame trên VM mới và chạy tiếp đúng từ lệnh kế tiếp.
- **SHA-256 Bytecode Hash Guard:** Mọi header `.ksnap` nhúng `bytecodeHash` SHA-256 của `.kbc` và từ chối replay sai phiên bản bằng lỗi `E_SNAPSHOT_MISMATCH`.
- **Co-operative Auto-Preemption (`--preempt` / `--max-steps`):** Chia lát tính toán dài theo ngân sách bước tất định, xuất checkpoint `.ksnap` sạch giữa các lát.
- **Tăng tốc hàm lá `@kernel` / `@wasm`:** Biên dịch tùy chọn sang WebAssembly cho hàm lá thuần số (không `await`, không cấp phát heap động, không `suspend`).

---

## Bắt đầu nhanh

```bash
# Kiểm tra cú pháp & chạy toàn bộ test suite (Node.js >= 18)
npm run lint
npm test

# Chạy kịch bản với ngắt lát --preempt và xuất .ksnap
node engine/cli.mjs --preempt --max-steps 500 --freeze checkpoint.ksnap script.kyn

# Khôi phục từ .ksnap với giá trị truyền vào
node engine/cli.mjs resume checkpoint.ksnap --resume-val 42
```

## Giấy phép

MPL-2.0 (xem [LICENSE](./LICENSE)).
