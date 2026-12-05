# Kyn Frequently Asked Questions (FAQ)

## 1. What is the difference between `kyn-engine` and `kyn-lang`?
- **`kyn-engine` (npm / Node.js >= 18):** The zero-dependency standalone runtime written in pure ESM JavaScript. It includes the lexer, parser, compiler, Stack VM, `@wasm` JIT offload, WebAssembly `.wasm` emitter, capability sandbox (`createSandbox`), and Language Server (`engine/lsp.mjs`). No Python installation is required.
- **`kyn-lang` (PyPI / Python 3.10–3.14):** Optional Python & AI Bridge providing bidirectional `vi` ↔ `en` source translation, linter/formatter, `kyn.ml` / `KhungDữLiệu`, and Python interop.

## 2. How do I use the short `ky` CLI & readable resource units?
When installed via `npm install -g kyn-engine` or `pip install kyn-lang`, both `kyn` and `ky` are available:
- **Short subcommands:** `r` (`run`), `s` (`sandbox`), `sb` (`sandbox`), `w` (`wasm`), `c` (`compile`), `f` (`format`/`fmt`), `l` (`lint`), `t` (`translate`), `d` (`doctor`), `b` (`bench`), `i` (`init`), `v` (`version`), `h` (`help`).
- **Short flags:** `-s` (`--sandbox`), `-W` (`--wasm-jit`), `-O` (`--opt`), `-T` (`--trace`), `-p` (`--policy`), `-j` (`--json`), `-v` (`--version`).
- **Readable units:** `--mem 64m` / `512k` / `1g`, `--steps 500k` / `5m`, `--time 50ms` / `2s`.

Examples:
```bash
ky s -W -O --mem 64m --steps 5m --time 500ms app.kyn
ky w app.kyn -o app.wasm
ky b -j
```

## 3. Is Kyn safe for untrusted AI-generated code?
- Use `createSandbox(policy)` (or `ky s -p policy.json`) in `kyn-engine` to enforce capability allowlists (`fs.read`/`fs.write` with `realpathSync` symlink-escape protection, `net.allowDomains` with SSRF & DNS private-IP blocking, `pyBridge.allowModules`) and deterministic limits (`maxSteps`, `maxFrames`, `maxMemoryBytes`, `maxWallTimeMs` with ReDoS guard & WASM fuel metering).
- In the Python bridge, standard `exec` is **not** a sandbox; always use `kyn.sandbox.execute_sandboxed(...)` for untrusted snippets.
- For hostile multi-tenant workloads, combine Kyn's in-process sandbox with OS/container isolation (seccomp, Firecracker, or separate worker processes). See [SECURITY.md](../SECURITY.md) for the full threat model.

## 4. When does `@wasm` Hybrid Offload fall back to Stack VM?
Pure numeric (`i32`/`i64`/`f64`) loops and recursive functions marked `@wasm` (or run with `-W` / `wasmOffload: true`) compile directly to WebAssembly. If an integer operation overflows `i64` or encounters dynamic objects/strings/exceptions, Kyn traps cleanly (`WASM_FALLBACK`) and resumes on the arbitrary-precision `BigInt` Stack VM without silent wraparound.

## 5. Why does Kyn use the `MPL-2.0` license?
Mozilla Public License 2.0 (`MPL-2.0`) keeps Kyn's own source files open-source (modifications to Kyn files must remain under `MPL-2.0`), while allowing you to embed Kyn inside larger proprietary or commercial projects without forcing your entire application codebase to become copyleft.

## 6. How do I enable syntax highlighting & LSP in VS Code?
Open `editors/vscode/` in VS Code (or package it with `vsce`), which provides bilingual TextMate highlighting (`source.kyn`) and JSON-RPC LSP diagnostics, completion, hover, Go-to-Definition, references, and semantic tokens.
