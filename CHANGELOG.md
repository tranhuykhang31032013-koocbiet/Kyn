# Changelog

All notable changes to **Kyn** (`kyn-engine`) are documented in this file.

## [1.1.5] - 2026-12-06

- **Liquid Cross-Boundary Continuation (`engine/migrate.mjs`, `engine/migrate_server.mjs`):** Added `current_host()`, idempotent `switch_host(target, **policy)`, `host_ref()` / `resolve_ref()`, AES-256-GCM `seal_box()` / `unseal_box()`, HMAC-SHA256 snapshot custody verification (`verifySnapshotCustody`), and `LiquidHostNode` HTTP migration endpoints (`/kyn/migrate`, `/kyn/health`) backed by `FileSnapshotStore`.
- **Parser, Compiler & `@wasm` Guard (`engine/parser.mjs`, `engine/compiler.mjs`, `engine/wasm_offload.mjs`):** Preserved parameter/return type annotations on AST `Function` nodes, fixed parenthesized `match` patterns (`(1 | 2)` vs `(1, 2)`), added `UNPACK_STARRED` for starred list/tuple/set literals and `yield from` expression compilation, and enforced static `@wasm` pure-leaf checks.
- **VM, Generators & Snapshots (`engine/vm.mjs`, `engine/values.mjs`, `engine/snapshot.mjs`):** Supported `yield` inside `try/finally` and `with` blocks via `_savedFrames`, routed `gen.throw()` into generator `try/except` handlers, fixed `KynGenerator._initBindings()` and `try`/`with`/`defer` exception state across `.ksnap` freeze/resume, and fixed `indexChunkTree(chunk).idToChunk` custody checks on slim `.ksnap` payloads.
- **Standard Library & Tooling (`engine/stdlib_ext.mjs`, `engine/cli.mjs`, `python/kyn_vm/`):** Rebuilt `collections.Counter`, `defaultdict`, and `deque` as proper `KynClass`/`KynInstance` types, added `kyn run --resume`, and fixed Python bridge `resume_val` JSON serialization.

## [1.1.4] - 2026-12-06

- **Durable Agent SDK & Time-Travel (`engine/agent.mjs`):** Added `DurableAgentRunner`, `MemorySnapshotStore`, `FileSnapshotStore`, and host builtins (`ask_human`, `checkpoint`, `durable_call`) supporting zero-replay Human-in-the-Loop approvals, host effect execution, parallel `fork()`, and `rewind()` time-travel across `.ksnap` timelines.
- **Snapshot Time-Travel CLI (`engine/cli.mjs`):** Added `kyn snap inspect <file.ksnap> [--json]` and `kyn snap fork <file.ksnap> -o <branch.ksnap>`.
- **Zero-Dependency Python Host Bridge (`python/kyn_vm/`):** Added `KynVM` and `KynRunResult` allowing Python hosts to run, preempt-freeze, inspect, fork, and resume `.ksnap` workflows.

## [1.1.2] - 2026-12-05

- **Slim `.ksnap` Continuations (`includeChunks: false`):** Added deterministic chunk tree indexing (`indexChunkTree`) and external chunk verification via `computeBytecodeHash(chunk)` on `vm.resume(snapshot, resumeValue, { chunk })` (throwing `E_SNAPSHOT_MISMATCH` on missing/mismatched chunks), reducing `.ksnap` snapshot size from `105,774 bytes` to `4,320 bytes` (~24.5x smaller) while keeping `includeChunks: true` for standalone snapshots.
- **2-Pane Zero-Replay Playground (`playground/`):** Upgraded to a 2-pane **Origin VM (Browser)** vs **Target VM (Isolated Worker / Brand-New VM)** interface with live Run / Freeze / Preempt, `.ksnap` byte telemetry, and independent Branch A / Branch B parallel `fork()` + `resume()` execution with zero `node:*` imports.
- **English-Only Python-Ergonomic Syntax:** Removed remaining bilingual Vietnamese keyword/alias remnants across `engine/wasm_emitter.mjs`, `playground/browser_runtime.mjs`, tests, samples, benchmarks, and VS Code grammar/snippets; streamlined CI, CodeQL, npm publish, and SEA release workflows for `kyn-engine`.

## [1.1.1] - 2026-12-05

- **Process-as-a-Value Architecture (`engine/vm.mjs`, `engine/snapshot.mjs`):** Replaced V8 JS call-stack recursion with an explicit frame stack and trampoline loop (`this.frames`), converted `try/except/finally`, `with`, `defer`, and higher-order builtins (`map`, `filter`, `reduce`, `sorted`) to VM frame execution, and introduced `.ksnap` cycle-safe Arena ID snapshots, `snapshot.fork()`, `vm.resume()`, SHA-256 `bytecodeHash` guard, and `--preempt` co-operative auto-preemption.
- **Core Consolidation:** Isolated `engine/wasm_offload.mjs` to pure `@kernel` / `@wasm` leaf functions and removed the legacy Python/ML/bilingual transpiler layer.
