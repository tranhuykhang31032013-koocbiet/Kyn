# Changelog

All notable changes to **Kyn** (`kyn-engine`) are documented in this file.

## [1.1.8] - 2026-12-07 (Ascension)

### Added & Fixed
- **Python Host Bridge (`python/kyn_vm/__init__.py`, `python/test_kyn_vm.py`):** Added `kyn_bin` / `KYN_BIN` support, automatic global `kyn`/`ky` `PATH` discovery when installed from PyPI (`pip install kyn-vm`), Windows `.cmd`/`.bat` execution via `cmd.exe /c`, and `suspend_value`/`bytes` metadata inspection in `KynVM.resume()`.
- **Full Audit & Release Sync:** Includes all `1.1.7` runtime/trampoline/security/WASM/CLI/VS Code fixes synced cleanly across npm (`kyn-engine@1.1.8`), PyPI (`kyn-vm==1.1.8`), and GitHub Release `v1.1.8`.

## [1.1.7] - 2026-12-06 (Ascension)

### Fixed & Hardened
- **Browser Playground (`playground/browser_runtime.mjs`, `engine/diagnostics.mjs`):** Fixed `formatDiagnostic()` argument order (`{ color: false }` passed as `options` instead of `filename`) and guarded `useColor()` when `process` is undefined.
- **Trampoline Preemption & Comprehensions (`engine/vm.mjs`, `engine/snapshot.mjs`):** Moved `COMPREHENSION` onto a trampoline `comprehension_ctrl` frame with full `.ksnap` serialization so `runWithPreemption` + comprehensions preempt and resume without exhausting JS/VM frames.
- **Memory Budget Enforcement (`engine/snapshot.mjs`):** `restoreSnapshot()` now restores `vm.memoryBytes` via `vm.allocateMemory(...)`, preventing `--max-memory` bypass across `suspend()` / `resume()`.
- **Class MRO Restoration (`engine/snapshot.mjs`):** Computed `KynClass.mro` in dependency order after arena phase-2 decoding, fixing crashes when a subclass precedes its base class in the arena.
- **Optimizer Semantics (`engine/optimizer.mjs`):** Removed unsafe `LOAD x + STORE x` elimination so `NameError` / `UnboundLocalError` on self-assignment is preserved under `--opt`.
- **Higher-Order & Pipeline Continuations (`engine/stdlib.mjs`, `engine/snapshot.mjs`, `engine/vm.mjs`):** Made `functools.partial` `.ksnap`-serializable (`partial_fn`) and trampoline-unwrapped; moved `|>` pipeline dispatch and `map`/`filter` callbacks onto trampoline frames with proper `suspend()` handling.
- **Security, Offload & Tooling (`engine/agent.mjs`, `engine/migrate.mjs`, `engine/migrate_server.mjs`, `engine/stdlib_ext.mjs`, `engine/wasm_offload.mjs`, `engine/compiler.mjs`, `engine/cli.mjs`, `editors/vscode/extension.js`, `demo_samples/demo_functional_pipeline.kyn`):** Propagated `moduleLoader`/`maxWallTimeMs`/`policyChecker` in `DurableAgentRunner`, added persistent `walDir` replay store & constant-time Bearer token comparison in `LiquidHostNode`, synchronized IPv6/IPv4-compatible SSRF checks in `web.fetch`, fixed Python float formatting and duplicate stdout/step counting on `@wasm` fallback, added `MatchCapture` locals in `makeScope`, fixed `fs.realpathSync` CLI symlink entrypoint, bundled static imports for SEA binaries, and fixed VS Code `Location[]` go-to-definition.

## [1.1.6] - 2026-12-06

- **Trampoline Continuation Hardening (`engine/vm.mjs`, `engine/snapshot.mjs`, `engine/stdlib.mjs`, `engine/values.mjs`):**
  - Moved `with Ctx() as c:` `__enter__` dispatch onto the VM trampoline (`enter_wait` state) so `suspend()` / `--max-steps` preserves `as c` bindings across `.ksnap` resume.
  - Extended `hof_sort` to support `KynBoundMethod` keys and suspend guards, preventing preemption replay loops in `sorted(..., key=...)`.
  - Dispatched `KynInstance` `==` / `!=` (`__eq__`) via trampoline frames with `pendingPostOp` snapshot serialization, and prevented false `StopIteration` / `__str__` errors when `suspend()` fires inside generators or `__str__`.
- **WASM Floor Division & Guard (`engine/wasm_emitter.mjs`):** Implemented Python floor division (`//`) and modulo (`%`) semantics (`-7 // 3 == -3`, `-7 % 3 == 2`) for both `i64` (`@wasm`) and `i32` (standalone) emitters, with zero-division and `INT_MIN // -1` trap guards.
- **Sandbox & LiquidHostNode Security (`engine/stdlib_ext.mjs`, `engine/migrate_server.mjs`):** Fixed regex escaping in `web.fetch` `isPriv()`, closed SSRF DNS bypass on explicit `allowDomains`, enforced `sandbox: true` + resource budgets in `LiquidHostNode.handleMigrate()`, and added Bearer `authToken`, `maxBodyBytes` (413), and snapshot replay protection (409 `E_SNAPSHOT_REPLAY`).
- **VM Performance (`engine/values.mjs`, `engine/vm.mjs`, `engine/snapshot.mjs`):** Lazy `Environment` sets, cached `globalScope()`, $O(1)$ string/null `findKey()`, lazy `equals()` `seen` map, and fast-path `take(0/1/2)` in `_trampoline`.
- **Packaging & Repository Standards:** Complete `pyproject.toml` metadata for `kyn-vm` on PyPI, Dependabot, issue/PR templates, `CODEOWNERS`, `CODE_OF_CONDUCT.md`, ESLint/Prettier/JSConfig, and `docs/CODING_STANDARDS.md`.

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
