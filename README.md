<p align="center">
  <img src="./assets/kyn-icon.png" alt="Kyn" width="96" />
</p>

# Kyn

> **Process-as-a-Value: Zero-Replay Portable Continuation VM (`.ksnap`)** — Freeze, fork, and resume live Python-ergonomic programs across processes and VMs without ever replaying from the start.

## Why Kyn?

Most sandboxed runtimes treat execution as ephemeral: if a long-running AI agent workflow pauses for human approval, hits a step budget, or needs to branch into parallel hypotheses, you must either keep a live OS container pinned in RAM or replay from step 0.

Kyn solves this at the VM architecture level:
- **Explicit Frame Stack & Trampoline Loop (`engine/vm.mjs`):** Zero V8 JavaScript call-stack recursion across Kyn calls, `try/except/finally`, `with`, `defer`, or higher-order functions (`map`, `filter`, `reduce`, `sorted`).
- **Portable `.ksnap` Continuations (`engine/snapshot.mjs`):**
  - `vm.suspend(value)` / `vm.freeze()` captures the entire live execution state (frames, instruction pointers, operand stacks, lexical closures, `defer` chains, iterators, and cyclic heap objects) via a **cycle-safe Arena ID graph**.
  - `Snapshot.serialize()` / `Snapshot.deserialize()` exports/imports portable JSON `.ksnap` artifacts.
  - `snapshot.fork()` clones a live suspended process into independent parallel branches.
  - `vm.resume(snapshot, resumeValue)` restores the frame tree in a brand-new VM and continues from the exact next instruction.
- **SHA-256 Bytecode Hash Guard:** Every `.ksnap` header embeds the SHA-256 `bytecodeHash` of its `.kbc` chunk and rejects incompatible bytecode with `E_SNAPSHOT_MISMATCH`.
- **Co-operative Auto-Preemption (`--preempt` / `--max-steps`):** Slice long computations into deterministic step budgets, yielding clean `.ksnap` checkpoints between slices.
- **Isolated `@kernel` / `@wasm` Leaf Offload:** Optional WebAssembly acceleration for pure leaf numeric functions (no `await`, no dynamic heap allocation, no `suspend`).

## Quick Start

```bash
# Run tests
npm test

# Syntax & lint check
npm run lint

# Run a Kyn script with step-slice preemption to .ksnap
node engine/cli.mjs --preempt --max-steps 500 --freeze checkpoint.ksnap script.kyn

# Resume from .ksnap with an injected value
node engine/cli.mjs resume checkpoint.ksnap --resume-val 42
```


## Liquid Cross-Boundary Continuation (`v1.1.5`)

- **Continuation-as-Transport (`engine/migrate.mjs`, `engine/migrate_server.mjs`):** Migrate live `.ksnap` execution across Browser, Edge, and Cloud hosts with `current_host()`, idempotent `switch_host(target, **policy)`, `host_ref()` / `resolve_ref()`, and AES-256-GCM + HMAC-SHA256 custody (`seal_box` / `unseal_box`).
- **Compiler & Runtime Hardening:** `@wasm` pure-leaf guard, parenthesized `match` patterns, starred literal unpacking (`[0, *xs, 3]`), `yield from` expressions, generator `try/finally`/`with`/`gen.throw()` + snapshot `_savedFrames`, and Pythonic `collections` (`Counter`, `defaultdict`, `deque`).

## Durable Agent SDK & Time-Travel (`v1.1.4`)

- **High-Level Agent Primitives (`engine/agent.mjs`):** `DurableAgentRunner` wraps `.ksnap` continuations with `ask_human(prompt, options)`, `checkpoint(label)`, and `durable_call(name, payload)` plus `MemorySnapshotStore` / `FileSnapshotStore`, `fork()`, and `rewind()`.
- **Snapshot CLI (`engine/cli.mjs`):**
  ```bash
  node engine/cli.mjs snap inspect checkpoint.ksnap --json
  node engine/cli.mjs snap fork checkpoint.ksnap -o branch_a.ksnap
  ```
- **Python Host Bridge (`python/kyn_vm/`):** Zero-dependency `KynVM` wrapper for running, freezing, inspecting, forking, and resuming `.ksnap` workflows from Python.

## License

MPL-2.0
