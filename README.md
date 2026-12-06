<p align="center">
  <img src="./assets/kyn-icon.png" alt="Kyn" width="96" />
</p>

# Kyn

> **Process-as-a-Value: Zero-Replay Portable Continuation VM (`.ksnap`)** — Freeze, fork, and resume live Python-ergonomic programs across processes and VMs without ever replaying from the start.

[![Kyn CI](https://github.com/tranhuykhang31032013-koocbiet/Kyn/actions/workflows/ci.yml/badge.svg)](https://github.com/tranhuykhang31032013-koocbiet/Kyn/actions/workflows/ci.yml)
[![CodeQL](https://github.com/tranhuykhang31032013-koocbiet/Kyn/actions/workflows/codeql.yml/badge.svg)](https://github.com/tranhuykhang31032013-koocbiet/Kyn/actions/workflows/codeql.yml)
[![Deploy Kyn Playground](https://github.com/tranhuykhang31032013-koocbiet/Kyn/actions/workflows/pages.yml/badge.svg)](https://github.com/tranhuykhang31032013-koocbiet/Kyn/actions/workflows/pages.yml)
[![npm version](https://img.shields.io/npm/v/kyn-engine.svg)](https://www.npmjs.com/package/kyn-engine)
[![PyPI version](https://img.shields.io/pypi/v/kyn-vm.svg)](https://pypi.org/project/kyn-vm/)
[![Version](https://img.shields.io/badge/version-v1.1.8-blue.svg)](https://github.com/tranhuykhang31032013-koocbiet/Kyn/releases/tag/v1.1.8)
[![License: MPL 2.0](https://img.shields.io/badge/License-MPL_2.0-brightgreen.svg)](./LICENSE)

**Live Playground:** [https://tranhuykhang31032013-koocbiet.github.io/Kyn/playground/](https://tranhuykhang31032013-koocbiet.github.io/Kyn/playground/)  
**Docs:** [Language Spec](./docs/SPEC.md) · [Embedding Guide](./docs/EMBEDDING.md) · [Coding Standards](./docs/CODING_STANDARDS.md) · [FAQ](./docs/FAQ.md) · [Security](./SECURITY.md) · [Tiếng Việt](./README.vi.md)

## Why Kyn?

Most sandboxed runtimes treat execution as ephemeral: if a long-running AI agent workflow pauses for human approval, hits a step budget, or needs to branch into parallel hypotheses, you must either keep a live OS container pinned in RAM or replay from step 0.

Kyn solves this at the VM architecture level by treating live execution state as a portable, verifiable value (`.ksnap`).

## Features

- **Explicit Frame Stack & Trampoline Loop (`engine/vm.mjs`):** Zero V8 JavaScript call-stack recursion across Kyn calls, `try/except/finally`, `with`, `defer`, generators, or higher-order functions.
- **Portable `.ksnap` Continuations (`engine/snapshot.mjs`):** Capture, serialize, `fork()`, and `resume()` live execution across processes via a **cycle-safe Arena ID graph** (~4.3 KB slim `.ksnap` with `includeChunks: false`).
- **Liquid Cross-Boundary Continuation (`v1.1.8`):** Migrate live execution across Browser, Edge, and Cloud hosts using `current_host()`, idempotent `switch_host(target, **policy)`, `host_ref()` / `resolve_ref()`, and AES-256-GCM + HMAC-SHA256 custody (`engine/migrate.mjs`, `engine/migrate_server.mjs`).
- **Durable Agent SDK (`engine/agent.mjs`):** `DurableAgentRunner` with `ask_human()`, `checkpoint()`, `durable_call()`, `MemorySnapshotStore` / `FileSnapshotStore`, and `rewind()` time-travel.
- **SHA-256 Bytecode Guard & Capability Sandbox (`engine/artifact.mjs`, `engine/sandbox.mjs`):** Rejects mismatched bytecode (`E_SNAPSHOT_MISMATCH`) and enforces `fs`/`net` allowlists, SSRF protection, and step/memory/wall-time budgets.
- **Isolated `@kernel` / `@wasm` Leaf Offload (`engine/wasm_offload.mjs`):** Optional WebAssembly acceleration for pure numeric leaf functions.
- **Python Host Bridge (`python/kyn_vm/`):** Zero-dependency `KynVM` wrapper to run, preempt-freeze, inspect, fork, and resume `.ksnap` workflows from Python.

## Installation

### From npm
```bash
npm install -g kyn-engine
```

### From Source
```bash
git clone https://github.com/tranhuykhang31032013-koocbiet/Kyn.git
cd Kyn
npm run lint
npm test
```

### Python Host Bridge
```bash
pip install kyn-vm
```

## Usage

### CLI
```bash
# Run a Kyn script
node engine/cli.mjs run script.kyn

# Run with step-slice preemption and freeze to .ksnap
node engine/cli.mjs --preempt --max-steps 500 --freeze checkpoint.ksnap script.kyn

# Resume from .ksnap with an injected value
node engine/cli.mjs resume checkpoint.ksnap --resume-val 42

# Inspect and fork .ksnap timelines
node engine/cli.mjs snap inspect checkpoint.ksnap --json
node engine/cli.mjs snap fork checkpoint.ksnap -o branch_a.ksnap
```

### JavaScript API
```javascript
import { compile, createRuntime, Snapshot } from 'kyn-engine';

const chunk = compile('x = suspend("approval")
print(x * 2)');
const rt1 = createRuntime();
rt1.vm.run(chunk);

const serialized = Snapshot.serialize(rt1.vm.freeze());
const rt2 = createRuntime();
rt2.vm.resume(Snapshot.deserialize(serialized), 21, { chunk });
```

### Python API
```python
from kyn_vm import KynVM

vm = KynVM()
res = vm.run_file("demo_samples/demo_stdlib_power.kyn")
```

## Architecture

```mermaid
graph LR
    A[Source .kyn] --> B[Lexer & Parser]
    B --> C[Compiler .kbc]
    C --> D[Bytecode Verifier]
    D --> E[Trampoline VM]
    E --> F[Arena .ksnap]
    F --> G[Fork / Resume / Migrate]
```

## Benchmarks

- **Slim `.ksnap` vs Full `.ksnap`:** `4,320 bytes` (`includeChunks: false` with SHA-256 `bytecodeHash`) vs `105,774 bytes` (`includeChunks: true`), ~24.5x smaller for cross-host continuation transport.
- Run local VM benchmarks anytime via:
  ```bash
  node engine/cli.mjs bench --json
  ```

## Roadmap

- **v1.1.8 (Current):** Liquid Cross-Boundary Continuation MVP, `@wasm` pure-leaf guard, generator `try/finally`/`with`/`gen.throw()` + snapshot `_savedFrames`, and Pythonic `collections`.
- **v1.2.0 (Planned):** Expanded multi-host transport adapters, richer `@wasm` numeric kernels, and extended LSP diagnostics.

## Contributing

Contributions are welcome! Please read [CONTRIBUTING.md](./CONTRIBUTING.md), [docs/CODING_STANDARDS.md](./docs/CODING_STANDARDS.md), [CODE_OF_CONDUCT.md](./CODE_OF_CONDUCT.md), and [SECURITY.md](./SECURITY.md) before opening a pull request.

## FAQ

See [docs/FAQ.md](./docs/FAQ.md) for common questions about `.ksnap` portability, security boundaries, and `@wasm` constraints.

## License

[MPL-2.0](./LICENSE)
