# Security Policy

## Scope
- **Core VM & Snapshot Engine (`engine/`):** Lexer, parser, bytecode compiler, verifier (`engine/artifact.mjs`), trampoline VM (`engine/vm.mjs`), `.ksnap` serializer (`engine/snapshot.mjs`), capability sandbox (`engine/sandbox.mjs`), `@wasm` leaf offload, and LSP (`engine/lsp.mjs`).
- **Browser Playground (`playground/`):** Zero-dependency ESM runtime (`playground/browser_runtime.mjs`) and 2-pane demo UI.

## Reporting a Vulnerability
- Primary channel: GitHub Private Vulnerability Reporting (`Security` -> `Report a vulnerability`). Do not open public issues for unpatched vulnerabilities.
- Fallback email: `tranhuykhang31032013@gmail.com` or open a [Security Advisory](https://github.com/tranhuykhang31032013-koocbiet/Kyn/security/advisories/new).
- Please include:
  1. Version (`node engine/cli.mjs version --json`),
  2. Minimal reproduction `.kyn` / `.ksnap` snippet and command,
  3. Impact assessment (sandbox escape, SSRF, path traversal, DoS, snapshot forgery),
  4. Suggested fix if available.

## Threat Model & Security Boundaries
- **Capability Sandbox (`createSandbox(policy)`):** Enforces `fs.read`/`fs.write` allowlists with `realpathSync` symlink-escape checks, `net.allowDomains` with SSRF/DNS/CGNAT/IPv6 private-IP blocking, and deterministic budgets (`maxSteps`, `maxFrames`, `maxMemoryBytes`, `maxWallTimeMs` with ReDoS guard and WASM fuel metering). For multi-tenant untrusted workloads, pair Kyn's in-process sandbox with OS/container isolation.
- **Bytecode & Snapshot Integrity:** `.kbc` artifacts embed a SHA-256 source digest and pass pre-execution worklist stack verification before running any opcode. `.ksnap` continuations embed the SHA-256 `bytecodeHash` and fail closed with `E_SNAPSHOT_MISMATCH` if resumed against modified bytecode.

## Supported Versions
- Security fixes are provided for the latest release line (`1.1.2+`).
