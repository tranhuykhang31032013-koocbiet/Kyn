# Kyn Coding Standards

## 1. Runtime & Module Standards
- **Module System**: Pure ESM (`import`/`export`) only (`"type": "module"`).
- **Node.js Version**: Targets Node.js `>= 18.0.0`.
- **Dependencies**: Zero external runtime dependencies in `engine/` and `python/kyn_vm/`.
- **Browser Runtime**: `playground/browser_runtime.mjs` must contain **zero** `node:*` imports.

## 2. Formatting & Linting
- **Indentation**: 2 spaces (`.editorconfig`, `.prettierrc.json`).
- **Line Endings**: LF (`\n`).
- **Quotes & Semicolons**: Single quotes and semicolons.
- **Static Checks**: Configured via `.eslintrc.json`, `.prettierrc.json`, and `jsconfig.json`.

## 3. VM & Snapshot Invariants
- **Trampoline Execution**: Frame stack (`vm.frames`) avoids V8 JS call-stack recursion across Kyn calls, `try/except/finally`, `with`, and `defer`.
- **Cycle-Safe Arena IDs**: Heap graphs serialize via Arena `$ref` IDs without infinite recursion.
- **Integrity Guard**: `.ksnap` payloads embed `bytecodeHash` (SHA-256) and fail closed with `E_SNAPSHOT_MISMATCH` on mismatch.

## 4. Verification Checklist
```bash
npm run lint
npm test
PYTHONPATH=python python3 -m unittest -v python/test_kyn_vm.py
```
