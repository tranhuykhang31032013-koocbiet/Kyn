# Kyn Frequently Asked Questions (FAQ)

## 1. What makes Kyn different from standard sandboxed JS/Python runtimes?
Most sandboxes discard execution state when a script pauses or hits a budget. Kyn's VM (`engine/vm.mjs`) runs on an **explicit frame stack + trampoline loop** with zero V8 call-stack recursion across Kyn calls, `try/except/finally`, `with`, `defer`, or higher-order functions (`map`, `filter`, `reduce`, `sorted`). You can `vm.suspend()` or `vm.freeze()` a running program into a portable `.ksnap` artifact, `fork()` it into parallel branches, and `vm.resume()` in a brand-new VM without replaying prior steps.

## 2. How small is a `.ksnap` continuation snapshot?
- **Slim mode (`freeze({ includeChunks: false })`, default):** Omits static bytecode chunks and embeds a SHA-256 `bytecodeHash` guard. In our `ksnap.test.mjs` benchmark, a multi-frame loop snapshot with closures and `defer` serializes to **`4,320 bytes`** (~4.2 KB).
- **Standalone mode (`freeze({ includeChunks: true })`):** Embeds all bytecode chunks so the `.ksnap` can resume without external `.kbc` files (**`105,774 bytes`** on the same benchmark).

## 3. What happens if code changes before resuming a slim `.ksnap`?
`vm.resume(snapshot, resumeValue, { chunk })` verifies `computeBytecodeHash(chunk) === snapshot.bytecodeHash`. If the chunk is missing or modified, Kyn rejects resumption immediately with `E_SNAPSHOT_MISMATCH`.

## 4. How do I use the `ky` / `kyn` CLI?
```bash
# Preempt a long run after 500 steps into checkpoint.ksnap
node engine/cli.mjs --preempt --max-steps 500 --freeze checkpoint.ksnap script.kyn

# Resume a slim .ksnap against its source or .kbc file
node engine/cli.mjs resume checkpoint.ksnap script.kyn --resume-val 42

# Standalone self-contained snapshot
node engine/cli.mjs --preempt --max-steps 500 --freeze full.ksnap --include-chunks script.kyn
node engine/cli.mjs resume full.ksnap --resume-val 42
```

## 5. When does `@kernel` / `@wasm` offload apply?
Pure numeric leaf functions (`i32`/`i64`/`f64`) marked `@kernel` or `@wasm` (no `await`, no dynamic heap allocation, no `suspend`) can compile to WebAssembly for native-speed execution, trapping cleanly back to the Stack VM if an operation overflows `i64` or hits dynamic objects.

## 6. Why does Kyn use `MPL-2.0`?
Mozilla Public License 2.0 keeps Kyn's own files open-source while allowing you to embed `kyn-engine` inside commercial or proprietary host applications.
