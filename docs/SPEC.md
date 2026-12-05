# Kyn Language & .ksnap Continuation VM Specification

## 1. Language Surface
Kyn provides a clean, uniform Python-ergonomic syntax with:
- Lexical scoping, closures (`nonlocal`, `global`), `const` bindings, and `defer` LIFO cleanup.
- First-class functions, classes (C3 MRO, `super`, descriptors), generators (`yield`, `yield from`), `async`/`await`, `match`/`case`, and `try`/`except`/`else`/`finally`.
- Built-in `suspend(value=None)` primitive for co-operative process suspension.

## 2. Explicit Frame Stack & Trampoline VM (`engine/vm.mjs`)
- `VirtualMachine.frames` holds explicit frame records (`module`, `function`, `eval`, `try_ctrl`, `with_ctrl`, `defer_body`, `hof_collect`, `hof_filter`, `hof_reduce`, `hof_sort`).
- Control flow across function calls, exception unwinding, context managers, `defer` blocks, and higher-order callbacks executes iteratively inside `_trampoline()`.

## 3. Portable `.ksnap` Format (`engine/snapshot.mjs`)
A `.ksnap` file is a self-contained JSON continuation artifact:
- `format`: `"ksnap"`
- `version`: `1`
- `bytecodeVersion`: `2`
- `bytecodeHash`: 64-character SHA-256 hex digest of canonicalized root bytecode.
- `reason`: `"suspend" | "preempt" | "manual"`
- `pushResumeValue`: boolean indicating whether `resume(snapshot, val)` pushes `val` onto the top frame stack.
- `chunks`: deduplicated table of bytecode chunks.
- `arena`: cycle-safe Arena ID heap table (`Environment`, `list`, `tuple`, `dict`, `set`, `range`, `slice`, `KynFunction`, `KynBoundMethod`, `KynClass`, `KynInstance`, `KynIterator`, `KynGenerator`, `KynCoroutine`, `KynException`, `NativeFunction`).
- `frames`: serialized explicit frame stack.
