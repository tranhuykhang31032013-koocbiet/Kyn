# Show HN & Engineering Deep-Dive Draft

## Show HN Title
**Show HN: Kyn – A sandboxed, polyglot language running on Node.js, Browsers, and WASM**

## Show HN Post Body
Hi HN!

I built **Kyn** (`v1.0.0`), an independent, Python-ergonomic programming language designed to run safely in Node.js, browsers (zero-install ESM), and WebAssembly — without requiring CPython at runtime.

**Why build it?**
I originally started with a Vietnamese-syntax transpiler, then realized the real bottleneck wasn't syntax — it was needing a **portable, sandboxed runtime** with strict step/memory budgets that could run untrusted scripts in Node or a browser tab and compile hot numeric paths to `.wasm`.

**What's inside (`engine/`, zero npm dependencies):**
- **Unicode-native Lexer & Pratt/RD Parser:** Handles both English (`def`, `if`, `for`) and Vietnamese (`hàm`, `nếu`, `cho`) keywords with NFC/NFD normalization, plus `|>`, `??`, `?.`, `match`/`case`, generators, and `defer`.
- **Pre-execution Bytecode Verifier & Stack VM:** Validates jump targets and stack balance before running a single opcode, with `--max-steps`, `--max-frames`, `--max-memory` (`E_MEMORY_LIMIT`), and `--sandbox`.
- **Peephole Optimizer:** Eliminates redundant `CONST+POP`/`DUP+POP`, merges `STORE+LOAD`, and threads `JUMP->JUMP` chains.
- **Pure-JS WebAssembly Emitter (`engine/wasm_emitter.mjs`):** Emits `.wasm` binaries directly from AST (no LLVM/Binaryen) supporting `i32`, `f64`, bump-allocated local `i32` arrays, UTF-8 strings in Linear Memory, and `env.print_*` host imports. On `fib(28)`, WASM runs in **2.41 ms** vs **406.4 ms** on our interpreted Stack VM (Node v18.20.4).

Try it in your browser with zero install: https://tranhuykhang31032013-koocbiet.github.io/Kyn/playground/  
Repo: https://github.com/tranhuykhang31032013-koocbiet/Kyn

I'd love feedback on the bytecode verifier, WASM emitter trade-offs, and embedding API!

---

## Engineering Deep-Dive Outline
1. **Why Dual-Layer (`engine/` vs `kyn/`):** Separating a zero-dependency runtime from the optional Python/ML bridge (`kyn.ml`).
2. **Hardening the VM Against Hostile Bytecode & OOM:** Pre-execution worklist stack verification in `engine/artifact.mjs` + `allocateMemory()` tracking in `engine/vm.mjs`.
3. **Writing a Pure-JS WebAssembly Binary Emitter in ~400 Lines:** LEB128 encoding, static type inference (`i32` vs `f64`), Linear Memory layout (static string pool + `global` bump heap pointer for arrays), and structured control-flow `break`/`continue` depth tracking.
