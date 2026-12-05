# Kyn Language Specification (v1.0.1001)

## 1. Overview & Dual-Runtime Architecture

Kyn is a Python-ergonomic, polyglot programming language with two decoupled layers:
- **Standalone Core (`engine/`, `kyn-engine`):** Zero-dependency ESM Lexer, Parser, Bytecode Compiler, Bytecode Optimizer, Hardened Stack VM, Pure-JS WebAssembly Emitter, and stdio JSON-RPC LSP.
- **Optional Python & AI Bridge (`kyn/`, `kyn-lang`):** Bidirectional `vi` ↔ `en` source translator, static linter, formatter, and `kyn.ml` autograd/DataFrame library.

## 2. Syntax & Polyglot Keywords

Kyn accepts both English and Vietnamese keywords (NFC/NFD Unicode normalized identifiers):

| Concept | English | Vietnamese |
|---|---|---|
| Function | `def` | `hàm` |
| Return | `return` | `trả_về` / `trả về` |
| Constant | `const` | `hằng` |
| Conditional | `if` / `elif` / `else` | `nếu` / `nếu_khác` / `không_thì` |
| Loops | `for` / `while` / `break` / `continue` | `cho` / `trong_khi` / `dừng` / `tiếp_tục` |
| Logical | `and` / `or` / `not` | `và` / `hoặc` / `không` |
| Pattern Match | `match` / `case` | `khớp` / `trường_hợp` |
| Error Handling | `try` / `except` / `finally` / `raise` | `thử` / `bắt` / `cuối_cùng` / `ném` |
| Cleanup | `defer` | `trì_hoãn` |
| Operators | `\|>`, `??`, `?.`, `..`, `..=` | `\|>`, `??`, `?.`, `..`, `..=` |

## 3. Data Types & Memory Model

- **VM Runtime:** Arbitrary-precision `BigInt`, IEEE-754 `float` (NaN-boxed for dict/set key identity), UTF-8 code-point `str`, `list`, `tuple`, `dict`, `set`, `range`, closures, generators, `async` coroutines, and classes (C3 MRO + descriptors).
- **Resource Budgets:**
  - `--max-steps N` (default `10,000,000`) → `E_STEP_LIMIT`
  - `--max-frames N` (default `256`) → `E_RECURSION_LIMIT`
  - `--max-memory N` (default `134,217,728` = 128 MB) → `E_MEMORY_LIMIT`
  - `--sandbox` → disables `fs`, `web`, and `py_bridge` (`PermissionError`)

## 4. Diagnostics & Error Reporting

Kyn emits Rust/Elm-style multi-line diagnostics with localized error messages (`--lang en` default, or `--lang vi` / `KYN_LANG=vi`):
- **Multi-Line Context Code Frames:** Displays surrounding source lines with line-number gutters and caret (`^` / `~`) underline spans pinpointing the exact token or expression.
- **Levenshtein "Did You Mean" Hints:** Suggests near-match identifiers, keywords, and attribute names on `NameError` and `AttributeError`.
- **Automatic Error-Code Tips:** Structured error codes (such as `E_STEP_LIMIT`, `E_RECURSION_LIMIT`, `E_MEMORY_LIMIT`, `E_WASM`) include actionable remediation hints.

## 5. Bytecode Optimizer & Portable Bytecode (`.kbc`)

### 5.1 Bytecode Optimizer (`--opt`)
The compiler includes a multi-pass bytecode optimizer (`engine/optimizer.mjs`) that transforms compiled chunks before VM execution or `.kbc` serialization:
- **Constant Folding:** Evaluates constant arithmetic, unary, and bitwise expressions at compile time.
- **Comparison Folding:** Folds constant relational and equality comparisons (`<`, `<=`, `>`, `>=`, `==`, `!=`) into boolean constants.
- **Null-Coalescing Folding (`??`):** Simplifies `None ?? expr` and `non_null_const ?? expr` directly at compile time.
- **Peephole & Dead-Code Passes:** Eliminates redundant stack operations (`LOAD`/`POP`, `JUMP` threading) and unreachable instructions.

### 5.2 Portable Bytecode (`.kbc`)
`kyn compile <file.kyn> -o out.kbc` serializes verified bytecode chunks with a SHA-256 `sourceHash`, explicit `$kynInteger` / `$kynFloat` tags, and pre-execution operand/stack validation (`engine/artifact.mjs`).

## 6. Project Manifest (`kyn.toml`)

```toml
[package]
name = "my-app"
version = "0.1.0"
entry = "main.kyn"

[dependencies]
mathx = { path = "vendor/mathx" }
```

The runtime resolves imports from `[entry_dir, kyn_modules/, <kyn.toml path deps>, engine/lib/]`.

## 7. CLI Subcommands

The standalone CLI (`kyn` / `node engine/cli.mjs`) supports the following subcommands and execution modes:

| Command | Description |
|---|---|
| `kyn <file.kyn>` | Execute a Kyn source file or `.kbc` artifact on the Stack VM |
| `kyn compile <file.kyn> -o <out.kbc>` | Compile and verify portable `.kbc` bytecode |
| `kyn wasm <file.kyn> -o <out.wasm>` | Compile Kyn source directly to a standalone `.wasm` binary |
| `kyn lint [path]` | Run static checks for syntax, unused bindings, and style diagnostics |
| `kyn test [path]` | Discover and execute `*_test.kyn` / `test_*.kyn` test suites |
| `kyn init [dir]` | Scaffold a new project with `kyn.toml` and starter `main.kyn` |
| `kyn doctor` | Inspect runtime environment, Node.js version, WASM support, and optional Python bridge |
| `kyn bench [--json]` | Run built-in VM/WASM micro-benchmarks and report median timings |

## 8. VM vs WebAssembly (`--target wasm` / `kyn wasm`) Feature Matrix

| Feature | Kyn Stack VM (`engine/vm.mjs`) | Kyn WASM Emitter (`engine/wasm_emitter.mjs`) |
|---|---|---|
| `i32` / integer arithmetic & bitwise ops | Arbitrary-precision `BigInt` | Native `i32` (`+`, `-`, `*`, `//`, `%`, `&`, `\|`, `^`, `<<`, `>>`) |
| `f64` floating-point arithmetic & comparisons | IEEE-754 `float` | Native `f64` (`+`, `-`, `*`, `/`, `<`, `<=`, `>`, `>=`, `==`, `!=`) |
| Logical & ternary expressions | Full (`and`, `or`, `not`, `a if cond else b`) | Short-circuiting `and` / `or`, `not`, and ternary `a if cond else b` |
| Built-in numeric & math functions | Full `math` module + builtins | `math.sqrt`, `math.floor`, `math.ceil`, `math.trunc`, `abs`, `min`, `max`, `int`, `float` |
| Functions & recursion | Full (closures, kwargs, defaults) | Positional parameters & direct/recursive calls |
| Control flow (`if`/`elif`/`else`, `while`, `for`, `break`, `continue`) | Full (arbitrary iterables) | `if`/`elif`/`else`, `while`, 1/2/3-arg `for i in range(start, stop, step)`, `break`, `continue` |
| Arrays / Lists | Dynamic lists + slices + comprehensions | Linear-memory `i32` array buffers (`[a, b, ...]`, `[val] * n`, `arr[i]`, `arr[i] = v`, `len(arr)`) |
| Strings & `print(...)` | Full Unicode strings | UTF-8 string literals in Linear Memory + `env.print_str` / `env.print_i32` / `env.print_f64` |
| Classes, `try`/`except`, `async`/`await`, generators | Full | Not supported (`E_WASM` with explicit hint) |
| Diagnostics Locale | `en` (default) / `--lang vi` (`KYN_LANG=vi`) | `en` (default) / `--lang vi` (`KYN_LANG=vi`) |

## Zero-Docker Sandbox Policy, Hybrid `@wasm` Offload & Trace

- **Capability Policy (`engine/policy.mjs`, `createSandbox(policy)`):**
  - `fs: { read: string[], write: string[] }` enforced with `path.resolve` + `fs.realpathSync` containment checks across `đọc_tệp`, `ghi_tệp`, `fs.*`, and `path.exists`.
  - `net: { allowDomains: string[], maxRequests: number, timeoutMs: number }` enforced on `web.fetch` / `web.get`.
  - `pyBridge: { allowModules: string[] }` (empty array disables `py_bridge`).
  - `limits: { maxSteps, maxFrames, maxMemoryBytes, maxWallTimeMs }`.
- **Hybrid VM ↔ WASM Auto-Offload (`@wasm`, `wasmOffload: true`, `--wasm-jit`):**
  - Compiles eligible pure numeric functions to `WebAssembly.Instance` synchronously on first definition/call, caching the native wrapper and falling back smoothly to the Stack VM for unsupported constructs or out-of-range `BigInt` values.
- **Execution Trace & Stats (`trace: true`, `traceLimit`, `vm.getStats()`, `vm.getTrace()`):**
  - Bounded ring-buffer event trace (`step`, `line`, `op`/`call`, `wasm`, `memoryBytes`, `stdout`) and runtime resource telemetry (`steps`, `maxSteps`, `memoryBytes`, `maxMemoryBytes`, `wasmHits`, `wallTimeMs`).
