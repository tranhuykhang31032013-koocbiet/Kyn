# Embedding Kyn as a Sandboxed Scripting Engine

Kyn's `engine/` has **zero external dependencies** and runs in both **Node.js** and **modern browsers**, making it safe to embed as a user-plugin or rule-evaluation engine.

## 1. Node.js Sandboxed Embedding

```js
import { createRuntime, formatDiagnostic } from './engine/index.mjs';

const output = [];
const rt = createRuntime({
  sandbox: true,                 // Blocks filesystem, web, and py_bridge
  maxSteps: 1_000_000,           // Prevents infinite loops (E_STEP_LIMIT)
  maxFrames: 64,                 // Prevents stack overflow (E_RECURSION_LIMIT)
  maxMemoryBytes: 16 * 1024 * 1024, // 16 MB allocation cap (E_MEMORY_LIMIT)
  optimize: true,                // Constant folding + peephole optimization
  stdout: (line) => output.push(line),
});

const untrustedPlugin = `
def score(items):
    total = 0
    for x in items:
        total += x * 2
    return total

print("Result:", score([10, 20, 30]))
`;

try {
  rt.run(untrustedPlugin, { filename: 'plugin.kyn' });
  console.log(output.join('\n')); // Result: 120
} catch (err) {
  console.error(formatDiagnostic(err, untrustedPlugin));
}
```

### `createRuntime(options)` Reference

- `sandbox` (`boolean`): When `true`, disables host filesystem, network, and Python bridge access.
- `maxSteps` (`number`): Maximum VM instruction steps before raising `E_STEP_LIMIT`.
- `maxFrames` (`number`): Maximum call-stack depth before raising `E_RECURSION_LIMIT`.
- `maxMemoryBytes` (`number`): Maximum heap allocation cap before raising `E_MEMORY_LIMIT`.
- `optimize` (`boolean`): Runs `optimizeBytecode` automatically on compiled chunks before execution.
- `stdout` (`(line: string) => void`): Callback receiving lines printed by `print(...)`.
- `builtins` (`Record<string, unknown>`): Optional host functions or values merged into the global builtins.

The returned runtime object exposes:
- `rt.run(source, { filename, globals })`: Compiles, validates, optionally optimizes, and executes Kyn source code.
- `rt.runBytecode(chunk, globals)`: Validates and executes a pre-compiled bytecode chunk.
- `rt.vm`: The underlying `VirtualMachine` instance.

## 2. Browser Embedding (Zero-Install ESM + WASM)

Import `playground/browser_runtime.mjs` directly in any ES module `<script type="module">`:

```js
import { runKynSource, runKynAsWasm } from './playground/browser_runtime.mjs';

const vmResult = runKynSource('print(1 + 2 * 3)', { optimize: true });
console.log(vmResult.stdout, vmResult.steps);

const wasmResult = await runKynAsWasm('print("Fast WASM:", 6 * 7)');
console.log(wasmResult.stdout, wasmResult.wasmBytes);
```

## 3. Pre-Compiled Portable Bytecode (`.kbc`)

For high-throughput plugin execution, compile once with `compile(source)` and validate/run untrusted `.kbc` payloads with `deserializeArtifact(json)`:
- Every instruction opcode, operand type, jump target, and stack depth is verified **before** execution (`engine/artifact.mjs`).
- Host prototypes (`__proto__`, `constructor`) are isolated from Kyn `Environment` and `KynDict` lookups.

```js
import {
  compile,
  serializeArtifact,
  deserializeArtifact,
  createRuntime,
} from './engine/index.mjs';

const chunk = compile('print(6 * 7)', 'plugin.kyn');
const payload = serializeArtifact(chunk);

// Later, on a worker or sandboxed host:
const verifiedChunk = deserializeArtifact(payload);
const rt = createRuntime({ sandbox: true });
rt.runBytecode(verifiedChunk);
```

## 4. Bytecode Optimization & WebAssembly (`optimizeBytecode`, `emitWasm`, `instantiateWasm`)

You can explicitly optimize compiled bytecode with `optimizeBytecode(chunk)` and compile numeric/control-flow workloads to WebAssembly using `emitWasm` and `instantiateWasm`:

```js
import {
  compile,
  optimizeBytecode,
  emitWasm,
  instantiateWasm,
  createRuntime,
} from './engine/index.mjs';

const source = `
def sum_squares(n):
    total = 0
    for i in range(1, n + 1):
        total += i * i
    return total

print(sum_squares(10))
`;

const rawChunk = compile(source, 'math.kyn');
const { code: optimizedChunk } = optimizeBytecode(rawChunk);

// Execute optimized bytecode on the Kyn VM
const rt = createRuntime({ sandbox: true });
rt.runBytecode(optimizedChunk);

// Or emit and instantiate a WebAssembly module
const wasmBytes = emitWasm(optimizedChunk);
const wasmModule = await instantiateWasm(wasmBytes);
```

## 5. Diagnostics & Localization (`formatDiagnostic`, `setLocale`)

Kyn supports localized compiler and runtime diagnostics in English (`'en'`) and Vietnamese (`'vi'`) via `setLocale('en' | 'vi')`, formatted with `formatDiagnostic(err, source)`:

```js
import {
  createRuntime,
  formatDiagnostic,
  setLocale,
} from './engine/index.mjs';

setLocale('en'); // Switch diagnostic messages to English ('en' | 'vi')

const badSource = `
x = 10
print(y)
`;

const rt = createRuntime({ sandbox: true });

try {
  rt.run(badSource, { filename: 'rule.kyn' });
} catch (err) {
  console.error(formatDiagnostic(err, badSource));
}
```

## 6. Built-In Sandboxed Standard Library Modules

When `sandbox: true` is enabled, Kyn still provides pure, deterministic, and host-safe standard library modules without exposing filesystem, network, or subprocess access:

- `math`: Mathematical functions and constants (`sqrt`, `sin`, `cos`, `pi`, `e`, `floor`, `ceil`, `log`).
- `json`: JSON serialization and parsing (`dumps`, `loads`).
- `time`: Timestamps and monotonic timing (`time`, `monotonic`, `sleep`).
- `path`: Pure path manipulation (`join`, `basename`, `dirname`, `extname`, `normalize`).
- `itertools`: Lazy iterator utilities (`count`, `cycle`, `repeat`, `chain`, `islice`, `product`, `permutations`, `combinations`).
- `functools`: Higher-order function tools (`reduce`, `partial`, `lru_cache`).
- `statistics`: Descriptive statistics (`mean`, `median`, `stdev`, `variance`).
- `collections`: Specialized containers (`Counter`, `defaultdict`, `deque`).
- `re`: Regular expression matching and replacement (`match`, `search`, `findall`, `sub`, `split`).
- `random`: Pseudo-random number generation (`random`, `randint`, `choice`, `shuffle`, `seed`).

```js
import { createRuntime } from './engine/index.mjs';

const output = [];
const rt = createRuntime({
  sandbox: true,
  optimize: true,
  stdout: (line) => output.push(line),
});

rt.run(`
import math
import json
import time
import path
import itertools
import functools
import statistics
import collections
import re
import random

random.seed(42)
nums = [10, 20, 30, 40]
total = functools.reduce(lambda a, b: a + b, nums)
avg = statistics.mean(nums)
counts = collections.Counter(["a", "b", "a"])
first_three = list(itertools.islice(itertools.count(1), 3))
tokens = re.findall(r"\\d+", "Kyn")
joined = path.join("plugins", "rules", "main.kyn")
ts = time.time()

payload = json.dumps({
    "sqrt16": math.sqrt(16),
    "total": total,
    "avg": avg,
    "counts_a": counts["a"],
    "first_three": first_three,
    "tokens": tokens,
    "joined": joined,
    "roll": random.randint(1, 6),
    "has_time": ts > 0,
})
print(payload)
`, { filename: 'stdlib_demo.kyn' });

console.log(output.join('\n'));
```

## Capability-Based `createSandbox(policy)` & Hybrid `@wasm`

```js
import { createSandbox } from 'kyn-engine';

const sandbox = createSandbox({
  fs: { read: ['./data'], write: ['./out'] },
  net: { allowDomains: ['api.example.com'], maxRequests: 10, timeoutMs: 3000 },
  pyBridge: { allowModules: [] },
  limits: { maxSteps: 500_000, maxFrames: 64, maxMemoryBytes: 16 * 1024 * 1024, maxWallTimeMs: 250 },
  wasmOffload: true,
  trace: true,
  traceLimit: 500,
});

sandbox.run(`
@wasm
def score(n):
    t = 0
    for i in range(n):
        t += i
    return t
`);
const out = sandbox.call('score', [10000n]);
console.log(out, sandbox.getStats(), sandbox.getTrace());
sandbox.reset();
```
