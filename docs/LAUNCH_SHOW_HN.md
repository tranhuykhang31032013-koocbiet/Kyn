# Show HN Draft

## Title
**Show HN: Kyn – Process-as-a-Value: Zero-Replay Portable Continuation VM (.ksnap)**

## Post Body
Hi HN!

I built **Kyn** (`v1.1.2`), a zero-dependency JavaScript VM (`Node.js >= 18` and browsers) that treats a live running program as a portable value (`.ksnap`).

**The Problem:**
When an AI agent workflow or sandboxed plugin pauses for human approval, hits a step budget, or needs to explore parallel hypotheses, standard runtimes force you to either pin an OS container in RAM or replay from step 0.

**How Kyn solves it:**
- **Explicit Frame Stack + Trampoline Loop (`engine/vm.mjs`):** Zero V8 call-stack recursion across Kyn calls, `try/except/finally`, `with`, `defer`, or higher-order functions (`map`, `filter`, `reduce`, `sorted`).
- **Cycle-Safe Arena `.ksnap` Snapshots (`engine/snapshot.mjs`):** `vm.suspend(value)` / `vm.freeze()` captures live frames, `ip`, operand stacks, shared lexical closures, `defer` chains, iterators, and cyclic heap objects.
- **~4.3 KB Slim Snapshots:** By default (`includeChunks: false`), `.ksnap` omits static bytecode and embeds a SHA-256 `bytecodeHash` guard (`E_SNAPSHOT_MISMATCH` on drift). On our multi-frame benchmark, a slim `.ksnap` is **`4,320 bytes`** vs **`105,774 bytes`** standalone (`20.78 ms` freeze+serialize, `7.00 ms` deserialize+resume).
- **`fork()` & Zero-Replay `resume()`:** Clone a suspended `.ksnap` into Branch A and Branch B, inject different `resumeValue`s, and continue from the exact next instruction in brand-new VMs.
- **Co-operative Auto-Preemption (`--preempt --max-steps`):** Slice long computations across deterministic step budgets.

Try the **2-pane Zero-Replay Migration & Agent Fork Playground** directly in your browser (zero install, zero `node:*` imports):  
https://tranhuykhang31032013-koocbiet.github.io/Kyn/playground/

Repo: https://github.com/tranhuykhang31032013-koocbiet/Kyn

I'd love feedback on the trampoline frame layout, cycle-safe Arena ID serialization, and slim vs standalone `.ksnap` trade-offs!
