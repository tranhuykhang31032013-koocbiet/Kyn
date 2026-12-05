// Kyn Bytecode Optimizer: constant folding (arithmetic, unary, comparison),
// null-coalescing & boolean branch simplification, peephole optimization,
// dead-code elimination, and jump-chain threading.
// All transformations preserve jump targets via address remapping and never
// fold expressions that could raise runtime errors or cause side effects.

import { binary, unary, compare, truthy } from './values.mjs';
import { validateChunk } from './artifact.mjs';
import { FUNCTION_AST } from './compiler.mjs';

const JUMPS = new Set(['JUMP', 'JUMP_IF_FALSE', 'JUMP_IF_TRUE', 'JUMP_IF_NOT_NULL', 'FOR_NEXT']);
const FOLDABLE = new Set(['+', '-', '*', '/', '//', '%', '**', '&', '|', '^', '<<', '>>']);
const FOLDABLE_COMPARE = new Set(['==', '!=', '<', '<=', '>', '>=', 'is', 'is not']);
const NOP_OP = 'NOP';

function isPrimitive(value) {
  return value === null || ['bigint', 'number', 'boolean', 'string'].includes(typeof value);
}

function foldBinary(left, right, op) {
  if (!FOLDABLE.has(op)) return { folded: false };
  if (typeof left === 'string' || typeof right === 'string') {
    if (op !== '+' || typeof left !== 'string' || typeof right !== 'string' || left.length + right.length > 65_536) return { folded: false };
  } else {
    if (!isPrimitive(left) || !isPrimitive(right) || left === null || right === null) return { folded: false };
    if (!['bigint', 'number', 'boolean'].includes(typeof left) || !['bigint', 'number', 'boolean'].includes(typeof right)) return { folded: false };
    if (typeof left === 'bigint' && left.toString(2).length > 4096) return { folded: false };
    if (typeof right === 'bigint' && right.toString(2).length > 4096) return { folded: false };
    if (['**', '<<', '>>'].includes(op) && (right < 0 || right > 128)) return { folded: false };
  }
  try {
    const value = binary(op, left, right);
    if (typeof value === 'number' && !Number.isFinite(value)) return { folded: false };
    if (typeof value === 'bigint' && value.toString(2).length > 4096) return { folded: false };
    if (!isPrimitive(value)) return { folded: false };
    return { folded: true, value };
  } catch { return { folded: false }; }
}

function foldUnary(value, op) {
  if (!['+', '-', '~', 'not'].includes(op)) return { folded: false };
  if (!isPrimitive(value)) return { folded: false };
  try {
    const result = unary(op, value);
    if (typeof result === 'number' && !Number.isFinite(result)) return { folded: false };
    if (typeof result === 'bigint' && result.toString(2).length > 4096) return { folded: false };
    if (!isPrimitive(result)) return { folded: false };
    return { folded: true, value: result };
  } catch { return { folded: false }; }
}

function foldCompare(left, right, op) {
  if (!FOLDABLE_COMPARE.has(op)) return { folded: false };
  if (!isPrimitive(left) || !isPrimitive(right)) return { folded: false };
  if (typeof left === 'number' && Number.isNaN(left)) return { folded: false };
  if (typeof right === 'number' && Number.isNaN(right)) return { folded: false };
  try {
    const value = compare(op, left, right);
    if (typeof value !== 'boolean') return { folded: false };
    return { folded: true, value };
  } catch { return { folded: false }; }
}

function constTruthiness(value) {
  if (!isPrimitive(value)) return null;
  try { return truthy(value); } catch { return null; }
}

export function optimizeBytecode(input) {
  validateChunk(input);
  const stats = {
    foldedExpressions: 0,
    foldedUnary: 0,
    foldedComparisons: 0,
    removedInstructions: 0,
    simplifiedBranches: 0,
    removedDeadInstructions: 0,
    peepholeRemoved: 0,
    threadedJumps: 0,
  };
  function nested(value) {
    if (value === null || typeof value !== 'object') return value;
    if (Object.hasOwn(value, 'instructions')) return optimize(value);
    if (Array.isArray(value)) return value.map(nested);
    return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, nested(item)]));
  }
  function pass(code) {
    const instructions = code.instructions;
    const targets = new Set(instructions.filter((item) => JUMPS.has(item.op)).map((item) => item.arg));

    const result = [];
    const addresses = new Map();
    let changed = false;
    let unreachable = false;

    const push = (instr) => { result.push(instr); };

    for (let index = 0; index < instructions.length; index++) {
      addresses.set(index, result.length);
      const isTarget = targets.has(index);
      const a = instructions[index];
      const b = instructions[index + 1];
      const c = instructions[index + 2];
      const d = instructions[index + 3];

      // 1) Binary constant folding: CONST CONST BINARY -> CONST
      if (!unreachable && a.op === 'CONST' && b?.op === 'CONST' && c?.op === 'BINARY'
        && !targets.has(index + 1) && !targets.has(index + 2)) {
        const computed = foldBinary(a.arg, b.arg, c.arg);
        if (computed.folded) {
          addresses.set(index + 1, result.length);
          addresses.set(index + 2, result.length);
          push({ op: 'CONST', arg: computed.value, span: c.span });
          index += 2;
          stats.foldedExpressions++;
          stats.removedInstructions += 2;
          changed = true;
          continue;
        }
      }

      // 1b) Comparison constant folding: CONST CONST COMPARE -> CONST
      if (!unreachable && a.op === 'CONST' && b?.op === 'CONST' && c?.op === 'COMPARE'
        && !targets.has(index + 1) && !targets.has(index + 2)) {
        const computed = foldCompare(a.arg, b.arg, c.arg);
        if (computed.folded) {
          addresses.set(index + 1, result.length);
          addresses.set(index + 2, result.length);
          push({ op: 'CONST', arg: computed.value, span: c.span });
          index += 2;
          stats.foldedComparisons++;
          stats.removedInstructions += 2;
          changed = true;
          continue;
        }
      }

      // 2) Unary constant folding: CONST UNARY -> CONST
      if (!unreachable && a.op === 'CONST' && b?.op === 'UNARY' && !targets.has(index + 1)) {
        const computed = foldUnary(a.arg, b.arg);
        if (computed.folded) {
          addresses.set(index + 1, result.length);
          push({ op: 'CONST', arg: computed.value, span: b.span });
          index += 1;
          stats.foldedUnary++;
          stats.removedInstructions += 1;
          changed = true;
          continue;
        }
      }

      // 2.5) Peephole: CONST + POP or DUP + POP -> eliminate pair
      if (!unreachable && (a.op === 'CONST' || a.op === 'DUP') && b?.op === 'POP' && !targets.has(index + 1)) {
        addresses.set(index + 1, result.length);
        index += 1;
        stats.peepholeRemoved += 2;
        stats.removedInstructions += 2;
        changed = true;
        continue;
      }

      // 2.6) Peephole: STORE x + LOAD x -> DUP + STORE x
      if (!unreachable && a.op === 'STORE' && b?.op === 'LOAD' && a.arg === b.arg && !targets.has(index + 1)) {
        addresses.set(index + 1, result.length + 1);
        push({ op: 'DUP', arg: null, span: a.span });
        push({ op: 'STORE', arg: a.arg, span: a.span });
        index += 1;
        stats.peepholeRemoved += 1;
        changed = true;
        continue;
      }

      // 2.7) Peephole: UNARY 'not' + JUMP_IF_FALSE/TRUE -> inverted JUMP_IF_TRUE/FALSE
      if (!unreachable && a.op === 'UNARY' && a.arg === 'not'
        && (b?.op === 'JUMP_IF_FALSE' || b?.op === 'JUMP_IF_TRUE') && !targets.has(index + 1)) {
        addresses.set(index + 1, result.length);
        push({ op: b.op === 'JUMP_IF_FALSE' ? 'JUMP_IF_TRUE' : 'JUMP_IF_FALSE', arg: b.arg, span: b.span });
        index += 1;
        stats.simplifiedBranches++;
        stats.removedInstructions += 1;
        changed = true;
        continue;
      }

      // 2.8) Null coalescing folding:
      //      CONST null + DUP + JUMP_IF_NOT_NULL target + POP -> eliminated
      if (!unreachable && a.op === 'CONST' && a.arg === null && b?.op === 'DUP'
        && c?.op === 'JUMP_IF_NOT_NULL' && d?.op === 'POP'
        && !targets.has(index + 1) && !targets.has(index + 2) && !targets.has(index + 3)) {
        addresses.set(index + 1, result.length);
        addresses.set(index + 2, result.length);
        addresses.set(index + 3, result.length);
        index += 3;
        stats.simplifiedBranches++;
        stats.removedInstructions += 4;
        changed = true;
        continue;
      }

      // 2.9) Null coalescing folding (non-null constant):
      //      CONST nonNull + DUP + JUMP_IF_NOT_NULL target -> CONST nonNull + JUMP target
      if (!unreachable && a.op === 'CONST' && a.arg !== null && isPrimitive(a.arg)
        && b?.op === 'DUP' && c?.op === 'JUMP_IF_NOT_NULL'
        && !targets.has(index + 1) && !targets.has(index + 2)) {
        addresses.set(index + 1, result.length + 1);
        addresses.set(index + 2, result.length + 1);
        push({ ...a });
        push({ op: 'JUMP', arg: c.arg, span: c.span });
        index += 2;
        stats.simplifiedBranches++;
        stats.removedInstructions += 1;
        changed = true;
        continue;
      }

      // 3) Constant branch simplification: CONST JUMP_IF_(FALSE|TRUE)
      if (!unreachable && a.op === 'CONST' && b?.op === 'JUMP_IF_FALSE' && !targets.has(index + 1)) {
        const t = constTruthiness(a.arg);
        if (t !== null) {
          addresses.set(index + 1, result.length);
          if (t === false) push({ op: 'JUMP', arg: b.arg, span: b.span });
          index += 1;
          stats.simplifiedBranches++;
          stats.removedInstructions += t === false ? 1 : 2;
          changed = true;
          continue;
        }
      }
      if (!unreachable && a.op === 'CONST' && b?.op === 'JUMP_IF_TRUE' && !targets.has(index + 1)) {
        const t = constTruthiness(a.arg);
        if (t !== null) {
          addresses.set(index + 1, result.length);
          if (t === true) push({ op: 'JUMP', arg: b.arg, span: b.span });
          index += 1;
          stats.simplifiedBranches++;
          stats.removedInstructions += t === true ? 1 : 2;
          changed = true;
          continue;
        }
      }

      // 3.4) Peephole: LOAD x + STORE x -> eliminate no-op self-assignment
      if (!unreachable && a.op === 'LOAD' && b?.op === 'STORE' && a.arg === b.arg && !targets.has(index + 1)) {
        addresses.set(index + 1, result.length);
        index += 1;
        stats.peepholeRemoved += 2;
        stats.removedInstructions += 2;
        changed = true;
        continue;
      }

      // 3.45) Peephole: JUMP_IF_FALSE/TRUE to the immediately following instruction -> POP
      if (!unreachable && (a.op === 'JUMP_IF_FALSE' || a.op === 'JUMP_IF_TRUE') && a.arg === index + 1) {
        push({ op: 'POP', arg: null, span: a.span });
        stats.peepholeRemoved++;
        changed = true;
        continue;
      }

      // 3.5) Peephole: JUMP to the immediately following instruction -> eliminate
      if (!unreachable && a.op === 'JUMP' && a.arg === index + 1) {
        stats.peepholeRemoved++;
        stats.removedInstructions++;
        changed = true;
        continue;
      }

      // 4) Dead-code elimination (DCE)
      if (unreachable && !isTarget) {
        stats.removedDeadInstructions++;
        changed = true;
        continue;
      }
      if (isTarget && unreachable) unreachable = false;

      push({ ...a });

      // 5) Unreachable region after RETURN/RAISE/JUMP
      if (['RETURN', 'RAISE', 'JUMP'].includes(a.op)) {
        unreachable = true;
      }
    }
    addresses.set(instructions.length, result.length);
    for (const instruction of result) {
      if (JUMPS.has(instruction.op) && typeof instruction.arg === 'number') {
        const remapped = addresses.get(instruction.arg);
        if (remapped !== undefined) instruction.arg = remapped;
      }
    }
    // Jump-chain threading: JUMP -> JUMP (with cycle guard)
    for (let i = 0; i < result.length; i++) {
      const instruction = result[i];
      if (!JUMPS.has(instruction.op) || typeof instruction.arg !== 'number') continue;
      let target = instruction.arg;
      const seen = new Set([i]);
      while (target >= 0 && target < result.length && result[target]?.op === 'JUMP' && !seen.has(target)) {
        seen.add(target);
        target = result[target].arg;
      }
      if (target !== instruction.arg) {
        instruction.arg = target;
        stats.threadedJumps++;
        changed = true;
      }
    }
    return { code: { ...code, instructions: result }, changed };
  }

  void NOP_OP;

  function optimize(code) {
    let result = { ...code, instructions: code.instructions.map((instruction) => ({ ...instruction, arg: nested(instruction.arg) })) };
    for (let index = 0; index < 16; index++) {
      const next = pass(result);
      result = next.code;
      if (!next.changed) break;
    }
    if (FUNCTION_AST.has(code)) FUNCTION_AST.set(result, FUNCTION_AST.get(code));
    return result;
  }
  return { code: validateChunk(optimize(input)), stats };
}
