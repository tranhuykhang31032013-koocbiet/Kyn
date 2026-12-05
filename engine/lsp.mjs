import { compile } from './compiler.mjs';
import { formatSource } from './formatter.mjs';
import { lex, LANGUAGE_KEYWORDS } from './lexer.mjs';
import { parse } from './parser.mjs';
import { VERSION } from './protocol.mjs';
import { createBuiltins } from './stdlib.mjs';

const MAX_MESSAGE = 8 * 1024 * 1024;
function position(span, source, end = false) {
  const line = (end ? span.endLine : span.line) - 1;
  const column = (end ? span.endColumn : span.column) - 1;
  const text = source.split('\n')[line] ?? '';
  return { line, character: [...text].slice(0, column).join('').length };
}

function offset(source, at) {
  if (!at || !Number.isInteger(at.line) || !Number.isInteger(at.character) || at.line < 0 || at.character < 0) throw new Error('Vị trí UTF-16 không hợp lệ.');
  const lines = source.split('\n');
  if (at.line >= lines.length || at.character > lines[at.line].replace(/\r$/u, '').length) throw new Error('Vị trí ngoài tài liệu.');
  return lines.slice(0, at.line).reduce((total, line) => total + line.length + 1, 0) + at.character;
}

const STDLIB_COMPLETIONS = [
  ['math', 'Module: math / toán (sqrt, floor, ceil, sin, cos, pi, e)'],
  ['json', 'Module: json (loads, dumps)'],
  ['time', 'Module: time / thời_gian (time, monotonic, sleep)'],
  ['path', 'Module: path / đường_dẫn (join, basename, dirname, extname)'],
  ['itertools', 'Module: itertools (chain, islice, repeat, zip_longest, accumulate)'],
  ['functools', 'Module: functools (reduce, partial)'],
  ['statistics', 'Module: statistics / thống_kê (mean, median, variance, stdev)'],
  ['collections', 'Module: collections / bộ_sưu_tập (Counter)'],
  ['re', 'Module: re / biểu_thức (match, search, findall, sub, split)'],
  ['random', 'Module: random / ngẫu_nhiên (seed, random, randint, choice, shuffle, sample)'],
  ['reduce', 'functools.reduce(fn, iterable[, initial])'],
  ['partial', 'functools.partial(fn, *args, **kwargs)'],
  ['mean', 'statistics.mean(data) -> float'],
  ['median', 'statistics.median(data) -> float'],
  ['variance', 'statistics.variance(data) -> float'],
  ['stdev', 'statistics.stdev(data) -> float'],
  ['Counter', 'collections.Counter(iterable) -> dict'],
  ['findall', 're.findall(pattern, string) -> list[str]'],
  ['randint', 'random.randint(a, b) -> int'],
  ['choice', 'random.choice(seq) -> item'],
].map(([label, detail]) => ({ label, kind: label[0] === label[0].toLowerCase() ? 9 : 7, detail }));

const SEMANTIC_TOKEN_TYPES = ['keyword', 'function', 'class', 'variable', 'string', 'number', 'comment', 'operator'];
const SEMANTIC_TOKEN_MODIFIERS = ['declaration'];

function collectDefinitionsFallback(tokens, source, uri) {
  const defs = new Map();
  const defKinds = new Map();
  const addDef = (name, span, kind = 'variable') => {
    if (!defs.has(name)) defs.set(name, []);
    defs.get(name).push({
      uri,
      span,
      range: { start: position(span, source), end: position(span, source, true) },
      kind,
    });
    if (!defKinds.has(name)) defKinds.set(name, kind);
  };
  for (let i = 0; i < tokens.length; i++) {
    const tok = tokens[i];
    const next = tokens[i + 1];
    if (tok.type === 'KW' && (tok.value === 'def' || tok.value === 'class') && next?.type === 'NAME') {
      addDef(next.value, next.span, tok.value === 'class' ? 'class' : 'function');
      if (tok.value === 'def') {
        let j = i + 2;
        if (tokens[j]?.type === 'OP' && tokens[j]?.value === '(') {
          let depth = 1;
          j++;
          while (j < tokens.length && depth > 0) {
            const p = tokens[j];
            if (p.type === 'OP' && p.value === '(') depth++;
            else if (p.type === 'OP' && p.value === ')') depth--;
            else if (depth === 1 && p.type === 'NAME' && (tokens[j - 1]?.value === '(' || tokens[j - 1]?.value === ',' || tokens[j - 1]?.value === '*' || tokens[j - 1]?.value === '**')) {
              addDef(p.value, p.span, 'variable');
            }
            j++;
          }
        }
      }
      continue;
    }
    if (tok.type === 'KW' && tok.value === 'const' && next?.type === 'NAME') {
      addDef(next.value, next.span, 'variable');
      continue;
    }
    if (tok.type === 'KW' && tok.value === 'for' && next?.type === 'NAME') {
      addDef(next.value, next.span, 'variable');
      continue;
    }
    if (tok.type === 'NAME' && next?.type === 'OP' && next.value === '=') {
      const prev = tokens[i - 1];
      if (!prev || ['NEWLINE', 'INDENT', 'DEDENT', 'SEMI'].includes(prev.type) || (prev.type === 'KW' && prev.value === 'const')) {
        addDef(tok.value, tok.span, 'variable');
      }
    }
  }
  return { defs, defKinds, scopeTree: null };
}

function findNameSpan(tokens, name, minOffset = 0, maxOffset = Infinity) {
  if (!name) return null;
  for (const tok of tokens) {
    if (tok.type === 'NAME' && tok.value === name && tok.span.offset >= minOffset && tok.span.endOffset <= maxOffset) {
      return tok.span;
    }
  }
  for (const tok of tokens) {
    if (tok.type === 'NAME' && tok.value === name && tok.span.offset >= minOffset) {
      return tok.span;
    }
  }
  return null;
}

function maxEndOffset(node, fallback = 0) {
  let max = node?.span?.endOffset ?? fallback;
  if (!node || typeof node !== 'object') return max;
  if (Array.isArray(node)) {
    for (const item of node) max = Math.max(max, maxEndOffset(item, max));
    return max;
  }
  for (const [k, v] of Object.entries(node)) {
    if (k === 'span' || k === 'type') continue;
    if (v && typeof v === 'object') max = Math.max(max, maxEndOffset(v, max));
  }
  return max;
}

function buildScopeModel(source, uri, tokens) {
  let ast;
  try {
    ast = parse(source, uri);
  } catch {
    return collectDefinitionsFallback(tokens, source, uri);
  }

  const allScopes = [];
  const defKinds = new Map();
  const flatDefs = new Map();
  const occurrences = []; // { name, span, scope, isDecl, defEntry, attrTargetClass }
  const symbols = [];

  const makeScope = (kind, span, parent = null, extra = {}) => {
    const scope = {
      kind,
      startOffset: span?.offset ?? 0,
      endOffset: span?.endOffset ?? source.length,
      parent,
      children: [],
      defs: new Map(), // name -> DefEntry
      globals: new Set(),
      nonlocals: new Set(),
      classAttrs: new Map(), // attrName -> DefEntry
      varTypes: new Map(), // varName -> className
      ...extra,
    };
    if (parent) parent.children.push(scope);
    allScopes.push(scope);
    return scope;
  };

  const moduleScope = makeScope('module', { offset: 0, endOffset: source.length }, null);

  const findTargetScope = (scope, name) => {
    if (scope.globals.has(name)) return moduleScope;
    if (scope.nonlocals.has(name)) {
      let cur = scope.parent;
      while (cur && cur !== moduleScope) {
        if (cur.defs.has(name)) return cur;
        cur = cur.parent;
      }
    }
    return scope;
  };

  const declare = (scope, name, span, kind = 'variable', detail = null) => {
    if (!name || !span) return null;
    const targetScope = findTargetScope(scope, name);
    if (targetScope.defs.has(name)) {
      const existing = targetScope.defs.get(name);
      occurrences.push({ name, span, scope, isDecl: false, defEntry: existing });
      return existing;
    }
    const entry = {
      name,
      kind,
      uri,
      span,
      range: { start: position(span, source), end: position(span, source, true) },
      detail: detail ?? `${kind} ${name}`,
      scope: targetScope,
    };
    targetScope.defs.set(name, entry);
    if (!flatDefs.has(name)) flatDefs.set(name, []);
    flatDefs.get(name).push(entry);
    if (!defKinds.has(name)) defKinds.set(name, kind === 'parameter' ? 'variable' : kind);
    occurrences.push({ name, span, scope, isDecl: true, defEntry: entry });
    return entry;
  };

  const resolveVarType = (scope, name) => {
    let cur = scope;
    while (cur) {
      if (cur.varTypes.has(name)) return cur.varTypes.get(name);
      if (cur.defs.has(name)) return null;
      cur = cur.parent;
    }
    return null;
  };

  const resolveInScope = (scope, name) => {
    let cur = scope;
    while (cur) {
      if (cur.defs.has(name)) return cur.defs.get(name);
      cur = cur.parent;
    }
    return null;
  };

  const bindTarget = (target, scope, kind = 'variable') => {
    if (!target) return;
    if (target.type === 'Name') {
      declare(scope, target.name, target.span, kind);
    } else if (target.type === 'Tuple' || target.type === 'List' || target.type === 'Starred') {
      if (target.value) bindTarget(target.value, scope, kind);
      for (const el of target.elements || []) bindTarget(el, scope, kind);
    } else if (target.type === 'Attribute') {
      visitExpr(target.target, scope);
      if (target.target?.type === 'Name' && (target.target.name === 'self' || target.target.name === 'tự')) {
        let cur = scope;
        while (cur && cur.kind !== 'class') cur = cur.parent;
        if (cur && target.span) {
          const attrSpan = findNameSpan(tokens, target.name, target.span.offset, target.span.endOffset) ?? target.span;
          const entry = {
            name: target.name,
            kind: 'attribute',
            uri,
            span: attrSpan,
            range: { start: position(attrSpan, source), end: position(attrSpan, source, true) },
            detail: `attribute ${cur.className}.${target.name}`,
            scope: cur,
          };
          if (!cur.classAttrs.has(target.name)) cur.classAttrs.set(target.name, entry);
          occurrences.push({ name: target.name, span: attrSpan, scope, isDecl: true, defEntry: cur.classAttrs.get(target.name), isAttr: true });
        }
      }
    } else if (target.type === 'Subscript') {
      visitExpr(target.target, scope);
      visitExpr(target.index, scope);
    }
  };

  const bindPattern = (pat, scope) => {
    if (!pat || typeof pat !== 'object') return;
    if (pat.type === 'MatchCapture' && pat.name) {
      declare(scope, pat.name, pat.span, 'variable');
      return;
    }
    if (pat.type === 'MatchAs' && pat.name) {
      const sp = findNameSpan(tokens, pat.name, pat.span?.offset ?? 0, pat.span?.endOffset ?? source.length) ?? pat.span;
      declare(scope, pat.name, sp, 'variable');
    }
    for (const val of Object.values(pat)) {
      if (Array.isArray(val)) val.forEach(item => bindPattern(item, scope));
      else if (val && typeof val === 'object' && val.type) bindPattern(val, scope);
    }
  };

  const visitExpr = (expr, scope) => {
    if (!expr || typeof expr !== 'object') return;
    if (Array.isArray(expr)) { expr.forEach(item => visitExpr(item, scope)); return; }
    switch (expr.type) {
      case 'Name': {
        occurrences.push({ name: expr.name, span: expr.span, scope, isDecl: false, defEntry: null });
        return;
      }
      case 'Attribute': {
        visitExpr(expr.target, scope);
        if (expr.span) {
          const attrSpan = findNameSpan(tokens, expr.name, expr.span.offset, expr.span.endOffset);
          if (attrSpan) {
            occurrences.push({ name: expr.name, span: attrSpan, scope, isDecl: false, defEntry: null, isAttr: true, attrTarget: expr.target });
          }
        }
        return;
      }
      case 'Lambda': {
        const lamScope = makeScope('lambda', expr.span, scope);
        for (const p of expr.params || []) {
          if (p.defaultValue) visitExpr(p.defaultValue, scope);
          const pSpan = p.span ?? findNameSpan(tokens, p.name, expr.span?.offset ?? 0, expr.span?.endOffset ?? source.length);
          declare(lamScope, p.name, pSpan, 'parameter', `parameter ${p.name}`);
        }
        visitExpr(expr.value, lamScope);
        return;
      }
      case 'Comprehension': {
        const compScope = makeScope('comprehension', expr.span, scope);
        for (const clause of expr.clauses || []) {
          visitExpr(clause.iter, clause === expr.clauses[0] ? scope : compScope);
          bindTarget(clause.target, compScope, 'variable');
          for (const cond of clause.conditions || []) visitExpr(cond, compScope);
        }
        if (expr.key) visitExpr(expr.key, compScope);
        visitExpr(expr.element, compScope);
        return;
      }
      default: {
        for (const [k, v] of Object.entries(expr)) {
          if (k === 'span' || k === 'type') continue;
          if (v && typeof v === 'object') visitExpr(v, scope);
        }
      }
    }
  };

  const visitBlock = (stmts, scope) => {
    for (const stmt of stmts || []) visitStmt(stmt, scope);
  };

  const visitStmt = (stmt, scope) => {
    if (!stmt || typeof stmt !== 'object') return;
    switch (stmt.type) {
      case 'Pass':
      case 'Break':
      case 'Continue':
        return;
      case 'Global':
        for (const n of stmt.names || []) scope.globals.add(typeof n === 'string' ? n : n.name);
        return;
      case 'Nonlocal':
        for (const n of stmt.names || []) scope.nonlocals.add(typeof n === 'string' ? n : n.name);
        return;
      case 'Import': {
        for (const imp of stmt.imports || []) {
          const bound = imp.alias || imp.module.split('.')[0];
          const sp = imp.span ?? findNameSpan(tokens, bound, stmt.span?.offset ?? 0, stmt.span?.endOffset ?? source.length);
          declare(scope, bound, sp, 'import', `module ${imp.module}`);
        }
        return;
      }
      case 'FromImport': {
        for (const item of stmt.names || []) {
          if (item.name === '*') continue;
          const bound = item.alias || item.name;
          const sp = item.span ?? findNameSpan(tokens, bound, stmt.span?.offset ?? 0, stmt.span?.endOffset ?? source.length);
          declare(scope, bound, sp, 'import', `from ${stmt.module} import ${item.name}`);
        }
        return;
      }
      case 'Assign': {
        visitExpr(stmt.value, scope);
        for (const t of stmt.targets || []) bindTarget(t, scope, 'variable');
        if (stmt.targets?.length === 1 && stmt.targets[0]?.type === 'Name') {
          const tName = stmt.targets[0].name;
          const targetScope = findTargetScope(scope, tName);
          if (stmt.value?.type === 'Call' && stmt.value.callee?.type === 'Name') {
            targetScope.varTypes.set(tName, stmt.value.callee.name);
          } else {
            targetScope.varTypes.delete(tName);
          }
        }
        return;
      }
      case 'AugAssign': {
        visitExpr(stmt.target, scope);
        visitExpr(stmt.value, scope);
        return;
      }
      case 'Expr':
      case 'Expression':
      case 'Return':
      case 'Raise':
      case 'Yield':
        visitExpr(stmt.value, scope);
        return;
      case 'Assert':
        visitExpr(stmt.test, scope);
        visitExpr(stmt.message, scope);
        return;
      case 'Delete':
        for (const t of stmt.targets || []) visitExpr(t, scope);
        return;
      case 'If': {
        for (const br of stmt.branches || []) {
          visitExpr(br.test, scope);
          visitBlock(br.body, scope);
        }
        visitBlock(stmt.otherwise, scope);
        return;
      }
      case 'While': {
        visitExpr(stmt.test, scope);
        visitBlock(stmt.body, scope);
        visitBlock(stmt.otherwise, scope);
        return;
      }
      case 'For': {
        visitExpr(stmt.iterable, scope);
        bindTarget(stmt.target, scope, 'variable');
        visitBlock(stmt.body, scope);
        visitBlock(stmt.otherwise, scope);
        return;
      }
      case 'With': {
        const bodyStart = stmt.body?.[0]?.span?.offset ?? source.length;
        for (const item of stmt.items || []) {
          visitExpr(item.context, scope);
          if (item.target) {
            const minOff = item.context?.span?.endOffset ?? stmt.span?.offset ?? 0;
            const sp = findNameSpan(tokens, item.target, minOff, bodyStart);
            if (sp) declare(scope, item.target, sp, 'variable');
          }
        }
        visitBlock(stmt.body, scope);
        return;
      }
      case 'Try': {
        visitBlock(stmt.body, scope);
        for (const h of stmt.handlers || []) {
          if (h.type) visitExpr(h.type, scope);
          if (h.name) {
            const sp = findNameSpan(tokens, h.name, h.span?.offset ?? stmt.span?.offset ?? 0, h.span?.endOffset ?? stmt.span?.endOffset ?? source.length);
            declare(scope, h.name, sp, 'variable');
          }
          visitBlock(h.body, scope);
        }
        visitBlock(stmt.otherwise, scope);
        visitBlock(stmt.final, scope);
        return;
      }
      case 'Match': {
        visitExpr(stmt.subject, scope);
        for (const c of stmt.cases || []) {
          bindPattern(c.pattern, scope);
          if (c.guard) visitExpr(c.guard, scope);
          visitBlock(c.body, scope);
        }
        return;
      }
      case 'Function': {
        for (const dec of stmt.decorators || []) visitExpr(dec, scope);
        const fnSpan = findNameSpan(tokens, stmt.name, stmt.span?.offset ?? 0, stmt.span?.endOffset ?? source.length);
        const paramNames = (stmt.params || []).map(p => p.name).join(', ');
        const fnEntry = declare(scope, stmt.name, fnSpan, 'function', `def ${stmt.name}(${paramNames})`);
        if (fnSpan) {
          const r = { start: position(fnSpan, source), end: position(fnSpan, source, true) };
          symbols.push({ name: stmt.name, kind: 12, range: r, selectionRange: r });
        }
        if (scope.kind === 'class' && fnEntry) {
          scope.classAttrs.set(stmt.name, fnEntry);
        }
        const fnScope = makeScope('function', { offset: stmt.span?.offset ?? 0, endOffset: maxEndOffset(stmt) }, scope, { fnName: stmt.name });
        for (const p of stmt.params || []) {
          if (p.defaultValue) visitExpr(p.defaultValue, scope);
          const pSpan = p.span ?? findNameSpan(tokens, p.name, stmt.span?.offset ?? 0, stmt.span?.endOffset ?? source.length);
          declare(fnScope, p.name, pSpan, 'parameter', `parameter ${p.name}`);
        }
        visitBlock(stmt.body, fnScope);
        return;
      }
      case 'Class': {
        for (const dec of stmt.decorators || []) visitExpr(dec, scope);
        for (const base of stmt.bases || []) visitExpr(base, scope);
        if (stmt.metaclass) visitExpr(stmt.metaclass, scope);
        const clsSpan = findNameSpan(tokens, stmt.name, stmt.span?.offset ?? 0, stmt.span?.endOffset ?? source.length);
        declare(scope, stmt.name, clsSpan, 'class', `class ${stmt.name}`);
        if (clsSpan) {
          const r = { start: position(clsSpan, source), end: position(clsSpan, source, true) };
          symbols.push({ name: stmt.name, kind: 5, range: r, selectionRange: r });
        }
        const clsScope = makeScope('class', { offset: stmt.span?.offset ?? 0, endOffset: maxEndOffset(stmt) }, scope, { className: stmt.name });
        visitBlock(stmt.body, clsScope);
        return;
      }
      default: {
        for (const [k, v] of Object.entries(stmt)) {
          if (k === 'span' || k === 'type') continue;
          if (Array.isArray(v)) visitBlock(v, scope);
          else if (v && typeof v === 'object' && v.type) visitExpr(v, scope);
        }
      }
    }
  };

  visitBlock(ast.body, moduleScope);

  // Resolve all non-declaration occurrences to their lexical definition
  const byOffset = new Map();
  for (const occ of occurrences) {
    if (!occ.span) continue;
    if (!occ.defEntry) {
      if (occ.isAttr) {
        // Resolve attribute on self/tự or known class instance
        let cur = occ.scope;
        let clsScope = null;
        if (occ.attrTarget?.type === 'Name' && (occ.attrTarget.name === 'self' || occ.attrTarget.name === 'tự')) {
          while (cur && cur.kind !== 'class') cur = cur.parent;
          clsScope = cur;
        } else {
          if (occ.attrTarget?.type === 'Name') {
            const varName = occ.attrTarget.name;
            const inferredClass = resolveVarType(occ.scope, varName) ?? varName;
            clsScope = allScopes.find(s => s.kind === 'class' && s.className === inferredClass) ?? null;
          }
          if (!clsScope) {
            clsScope = allScopes.find(s => s.kind === 'class' && s.classAttrs.has(occ.name)) ?? null;
          }
        }
        if (clsScope && clsScope.classAttrs.has(occ.name)) {
          occ.defEntry = clsScope.classAttrs.get(occ.name);
        }
      } else {
        occ.defEntry = resolveInScope(occ.scope, occ.name);
      }
    }
    byOffset.set(occ.span.offset, occ);
  }

  const scopeAtOffset = (at) => {
    let best = moduleScope;
    for (const s of allScopes) {
      if (s.startOffset <= at && at <= s.endOffset && (s.endOffset - s.startOffset) <= (best.endOffset - best.startOffset)) {
        best = s;
      }
    }
    return best;
  };

  const visibleDefsAt = (at) => {
    const items = [];
    const seen = new Set();
    let cur = scopeAtOffset(at);
    while (cur) {
      for (const [name, entry] of cur.defs) {
        if (!seen.has(name)) {
          seen.add(name);
          items.push({ label: name, kind: entry.kind === 'function' ? 3 : entry.kind === 'class' ? 7 : 6, detail: entry.detail });
        }
      }
      cur = cur.parent;
    }
    return items;
  };

  return {
    defs: flatDefs,
    defKinds,
    symbols,
    occurrences,
    byOffset,
    visibleDefsAt,
    scopeTree: moduleScope,
  };
}

function buildSemanticTokens(tokens, source, defKinds, byOffset = null) {
  const data = [];
  let prevLine = 0;
  let prevChar = 0;
  for (const tok of tokens) {
    let typeIdx = -1;
    const modMask = 0;
    if (tok.type === 'KW') typeIdx = 0;
    else if (tok.type === 'NAME') {
      const occ = byOffset?.get(tok.span?.offset);
      const kind = occ?.defEntry?.kind ?? defKinds.get(tok.value);
      typeIdx = kind === 'function' ? 1 : kind === 'class' ? 2 : 3;
    } else if (tok.type === 'STRING' || tok.type === 'FSTRING') typeIdx = 4;
    else if (tok.type === 'NUMBER') typeIdx = 5;
    else if (tok.type === 'OP') typeIdx = 7;
    if (typeIdx < 0 || !tok.span) continue;
    const start = position(tok.span, source);
    const end = position(tok.span, source, true);
    if (start.line !== end.line) continue;
    const length = end.character - start.character;
    if (length <= 0) continue;
    const deltaLine = start.line - prevLine;
    const deltaChar = deltaLine === 0 ? start.character - prevChar : start.character;
    data.push(deltaLine, deltaChar, length, typeIdx, modMask);
    prevLine = start.line;
    prevChar = start.character;
  }
  return { data };
}

export class KynLSP {
  constructor(output = process.stdout, onExit = () => {}) {
    this.output = output;
    this.onExit = onExit;
    this.buffer = Buffer.alloc(0);
    this.documents = new Map();
    this.shutdown = false;
    this.initialized = false;
    const baseCompletions = [
      ...LANGUAGE_KEYWORDS.map(label => ({ label, kind: 14, detail: 'Từ khóa Kyn' })),
      ...Object.keys(createBuiltins({ stdout: () => {} })).filter(name => !name.startsWith('__')).map(label => ({ label, kind: 3, detail: 'Hàm chuẩn Kyn' })),
      ...STDLIB_COMPLETIONS,
    ];
    const seenLabels = new Set();
    this.completions = baseCompletions.filter(item => !seenLabels.has(item.label) && seenLabels.add(item.label));
  }

  send(message) {
    const body = Buffer.from(JSON.stringify({ jsonrpc: '2.0', ...message }), 'utf8');
    this.output.write(Buffer.concat([Buffer.from(`Content-Length: ${body.length}\r\n\r\n`, 'ascii'), body]));
  }

  receive(data) {
    this.buffer = Buffer.concat([this.buffer, data]);
    while (this.buffer.length) {
      const separator = this.buffer.indexOf('\r\n\r\n');
      if (separator === -1) {
        if (this.buffer.length > 8192) { this.buffer = Buffer.alloc(0); this.send({ id: null, error: { code: -32600, message: 'Header LSP quá lớn.' } }); }
        return;
      }
      const header = this.buffer.subarray(0, separator).toString('ascii');
      const lengths = [...header.matchAll(/^Content-Length:\s*([0-9]+)\s*$/gimu)];
      const size = lengths.length === 1 ? Number(lengths[0][1]) : NaN;
      if (!Number.isSafeInteger(size) || size < 0 || size > MAX_MESSAGE || separator > 8192) {
        this.buffer = Buffer.alloc(0);
        this.send({ id: null, error: { code: -32600, message: 'Content-Length LSP không hợp lệ.' } });
        return;
      }
      if (this.buffer.length < separator + 4 + size) return;
      const content = this.buffer.subarray(separator + 4, separator + 4 + size);
      this.buffer = this.buffer.subarray(separator + 4 + size);
      let request;
      try { request = JSON.parse(content.toString('utf8')); } catch {
        this.send({ id: null, error: { code: -32700, message: 'JSON không hợp lệ.' } });
        continue;
      }
      this.handle(request);
    }
  }

  publish(uri) {
    const document = this.documents.get(uri);
    if (!document) return;
    const diagnostics = [];
    try { compile(document.text, uri); } catch (error) {
      const span = error.span;
      const start = span ? position(span, document.text) : { line: 0, character: 0 };
      const end = span ? position(span, document.text, true) : start;
      diagnostics.push({ range: { start, end }, severity: 1, code: error.code ?? 'E_COMPILE', source: 'kyn', message: error.message });
    }
    this.send({ method: 'textDocument/publishDiagnostics', params: { uri, version: document.version, diagnostics } });
  }

  handle(request) {
    if (!request || request.jsonrpc !== '2.0' || typeof request.method !== 'string' || (Object.hasOwn(request, 'id') && typeof request.id !== 'string' && typeof request.id !== 'number' && request.id !== null)) {
      this.send({ id: request?.id ?? null, error: { code: -32600, message: 'Yêu cầu JSON-RPC không hợp lệ.' } });
      return;
    }
    const { method, params = {}, id } = request;
    const respond = result => { if (id !== undefined) this.send({ id, result }); };
    const reject = (code, message) => { if (id !== undefined) this.send({ id, error: { code, message } }); };
    try {
      if (method === 'initialize') {
        if (this.initialized) { reject(-32600, 'Đã khởi tạo máy chủ.'); return; }
        this.initialized = true;
        respond({ capabilities: { positionEncoding: 'utf-16', textDocumentSync: { openClose: true, change: 2 }, completionProvider: {}, hoverProvider: true, documentSymbolProvider: true, documentFormattingProvider: true, definitionProvider: true, referencesProvider: true, semanticTokensProvider: { legend: { tokenTypes: SEMANTIC_TOKEN_TYPES, tokenModifiers: SEMANTIC_TOKEN_MODIFIERS }, full: true } }, serverInfo: { name: 'Kyn independent LSP', version: VERSION } });
        return;
      }
      if (method === 'exit') { this.onExit(this.shutdown ? 0 : 1); return; }
      if (!this.initialized) { reject(-32002, 'Máy chủ chưa được khởi tạo.'); return; }
      if (method === 'shutdown') { this.shutdown = true; respond(null); return; }
      if (this.shutdown) { reject(-32600, 'Máy chủ đã shutdown.'); return; }
      if (['initialized', '$/cancelRequest', '$/setTrace'].includes(method)) return;
      if (method === 'textDocument/didOpen') {
        const document = params.textDocument;
        if (typeof document?.uri !== 'string' || typeof document.text !== 'string' || Buffer.byteLength(document.text) > MAX_MESSAGE / 2) throw new Error('Tài liệu không hợp lệ hoặc quá lớn.');
        this.documents.set(document.uri, { text: document.text, version: document.version });
        this.publish(document.uri);
        return;
      }
      const uri = params.textDocument?.uri;
      const document = this.documents.get(uri);
      if (method === 'textDocument/didClose') {
        this.documents.delete(uri);
        this.send({ method: 'textDocument/publishDiagnostics', params: { uri, diagnostics: [] } });
        return;
      }
      if (!document) { reject(-32602, 'Tài liệu chưa mở.'); return; }
      if (method === 'textDocument/didChange') {
        if (!Array.isArray(params.contentChanges)) throw new Error('contentChanges phải là mảng.');
        if (document.version !== undefined && params.textDocument.version <= document.version) return;
        let source = document.text;
        for (const change of params.contentChanges) {
          if (typeof change.text !== 'string') throw new Error('Nội dung thay đổi không hợp lệ.');
          if (!change.range) source = change.text;
          else {
            const start = offset(source, change.range.start);
            const end = offset(source, change.range.end);
            if (end < start) throw new Error('Range bị đảo ngược.');
            source = source.slice(0, start) + change.text + source.slice(end);
          }
          if (Buffer.byteLength(source) > MAX_MESSAGE / 2) throw new Error('Tài liệu quá lớn.');
        }
        this.documents.set(uri, { text: source, version: params.textDocument.version });
        this.publish(uri);
        return;
      }
      let tokens;
      try { tokens = lex(document.text, uri); } catch { tokens = []; }
      const model = buildScopeModel(document.text, uri, tokens);

      if (method === 'textDocument/completion') {
        let localItems = [];
        if (model.visibleDefsAt && params.position) {
          try {
            const at = offset(document.text, params.position);
            localItems = model.visibleDefsAt(at);
          } catch { localItems = []; }
        }
        const seen = new Set(localItems.map(i => i.label));
        const merged = [...localItems, ...this.completions.filter(i => !seen.has(i.label))];
        respond({ isIncomplete: false, items: merged });
        return;
      }
      if (method === 'textDocument/hover') {
        const at = offset(document.text, params.position);
        const token = tokens.find(item => item.span.offset <= at && at < item.span.endOffset);
        if (!token || !['NAME', 'KW'].includes(token.type)) { respond(null); return; }
        const label = document.text.slice(token.span.offset, token.span.endOffset);
        const builtin = this.completions.find(item => item.label === label);
        const occ = model.byOffset?.get(token.span.offset);
        if (occ?.defEntry) {
          const detail = (occ.defEntry.kind === 'import' && builtin) ? builtin.detail : occ.defEntry.detail;
          respond({
            contents: { kind: 'plaintext', value: `${label}: ${detail}` },
            range: { start: position(token.span, document.text), end: position(token.span, document.text, true) },
          });
          return;
        }
        respond({ contents: { kind: 'plaintext', value: builtin ? `${label}: ${builtin.detail}${token.type === 'KW' ? ` (${token.value})` : ''}` : `${label}: định danh Kyn` }, range: { start: position(token.span, document.text), end: position(token.span, document.text, true) } });
        return;
      }
      if (method === 'textDocument/documentSymbol') {
        if (model.symbols?.length) {
          respond(model.symbols);
          return;
        }
        const symbols = [];
        for (let index = 0; index < tokens.length - 1; index++) {
          const token = tokens[index];
          const next = tokens[index + 1];
          if (token.type !== 'KW' || !['def', 'class'].includes(token.value) || next.type !== 'NAME') continue;
          const range = { start: position(next.span, document.text), end: position(next.span, document.text, true) };
          symbols.push({ name: next.value, kind: token.value === 'class' ? 5 : 12, range, selectionRange: range });
        }
        respond(symbols);
        return;
      }
      if (method === 'textDocument/definition') {
        const at = offset(document.text, params.position);
        const token = tokens.find(item => item.span.offset <= at && at < item.span.endOffset);
        if (!token || token.type !== 'NAME') { respond(null); return; }
        const occ = model.byOffset?.get(token.span.offset);
        if (occ?.defEntry) {
          respond([{ uri: occ.defEntry.uri, range: occ.defEntry.range }]);
          return;
        }
        if (model.scopeTree) {
          respond(null);
          return;
        }
        const matches = model.defs.get(token.value) ?? [];
        if (!matches.length) { respond(null); return; }
        respond(matches.map(m => ({ uri: m.uri, range: m.range })));
        return;
      }
      if (method === 'textDocument/references') {
        const at = offset(document.text, params.position);
        const token = tokens.find(item => item.span.offset <= at && at < item.span.endOffset);
        if (!token || token.type !== 'NAME') { respond([]); return; }
        const includeDecl = params.context?.includeDeclaration !== false;
        const occ = model.byOffset?.get(token.span.offset);
        if (occ?.defEntry && model.occurrences) {
          const targetDef = occ.defEntry;
          const refs = model.occurrences
            .filter(item => item.defEntry === targetDef && (includeDecl || !item.isDecl))
            .map(item => ({ uri, range: { start: position(item.span, document.text), end: position(item.span, document.text, true) } }));
          respond(refs);
          return;
        }
        const declOffsets = new Set((model.defs.get(token.value) ?? []).map(d => d.span.offset));
        const refs = tokens
          .filter(item => item.type === 'NAME' && item.value === token.value && (includeDecl || !declOffsets.has(item.span.offset)))
          .map(item => ({ uri, range: { start: position(item.span, document.text), end: position(item.span, document.text, true) } }));
        respond(refs);
        return;
      }
      if (method === 'textDocument/semanticTokens/full') {
        respond(buildSemanticTokens(tokens, document.text, model.defKinds, model.byOffset));
        return;
      }
      if (method === 'textDocument/formatting') {
        const formatted = formatSource(document.text);
        if (formatted === document.text) { respond([]); return; }
        const NL = String.fromCharCode(10);
        const lines = document.text.split(NL);
        const endLine = lines.length;
        respond([{
          range: { start: { line: 0, character: 0 }, end: { line: endLine, character: 0 } },
          newText: formatted,
        }]);
        return;
      }
      reject(-32601, `Phương thức LSP chưa được hỗ trợ: ${method}`);
    } catch (error) {
      reject(-32602, error instanceof Error ? error.message : 'Tham số LSP không hợp lệ.');
    }
  }
}

export function startLSP(input = process.stdin, output = process.stdout) {
  const server = new KynLSP(output, code => {
    input.pause();
    input.removeListener('data', listener);
    input.unref?.();
    process.exitCode = code;
  });
  const listener = data => server.receive(data);
  input.on('data', listener);
  return server;
}
