export const FUNCTION_AST = new WeakMap();
import { parse } from './parser.mjs';
import { KynError } from './diagnostics.mjs';
import { OPCODES, chunk } from './protocol.mjs';

const VALID_OPCODES = new Set(OPCODES);

function targetNames(target, result = []) {
  if (target.type === 'Name') result.push(target.name);
  else if (target.type === 'Starred') targetNames(target.value, result);
  else if (target.type === 'Tuple' || target.type === 'List') target.elements.forEach(item => targetNames(item, result));
  return result;
}

function walkStatements(body, visit) {
  for (const statement of body) {
    visit(statement);
    switch (statement.type) {
      case 'If':
        statement.branches.forEach(branch => walkStatements(branch.body, visit));
        walkStatements(statement.otherwise, visit);
        break;
      case 'While': case 'For':
        walkStatements(statement.body, visit);
        walkStatements(statement.otherwise, visit);
        break;
      case 'Try':
        walkStatements(statement.body, visit);
        statement.handlers.forEach(handler => walkStatements(handler.body, visit));
        if (statement.otherwise) walkStatements(statement.otherwise, visit);
        if (statement.final) walkStatements(statement.final, visit);
        break;
      case 'With': walkStatements(statement.body, visit); break;
      case 'Match': statement.cases.forEach(c => walkStatements(c.body, visit)); break;
    }
  }
}

function scopeAccesses(body) {
  const first = new Map();
  const record = (name, span) => {
    if (span && (!first.has(name) || span.offset < first.get(name).offset)) first.set(name, span);
  };
  const expression = value => {
    if (!value || typeof value !== 'object') return;
    if (value.type === 'Name') { record(value.name, value.span); return; }
    if (value.type === 'Lambda') { value.params.forEach(param => expression(param.defaultValue)); return; }
    if (value.type === 'Comprehension') { expression(value.clauses[0]?.iter); return; }
    for (const [key, item] of Object.entries(value)) if (key !== 'span') expression(item);
  };
  walkStatements(body, statement => {
    switch (statement.type) {
      case 'Global': case 'Nonlocal': case 'Pass': case 'Break': case 'Continue': return;
      case 'Function': case 'Class':
        record(statement.name, statement.span);
        statement.decorators.forEach(expression);
        if (statement.type === 'Function') statement.params.forEach(param => expression(param.defaultValue));
        else statement.bases.forEach(expression);
        return;
      case 'If': statement.branches.forEach(branch => expression(branch.test)); return;
      case 'While': expression(statement.test); return;
      case 'For': expression(statement.target); expression(statement.iterable); return;
      case 'Try':
        statement.handlers.forEach(handler => {
          expression(handler.type);
          if (handler.name) record(handler.name, handler.type?.span ?? handler.body[0]?.span);
        });
        return;
      case 'With':
        statement.items.forEach(item => { expression(item.context); if (item.target) record(item.target, statement.span); });
        return;
      case 'Match': {
        const recPat = (pat) => {
          if (!pat) return;
          if (pat.type === 'MatchCapture') record(pat.name, pat.span);
          else if (pat.type === 'MatchOr') pat.patterns.forEach(recPat);
          else if (pat.type === 'MatchSeq') pat.elements.forEach(recPat);
          else if (pat.type === 'MatchMap') pat.entries.forEach(e => recPat(e.pattern));
        };
        expression(statement.subject);
        statement.cases.forEach(c => { recPat(c.pattern); if (c.guard) expression(c.guard); });
        return;
      }
      case 'Import':
        statement.imports.forEach(item => record(item.alias ?? item.module.split('.')[0], statement.span)); return;
      case 'FromImport':
        statement.names.forEach(item => { if (item.name !== '*') record(item.alias ?? item.name, statement.span); }); return;
    }
    for (const [key, value] of Object.entries(statement)) if (key !== 'span') expression(value);
  });
  return first;
}

export class Compiler {
  constructor(filename = '<string>') {
    this.filename = filename;
    this.serial = 0;
    this.scope = null;
    this.instructions = [];
    this.loops = [];
    this.globalGetters = new Map();
    this.errorBindings = null;
  }

  error(message, value) { throw new KynError('SyntaxError', message, value?.span); }
  temp(label = 'tmp') { return `\u0000kyn:${label}:${this.serial++}`; }
  emit(op, arg = null, span = null) {
    if (!VALID_OPCODES.has(op)) throw new Error(`Unknown bytecode opcode: ${op}`);
    this.instructions.push({ op, arg, span });
    return this.instructions.length - 1;
  }
  patch(index, destination = this.instructions.length) { this.instructions[index].arg = destination; }

  makeScope(kind, body, params = []) {
    const scope = { kind, parent: this.scope, locals: new Set(params.map(param => param.name)), globals: new Set(), nonlocals: new Set(), control: null,
      parameters: new Set(params.map(param => param.name)), constants: new Set(), flags: new Map() };
    walkStatements(body, statement => {
      if ((statement.type === 'Try' || statement.type === 'With') && !scope.control) {
        scope.control = { kind: this.temp('control-kind'), target: this.temp('control-target'), value: this.temp('control-value'), owner: null };
      }
      if (statement.type === 'Global' || statement.type === 'Nonlocal') {
        const destination = statement.type === 'Global' ? scope.globals : scope.nonlocals;
        for (const name of statement.names) destination.add(name);
      }
      if (statement.type === 'Assign') statement.targets.forEach(target => targetNames(target).forEach(name => {
        scope.locals.add(name);
        if (statement.constant) scope.constants.add(name);
      }));
      if (statement.type === 'AugAssign' || statement.type === 'Delete') targetNames(statement.target).forEach(name => scope.locals.add(name));
      if (statement.type === 'Function' || statement.type === 'Class') scope.locals.add(statement.name);
      if (statement.type === 'For') targetNames(statement.target).forEach(name => scope.locals.add(name));
      if (statement.type === 'With') statement.items.forEach(item => { if (item.target) scope.locals.add(item.target); });
      if (statement.type === 'Try') statement.handlers.forEach(handler => { if (handler.name) scope.locals.add(handler.name); });
      if (statement.type === 'Import') statement.imports.forEach(item => scope.locals.add(item.alias ?? item.module.split('.')[0]));
      if (statement.type === 'FromImport') statement.names.forEach(item => { if (item.name !== '*') scope.locals.add(item.alias ?? item.name); });
      if (statement.type === 'Match') {
        const recPat = (pat) => {
          if (!pat) return;
          if (pat.type === 'MatchCapture') scope.locals.add(pat.name);
          else if (pat.type === 'MatchOr') pat.patterns.forEach(recPat);
          else if (pat.type === 'MatchSeq') pat.elements.forEach(recPat);
          else if (pat.type === 'MatchMap') pat.entries.forEach(e => recPat(e.pattern));
        };
        statement.cases.forEach(c => recPat(c.pattern));
      }
    });
    const parameterNames = new Set(params.map(param => param.name));
    const accesses = scopeAccesses(body);
    walkStatements(body, statement => {
      if (statement.type !== 'Global' && statement.type !== 'Nonlocal') return;
      for (const name of statement.names) {
        if (scope.globals.has(name) && scope.nonlocals.has(name)) this.error(`'${name}' không thể vừa global vừa nonlocal.`, statement);
        if (parameterNames.has(name)) this.error(`Tham số '${name}' không thể khai báo global/nonlocal.`, statement);
        if (accesses.has(name) && accesses.get(name).offset < statement.span.offset) this.error(`Tên '${name}' đã được dùng hoặc gán trước khai báo ${statement.type === 'Global' ? 'global' : 'nonlocal'}.`, statement);
        if (statement.type === 'Nonlocal') {
          if (kind === 'module') this.error('nonlocal không hợp lệ ở phạm vi mô-đun.', statement);
          let enclosing = scope.parent;
          while (enclosing && !(enclosing.kind === 'function' && enclosing.locals.has(name) && !enclosing.globals.has(name) && !enclosing.nonlocals.has(name))) enclosing = enclosing.parent;
          if (!enclosing) this.error(`Không tìm thấy biến '${name}' trong hàm bao ngoài cho nonlocal.`, statement);
        }
      }
    });
    for (const name of scope.globals) scope.locals.delete(name);
    for (const name of scope.nonlocals) scope.locals.delete(name);
    if (kind === 'function') for (const name of scope.locals) scope.flags.set(name, this.temp('bound'));
    return scope;
  }

  compile(source, filename = this.filename) {
    this.filename = filename;
    this.serial = 0;
    this.instructions = [];
    this.loops = [];
    this.scope = null;
    const ast = typeof source === 'string' ? parse(source, filename) : source;
    if (ast?.type !== 'Module') this.error('Compiler cần AST Module hợp lệ.', ast);
    this.scope = this.makeScope('module', ast.body);
    this.globalGetters = new Map();
    const collectGlobals = body => walkStatements(body, statement => {
      if (statement.type === 'Global') {
        for (const name of statement.names) if (!this.globalGetters.has(name)) this.globalGetters.set(name, this.temp('global-getter'));
      }
      if (statement.type === 'Function' || statement.type === 'Class') collectGlobals(statement.body);
    });
    collectGlobals(ast.body);
    this.errorBindings = null;
    const hasFunction = value => value && typeof value === 'object' &&
      (value.type === 'Function' || value.type === 'Lambda' || Object.entries(value).some(([key, item]) => key !== 'span' && hasFunction(item)));
    if (hasFunction(ast)) {
      this.errorBindings = { unbound: this.temp('unbound-error'), free: this.temp('free-error') };
      for (const [binding, name] of [[this.errorBindings.unbound, 'UnboundLocalError'], [this.errorBindings.free, 'NameError']]) {
        this.emit('LOAD', name, ast.span);
        this.emit('STORE', binding, ast.span);
      }
    }
    // The protocol has no LOAD_GLOBAL. A zero-argument getter captures the
    // module environment, so nested global reads cannot see enclosing locals.
    for (const [name, binding] of this.globalGetters) {
      const code = chunk(`<global:${name}>`, this.filename, [
        { op: 'LOAD', arg: name, span: ast.span }, { op: 'RETURN', arg: null, span: ast.span },
      ]);
      this.emit('MAKE_FUNCTION', { name: `<global:${name}>`, params: [], code }, ast.span);
      this.emit('STORE', binding, ast.span);
    }
    this.initializeControl(ast.span);
    this.statements(ast.body);
    this.clearControlBindings(ast.span);
    this.emit('HALT', null, ast.span);
    return chunk('<module>', filename, this.instructions);
  }

  inChunk(name, callback, { scope = this.scope, inheritLoops = true } = {}) {
    const previous = { instructions: this.instructions, scope: this.scope, loops: this.loops };
    this.instructions = [];
    this.scope = scope;
    this.loops = inheritLoops ? [...previous.loops] : [];
    try {
      callback();
      return chunk(name, this.filename, this.instructions);
    } finally {
      this.instructions = previous.instructions;
      this.scope = previous.scope;
      this.loops = previous.loops;
    }
  }

  expressionChunk(expression, name = '<expression>', scope = this.scope) {
    return this.inChunk(name, () => {
      this.expression(expression);
      this.emit('RETURN', null, expression.span);
    }, { scope, inheritLoops: false });
  }

  bodyChunk(body, name, skipOnLoopSignal = false) {
    return this.inChunk(name, () => {
      if (skipOnLoopSignal && this.scope.control) {
        this.emit('LOAD', this.scope.control.kind, body[0]?.span);
        const clear = this.emit('JUMP_IF_FALSE', null, body[0]?.span);
        this.emit('HALT', null, body[0]?.span);
        this.patch(clear);
      }
      this.statements(body);
      this.emit('HALT', null, body.at(-1)?.span);
    });
  }

  bindingScope(name) {
    let scope = this.scope;
    const skipClasses = scope.kind === 'function';
    while (scope) {
      if (skipClasses && scope.kind === 'class') { scope = scope.parent; continue; }
      if (scope.globals.has(name)) return null;
      if (scope.locals.has(name)) return scope;
      scope = scope.parent;
    }
    return null;
  }

  markBound(name, span, bound = true) {
    const scope = this.bindingScope(name);
    const flag = scope?.flags?.get(name);
    if (!flag) return;
    this.emit('CONST', bound, span);
    this.emit(scope === this.scope ? 'STORE' : 'STORE_NONLOCAL', flag, span);
  }

  initializeLocals(span) {
    for (const [name, flag] of this.scope.flags) {
      // Reserve closure cells using protocol primitives. The accompanying
      // bound bit distinguishes an uninitialized local from the value None.
      if (!this.scope.parameters.has(name) && !this.scope.constants.has(name)) {
        this.emit('CONST', null, span);
        this.emit('STORE', name, span);
      }
      this.emit('CONST', this.scope.parameters.has(name), span);
      this.emit('STORE', flag, span);
    }
  }

  storeName(name, span) {
    this.emit(this.scope.globals.has(name) ? 'STORE_GLOBAL' : this.scope.nonlocals.has(name) ? 'STORE_NONLOCAL' : 'STORE', name, span);
    this.markBound(name, span);
  }

  loadName(name, span) {
    let scope = this.scope;
    const skipClasses = scope.kind === 'function';
    while (scope) {
      if (skipClasses && scope.kind === 'class') { scope = scope.parent; continue; }
      if (scope.globals.has(name)) {
        const getter = this.globalGetters.get(name);
        this.emit('LOAD', getter, span);
        this.emit('CALL', [], span);
        return;
      }
      if (scope.locals.has(name)) {
        const flag = scope.flags?.get(name);
        if (flag) {
          this.emit('LOAD', flag, span);
          const initialized = this.emit('JUMP_IF_TRUE', null, span);
          this.emit('LOAD', scope === this.scope ? this.errorBindings.unbound : this.errorBindings.free, span);
          this.emit('CONST', scope === this.scope ? `Biến cục bộ '${name}' chưa được gán.` : `Biến tự do '${name}' chưa được gán trong hàm bao ngoài.`, span);
          this.emit('CALL', [{ kind: 'positional' }], span);
          this.emit('RAISE', 1, span);
          this.patch(initialized);
        }
        break;
      }
      scope = scope.parent;
    }
    this.emit('LOAD', name, span);
  }

  statements(body) { for (const statement of body) this.statement(statement); }

  statement(statement) {
    const span = statement.span;
    switch (statement.type) {
      case 'Pass': case 'Global': case 'Nonlocal': return;
      case 'Expr': this.expression(statement.value); this.emit('POP', null, span); return;
      case 'Assign': {
        if (statement.constant) {
          const names = statement.targets.flatMap(target => targetNames(target));
          if (new Set(names).size !== names.length) this.error('Tên hằng bị khai báo trùng trong mẫu tháo gói.', statement);
          const check = target => {
            if (target.type === 'Tuple' || target.type === 'List') return target.elements.forEach(check);
            if (target.type !== 'Name') this.error('const chỉ hỗ trợ tên hoặc mẫu tháo gói các tên.', target);
            if (this.scope.globals.has(target.name) || this.scope.nonlocals.has(target.name)) this.error('const không được khai báo qua global/nonlocal.', target);
          };
          statement.targets.forEach(check);
        }
        this.expression(statement.value);
        statement.targets.forEach((target, index) => {
          if (index < statement.targets.length - 1) this.emit('DUP', null, span);
          this.storeTarget(target, statement.constant);
        });
        return;
      }
      case 'AugAssign': this.augmented(statement); return;
      case 'Delete': this.deleteTarget(statement.target); return;
      case 'Return':
        if (this.scope.kind !== 'function') this.error('return chỉ hợp lệ bên trong hàm.', statement);
        if (statement.value) this.expression(statement.value);
        else this.emit('CONST', null, span);
        if (this.scope.control && this.scope.control.owner !== this.instructions) {
          this.emit('STORE', this.scope.control.value, span);
          this.emit('CONST', 3n, span);
          this.emit('STORE', this.scope.control.kind, span);
          this.emit('HALT', null, span);
        } else this.emit('RETURN', null, span);
        return;
      case 'Break': case 'Continue': this.loopControl(statement.type === 'Break' ? 1 : 2, statement); return;
      case 'If': {
        const exits = [];
        for (const branch of statement.branches) {
          this.expression(branch.test);
          const next = this.emit('JUMP_IF_FALSE', null, branch.test.span);
          this.statements(branch.body);
          exits.push(this.emit('JUMP', null, span));
          this.patch(next);
        }
        this.statements(statement.otherwise);
        exits.forEach(exit => this.patch(exit));
        return;
      }
      case 'While': case 'For': this.loop(statement); return;
      case 'Function': this.functionDefinition(statement); return;
      case 'Class': this.classDefinition(statement); return;
      case 'Try': {
        const body = this.bodyChunk(statement.body, '<try>');
        const handlers = statement.handlers.map(handler => this.exceptionHandler(handler, span));
        const elseCode = statement.otherwise ? this.bodyChunk(statement.otherwise, '<try-else>', true) : null;
        const finallyCode = statement.final ? this.finallyChunk(statement.final, span) : null;
        const descriptor = { body, handlers, elseCode, finallyCode };
        if (finallyCode) this.emit('TRY', this.guardStructured('TRY', descriptor, span, true), span);
        else this.emit('TRY', descriptor, span);
        this.relayControl(span);
        return;
      }
      case 'Raise':
        if (statement.value) this.expression(statement.value);
        if (statement.cause) this.expression(statement.cause);
        this.emit('RAISE', statement.cause ? 2 : statement.value ? 1 : 0, span);
        return;
      case 'Assert': {
        this.expression(statement.test);
        if (!statement.message) this.emit('ASSERT', false, span);
        else {
          this.emit('DUP', null, span);
          const passed = this.emit('JUMP_IF_TRUE', null, span);
          this.expression(statement.message);
          this.emit('ASSERT', true, span);
          const end = this.emit('JUMP', null, span);
          this.patch(passed);
          this.emit('POP', null, span);
          this.patch(end);
        }
        return;
      }
      case 'Import':
        for (const item of statement.imports) {
          const name = item.alias ?? item.module.split('.')[0];
          const redirect = this.scope.globals.has(name) || this.scope.nonlocals.has(name);
          const alias = redirect ? this.temp('import') : item.alias;
          this.emit('IMPORT', { module: item.module, names: null, alias }, span);
          if (redirect) { this.emit('LOAD', alias, span); this.storeName(name, span); this.emit('DELETE', alias, span); }
          else this.markBound(name, span);
        }
        return;
      case 'FromImport': {
        if (statement.names.some(item => item.name === '*') && this.scope.kind !== 'module') this.error('import * chỉ hợp lệ ở phạm vi mô-đun.', statement);
        const redirect = statement.names.some(item => this.scope.globals.has(item.alias ?? item.name) || this.scope.nonlocals.has(item.alias ?? item.name));
        if (!redirect) {
          this.emit('IMPORT', { module: statement.module, level: statement.level ?? 0, names: statement.names, alias: null }, span);
          statement.names.forEach(item => this.markBound(item.alias ?? item.name, span));
        } else for (const item of statement.names) {
          const name = item.alias ?? item.name;
          const temporary = this.temp('from-import');
          this.emit('IMPORT', { module: statement.module, level: statement.level ?? 0, names: [{ name: item.name, alias: temporary }], alias: null }, span);
          this.emit('LOAD', temporary, span);
          this.storeName(name, span);
          this.emit('DELETE', temporary, span);
        }
        return;
      }
      case 'With': {
        const descriptor = this.withDescriptor(statement);
        this.emit('TRY', this.guardStructured('WITH', descriptor, span, false), span);
        this.relayControl(span);
        return;
      }
      case 'Defer': this.emit('DEFER', this.expressionChunk(statement.value, '<defer>'), span); return;
      case 'Yield':
        if (statement.value) this.expression(statement.value); else this.emit('CONST', null, span);
        this.emit('YIELD', null, span);
        this.emit('POP', null, span);
        return;
      case 'YieldFrom': {
        this.expression(statement.value);
        this.emit('ITER', null, span);
        const loopStart = this.instructions.length;
        const doneJump = this.emit('FOR_NEXT', null, span);
        this.emit('YIELD', null, span);
        this.emit('POP', null, span);
        this.emit('JUMP', loopStart, span);
        this.patch(doneJump);
        return;
      }
      case 'Match': this.matchDefinition(statement); return;
      default: this.error(`Chưa hỗ trợ câu lệnh '${statement.type}'.`, statement);
    }
  }

  storeTarget(target, constant = false) {
    const span = target.span;
    switch (target.type) {
      case 'Name':
        if (constant) { this.emit('DECLARE_CONST', target.name, span); this.markBound(target.name, span); }
        else this.storeName(target.name, span);
        return;
      case 'Tuple': case 'List': {
        const starIdx = target.elements.findIndex(el => el.type === 'Starred');
        if (starIdx === -1) {
          this.emit('UNPACK', target.elements.length, span);
          target.elements.forEach(element => this.storeTarget(element, constant));
        } else {
          this.emit('UNPACK_STAR', { before: starIdx, after: target.elements.length - 1 - starIdx }, span);
          target.elements.forEach(element => this.storeTarget(element.type === 'Starred' ? element.value : element, constant));
        }
        return;
      }
      case 'Starred':
        this.storeTarget(target.value, constant);
        return;
      case 'Attribute':
        this.expression(target.target);
        this.emit('ROT2', null, span);
        this.emit('SET_ATTR', target.name, span);
        return;
      case 'Slice': {
        const value = this.temp('assign-slice-value');
        this.emit('STORE', value, span);
        this.expression(target.target);
        for (const bound of [target.start, target.stop, target.step]) {
          if (bound) this.expression(bound); else this.emit('CONST', null, span);
        }
        this.emit('LOAD', value, span);
        this.emit('SET_SLICE', null, span);
        this.emit('DELETE', value, span);
        return;
      }
      case 'Subscript': {
        const value = this.temp('assign-value');
        this.emit('STORE', value, span);
        this.expression(target.target);
        this.expression(target.index);
        this.emit('LOAD', value, span);
        this.emit('SET_ITEM', null, span);
        this.emit('DELETE', value, span);
        return;
      }
      default: this.error('Đích gán không được hỗ trợ.', target);
    }
  }

  deleteTarget(target) {
    if (target.type === 'Tuple' || target.type === 'List') { target.elements.forEach(value => this.deleteTarget(value)); return; }
    if (target.type === 'Attribute') {
      this.expression(target.target); this.emit('DELETE_ATTR', target.name, target.span); return;
    }
    if (target.type === 'Subscript') {
      this.expression(target.target); this.expression(target.index); this.emit('DELETE_ITEM', null, target.span); return;
    }
    if (target.type === 'Slice') {
      this.expression(target.target);
      for (const bound of [target.start, target.stop, target.step]) {
        if (bound) this.expression(bound); else this.emit('CONST', null, target.span);
      }
      this.emit('DELETE_SLICE', null, target.span); return;
    }
    if (this.scope.globals.has(target.name)) { this.emit('DELETE_GLOBAL', target.name, target.span); return; }
    if (this.scope.nonlocals.has(target.name)) {
      this.emit('DELETE_NONLOCAL', target.name, target.span); this.markBound(target.name, target.span, false); return;
    }
    if (this.scope.flags.has(target.name)) { this.loadName(target.name, target.span); this.emit('POP', null, target.span); }
    this.emit('DELETE', target.name, target.span);
    this.markBound(target.name, target.span, false);
  }

  augmented(statement) {
    const { target, op, value, span } = statement;
    let index = null;
    const bounds = [];
    if (target.type === 'Name') this.loadName(target.name, span);
    else if (target.type === 'Attribute') {
      this.expression(target.target);
      this.emit('DUP', null, span);
      this.emit('GET_ATTR', { name: target.name, optional: false }, span);
    } else if (target.type === 'Subscript') {
      this.expression(target.target);
      this.expression(target.index);
      index = this.temp('aug-index');
      this.emit('STORE', index, span);
      this.emit('DUP', null, span);
      this.emit('LOAD', index, span);
      this.emit('GET_ITEM', null, span);
    } else if (target.type === 'Slice') {
      this.expression(target.target);
      for (const bound of [target.start, target.stop, target.step]) {
        const name = this.temp('aug-slice-bound');
        if (bound) this.expression(bound); else this.emit('CONST', null, span);
        this.emit('STORE', name, span); bounds.push(name);
      }
      this.emit('DUP', null, span);
      bounds.forEach(name => this.emit('LOAD', name, span));
      this.emit('GET_SLICE', null, span);
    } else this.error('Đích gán kết hợp không hợp lệ.', target);
    const save = () => {
      if (target.type === 'Name') this.storeName(target.name, span);
      else if (target.type === 'Attribute') this.emit('SET_ATTR', target.name, span);
      else if (target.type === 'Slice') {
        for (const name of bounds) { this.emit('LOAD', name, span); this.emit('ROT2', null, span); }
        this.emit('SET_SLICE', null, span);
      } else {
        this.emit('LOAD', index, span);
        this.emit('ROT2', null, span);
        this.emit('SET_ITEM', null, span);
      }
    };
    if (op === '??') {
      this.emit('DUP', null, span);
      const present = this.emit('JUMP_IF_NOT_NULL', null, span);
      this.emit('POP', null, span);
      this.expression(value);
      save();
      const end = this.emit('JUMP', null, span);
      this.patch(present);
      this.emit('POP', null, span);
      if (target.type !== 'Name') this.emit('POP', null, span);
      this.patch(end);
    } else {
      this.expression(value);
      this.emit('INPLACE', op, span);
      save();
    }
    if (index) this.emit('DELETE', index, span);
    bounds.forEach(name => this.emit('DELETE', name, span));
  }

  loop(statement) {
    const span = statement.span;
    const loop = { owner: this.instructions, kind: statement.type, start: 0, breaks: [], id: BigInt(this.serial++) };
    if (statement.type === 'For') {
      this.expression(statement.iterable);
      this.emit('ITER', null, span);
    }
    loop.start = this.instructions.length;
    let exhausted;
    if (statement.type === 'While') {
      this.expression(statement.test);
      exhausted = this.emit('JUMP_IF_FALSE', null, span);
    } else {
      exhausted = this.emit('FOR_NEXT', null, span);
      this.storeTarget(statement.target);
    }
    this.loops.push(loop);
    this.statements(statement.body);
    this.loops.pop();
    this.emit('JUMP', loop.start, span);
    this.patch(exhausted);
    this.statements(statement.otherwise);
    loop.breaks.forEach(index => this.patch(index));
  }

  initializeControl(span) {
    const control = this.scope.control;
    if (!control) return;
    control.owner = this.instructions;
    for (const [name, value] of [[control.kind, 0n], [control.target, 0n], [control.value, null]]) {
      this.emit('CONST', value, span);
      this.emit('STORE', name, span);
    }
  }

  clearControlBindings(span) {
    const control = this.scope.control;
    if (control) for (const name of [control.kind, control.target, control.value]) this.emit('DELETE', name, span);
  }

  resetControl(span) {
    if (this.scope.control) {
      this.emit('CONST', 0n, span);
      this.emit('STORE', this.scope.control.kind, span);
    }
  }

  directLoopControl(loop, kind, span) {
    this.resetControl(span);
    if (kind === 1) {
      if (loop.kind === 'For') this.emit('POP', null, span);
      loop.breaks.push(this.emit('JUMP', null, span));
    } else this.emit('JUMP', loop.start, span);
  }

  loopControl(kind, statement) {
    const loop = this.loops.at(-1);
    if (!loop) this.error(`${kind === 1 ? 'break' : 'continue'} chỉ hợp lệ bên trong vòng lặp.`, statement);
    if (loop.owner === this.instructions) this.directLoopControl(loop, kind, statement.span);
    else {
      const control = this.scope.control;
      this.emit('CONST', BigInt(kind), statement.span);
      this.emit('STORE', control.kind, statement.span);
      this.emit('CONST', loop.id, statement.span);
      this.emit('STORE', control.target, statement.span);
      this.emit('HALT', null, statement.span);
    }
  }

  relayControl(span) {
    const control = this.scope.control;
    if (!control) return;
    if (this.scope.kind === 'function') {
      this.emit('LOAD', control.kind, span);
      this.emit('CONST', 3n, span);
      this.emit('COMPARE', '==', span);
      const noReturn = this.emit('JUMP_IF_FALSE', null, span);
      if (control.owner === this.instructions) {
        this.emit('LOAD', control.value, span);
        this.emit('RETURN', null, span);
      } else this.emit('HALT', null, span);
      this.patch(noReturn);
    }
    for (const loop of [...this.loops].reverse()) {
      this.emit('LOAD', control.target, span);
      this.emit('CONST', loop.id, span);
      this.emit('COMPARE', '==', span);
      const otherLoop = this.emit('JUMP_IF_FALSE', null, span);
      for (const kind of [1, 2]) {
        this.emit('LOAD', control.kind, span);
        this.emit('CONST', BigInt(kind), span);
        this.emit('COMPARE', '==', span);
        const clear = this.emit('JUMP_IF_FALSE', null, span);
        if (loop.owner === this.instructions) this.directLoopControl(loop, kind, span);
        else this.emit('HALT', null, span);
        this.patch(clear);
      }
      this.patch(otherLoop);
    }
  }

  exceptionHandler(handler, span) {
    const type = handler.type ? this.expressionChunk(handler.type, '<except-type>') : null;
    const originalBody = this.bodyChunk(handler.body, '<except>');
    if (!handler.name || !(this.scope.globals.has(handler.name) || this.scope.nonlocals.has(handler.name) || this.scope.flags.has(handler.name))) return { type, name: handler.name, body: originalBody };
    const name = this.temp('except-name');
    const cleanup = this.inChunk('<except-cleanup>', () => {
      this.emit('DELETE', handler.name, span);
      this.markBound(handler.name, span, false);
      this.emit('HALT', null, span);
    });
    const body = this.inChunk('<except-binding>', () => {
      this.emit('LOAD', name, span);
      this.storeName(handler.name, span);
      this.emit('TRY', { body: originalBody, handlers: [], elseCode: null, finallyCode: cleanup }, span);
      this.emit('HALT', null, span);
    });
    return { type, name, body };
  }

  withDescriptor(statement) {
    const redirect = item => item.target && (this.scope.globals.has(item.target) || this.scope.nonlocals.has(item.target) || this.scope.flags.has(item.target));
    const originalBody = this.bodyChunk(statement.body, '<with>');
    if (!statement.items.some(redirect)) {
      return { items: statement.items.map(item => ({ context: this.expressionChunk(item.context, '<with-context>'), target: item.target })), body: originalBody };
    }
    let body = originalBody;
    let descriptor;
    for (const item of [...statement.items].reverse()) {
      const target = redirect(item) ? this.temp('with-target') : item.target;
      const nextBody = body;
      const scopedBody = redirect(item) ? this.inChunk('<with-binding>', () => {
        this.emit('LOAD', target, statement.span);
        this.storeName(item.target, statement.span);
        this.emit('DELETE', target, statement.span);
        this.emit('TRY', { body: nextBody, handlers: [], elseCode: null, finallyCode: null }, statement.span);
        this.emit('HALT', null, statement.span);
      }) : body;
      descriptor = { items: [{ context: this.expressionChunk(item.context, '<with-context>'), target }], body: scopedBody };
      const current = descriptor;
      body = this.inChunk('<nested-with>', () => { this.emit('WITH', current, statement.span); this.emit('HALT', null, statement.span); });
    }
    return descriptor;
  }

  guardStructured(op, descriptor, span, suppressPendingException) {
    const body = this.inChunk(`<guarded-${op.toLowerCase()}>`, () => {
      this.emit(op, descriptor, span);
      this.emit('HALT', null, span);
    });
    const handler = this.inChunk('<control-exception>', () => {
      if (suppressPendingException) {
        this.emit('LOAD', this.scope.control.kind, span);
        const noControl = this.emit('JUMP_IF_FALSE', null, span);
        this.emit('HALT', null, span);
        this.patch(noControl);
      } else this.resetControl(span);
      this.emit('RAISE', 0, span);
      this.emit('HALT', null, span);
    });
    return { body, handlers: [{ type: null, name: null, body: handler }], elseCode: null, finallyCode: null };
  }

  finallyChunk(body, span) {
    const control = this.scope.control;
    const snapshot = { kind: this.temp('finally-kind'), target: this.temp('finally-target'), value: this.temp('finally-value') };
    const code = this.inChunk('<finally-body>', () => {
      for (const key of ['kind', 'target', 'value']) {
        this.emit('LOAD', control[key], span);
        this.emit('STORE', snapshot[key], span);
      }
      this.resetControl(span);
      this.statements(body);
      this.emit('HALT', null, span);
    });
    const onError = this.inChunk('<finally-error>', () => {
      this.resetControl(span);
      this.emit('CONST', 0n, span);
      this.emit('STORE', snapshot.kind, span);
      this.emit('RAISE', 0, span);
      this.emit('HALT', null, span);
    });
    const restore = this.inChunk('<finally-restore>', () => {
      this.emit('LOAD', control.kind, span);
      const override = this.emit('JUMP_IF_TRUE', null, span);
      for (const key of ['kind', 'target', 'value']) {
        this.emit('LOAD', snapshot[key], span);
        this.emit('STORE', control[key], span);
      }
      this.patch(override);
      for (const key of ['kind', 'target', 'value']) this.emit('DELETE', snapshot[key], span);
      this.emit('HALT', null, span);
    });
    return this.inChunk('<finally>', () => {
      this.emit('TRY', { body: code, handlers: [{ type: null, name: null, body: onError }], elseCode: null, finallyCode: restore }, span);
      this.emit('HALT', null, span);
    });
  }

  decoratorTemps(decorators) {
    return decorators.map(decorator => {
      const name = this.temp('decorator');
      this.expression(decorator);
      this.emit('STORE', name, decorator.span);
      return name;
    });
  }

  applyDecorators(names, span) {
    for (const name of [...names].reverse()) {
      this.emit('LOAD', name, span);
      this.emit('ROT2', null, span);
      this.emit('CALL', [{ kind: 'positional' }], span);
      this.emit('DELETE', name, span);
    }
  }

  functionCode(name, params, body, value = null) {
    const scope = this.makeScope('function', body, params);
    const code = this.inChunk(name, () => {
      this.initializeLocals(value?.span ?? body[0]?.span);
      this.initializeControl(value?.span ?? body[0]?.span);
      if (value) this.expression(value);
      else { this.statements(body); this.emit('CONST', null, body.at(-1)?.span); }
      this.emit('RETURN', null, value?.span ?? body.at(-1)?.span);
    }, { scope, inheritLoops: false });
    if (scope.parent.kind === 'class') code.definingClass = true;
    return code;
  }

  containsYield(nodes) {
    let found = false;
    const scan = (node) => {
      if (!node || typeof node !== 'object' || found) return;
      if (Array.isArray(node)) { node.forEach(scan); return; }
      if (node.type === 'Function' || node.type === 'Class' || node.type === 'Lambda') return;
      if (node.type === 'Yield' || node.type === 'YieldFrom') { found = true; return; }
      for (const [k, v] of Object.entries(node)) if (k !== 'span') scan(v);
    };
    scan(nodes);
    return found;
  }

  makeFunction(name, params, code, span, extra = {}) {
    for (const param of params) if (param.defaultValue) this.expression(param.defaultValue);
    const desc = { name, params: params.map(param => ({ name: param.name, kind: param.kind, hasDefault: param.defaultValue !== null })), code };
    if (extra.isGenerator) desc.isGenerator = true;
    if (extra.isAsync) desc.isAsync = true;
    this.emit('MAKE_FUNCTION', desc, span);
  }


  matchDefinition(statement) {
    const span = statement.span;
    const subj = this.temp('match-subj');
    this.expression(statement.subject);
    this.emit('STORE', subj, span);
    const exits = [];

    const compilePatternCheck = (pat, valTemp, failJumps) => {
      switch (pat.type) {
        case 'MatchWildcard':
          return;
        case 'MatchCapture':
          this.emit('LOAD', valTemp, pat.span);
          this.storeName(pat.name, pat.span);
          return;
        case 'MatchLiteral':
          this.emit('LOAD', valTemp, pat.span);
          this.emit('CONST', pat.value, pat.span);
          this.emit('COMPARE', pat.value === null || typeof pat.value === 'boolean' ? 'is' : '==', pat.span);
          failJumps.push(this.emit('JUMP_IF_FALSE', null, pat.span));
          return;
        case 'MatchOr': {
          const okJumps = [];
          for (const sub of pat.patterns) {
            const subFails = [];
            compilePatternCheck(sub, valTemp, subFails);
            okJumps.push(this.emit('JUMP', null, pat.span));
            subFails.forEach(j => this.patch(j));
          }
          failJumps.push(this.emit('JUMP', null, pat.span));
          okJumps.forEach(j => this.patch(j));
          return;
        }
        case 'MatchSeq': {
          this.emit('LOAD', 'isinstance', pat.span);
          this.emit('LOAD', valTemp, pat.span);
          this.emit('LOAD', 'list', pat.span);
          this.emit('CALL', [{ kind: 'positional' }, { kind: 'positional' }], pat.span);
          const isListJump = this.emit('JUMP_IF_TRUE', null, pat.span);
          this.emit('LOAD', 'isinstance', pat.span);
          this.emit('LOAD', valTemp, pat.span);
          this.emit('LOAD', 'tuple', pat.span);
          this.emit('CALL', [{ kind: 'positional' }, { kind: 'positional' }], pat.span);
          failJumps.push(this.emit('JUMP_IF_FALSE', null, pat.span));
          this.patch(isListJump);

          this.emit('LOAD', 'len', pat.span);
          this.emit('LOAD', valTemp, pat.span);
          this.emit('CALL', [{ kind: 'positional' }], pat.span);
          this.emit('CONST', BigInt(pat.elements.length), pat.span);
          this.emit('COMPARE', '==', pat.span);
          failJumps.push(this.emit('JUMP_IF_FALSE', null, pat.span));

          pat.elements.forEach((elPat, idx) => {
            const elTmp = this.temp('match-el');
            this.emit('LOAD', valTemp, pat.span);
            this.emit('CONST', BigInt(idx), pat.span);
            this.emit('GET_ITEM', null, pat.span);
            this.emit('STORE', elTmp, pat.span);
            compilePatternCheck(elPat, elTmp, failJumps);
            this.emit('DELETE', elTmp, pat.span);
          });
          return;
        }
        case 'MatchMap': {
          this.emit('LOAD', 'isinstance', pat.span);
          this.emit('LOAD', valTemp, pat.span);
          this.emit('LOAD', 'dict', pat.span);
          this.emit('CALL', [{ kind: 'positional' }, { kind: 'positional' }], pat.span);
          failJumps.push(this.emit('JUMP_IF_FALSE', null, pat.span));

          for (const entry of pat.entries) {
            this.emit('CONST', entry.key, pat.span);
            this.emit('LOAD', valTemp, pat.span);
            this.emit('COMPARE', 'in', pat.span);
            failJumps.push(this.emit('JUMP_IF_FALSE', null, pat.span));
            const valEntryTmp = this.temp('match-map-v');
            this.emit('LOAD', valTemp, pat.span);
            this.emit('CONST', entry.key, pat.span);
            this.emit('GET_ITEM', null, pat.span);
            this.emit('STORE', valEntryTmp, pat.span);
            compilePatternCheck(entry.pattern, valEntryTmp, failJumps);
            this.emit('DELETE', valEntryTmp, pat.span);
          }
          return;
        }
      }
    };

    for (const kase of statement.cases) {
      const failJumps = [];
      compilePatternCheck(kase.pattern, subj, failJumps);
      if (kase.guard) {
        this.expression(kase.guard);
        failJumps.push(this.emit('JUMP_IF_FALSE', null, kase.guard.span));
      }
      this.statements(kase.body);
      exits.push(this.emit('JUMP', null, span));
      failJumps.forEach(j => this.patch(j));
    }
    exits.forEach(j => this.patch(j));
    this.emit('DELETE', subj, span);
  }

  findPureLeafViolation(nodes) {
    const forbidden = new Set(['switch_host', 'suspend', 'ask_human', 'checkpoint', 'durable_call']);
    let hit = null;
    const scan = (node) => {
      if (!node || typeof node !== 'object' || hit) return;
      if (Array.isArray(node)) { node.forEach(scan); return; }
      if (node.type === 'Function' || node.type === 'Class' || node.type === 'Lambda') return;
      if (node.type === 'Call' && node.callee?.type === 'Name' && forbidden.has(node.callee.name)) {
        hit = { name: node.callee.name, span: node.span };
        return;
      }
      for (const [k, v] of Object.entries(node)) if (k !== 'span') scan(v);
    };
    scan(nodes);
    return hit;
  }

  functionDefinition(statement) {
    if ((statement.decorators || []).some(d => d.type === 'Name' && (d.name === 'wasm' || d.name === 'kernel'))) {
      const violation = this.findPureLeafViolation(statement.body);
      if (violation) {
        throw new KynError('SyntaxError', `@wasm pure-leaf function '${statement.name}' cannot call '${violation.name}'.`, violation.span);
      }
    }
    const names = this.decoratorTemps(statement.decorators);
    const code = this.functionCode(statement.name, statement.params, statement.body);
    FUNCTION_AST.set(code, statement);
    const isGenerator = this.containsYield(statement.body);
    const isAsync = Boolean(statement.isAsync);
    this.makeFunction(statement.name, statement.params, code, statement.span, { isGenerator, isAsync });
    this.applyDecorators(names, statement.span);
    this.storeName(statement.name, statement.span);
  }

  classDefinition(statement) {
    const names = this.decoratorTemps(statement.decorators);
    statement.bases.forEach(base => this.expression(base));
    const hasMetaclass = Boolean(statement.metaclass);
    if (hasMetaclass) this.expression(statement.metaclass);
    const scope = this.makeScope('class', statement.body);
    const code = this.inChunk(statement.name, () => {
      this.initializeControl(statement.span);
      this.statements(statement.body);
      this.clearControlBindings(statement.span);
      this.emit('HALT', null, statement.span);
    }, { scope, inheritLoops: false });
    const desc = { name: statement.name, code, baseCount: statement.bases.length };
    if (hasMetaclass) desc.hasMetaclass = true;
    this.emit('BUILD_CLASS', desc, statement.span);
    this.applyDecorators(names, statement.span);
    this.storeName(statement.name, statement.span);
  }

  expression(expression) {
    const span = expression.span;
    switch (expression.type) {
      case 'Literal': this.emit('CONST', expression.value, span); return;
      case 'Name': this.loadName(expression.name, span); return;
      case 'Unary': this.expression(expression.operand); this.emit('UNARY', expression.op, span); return;
      case 'Await': this.expression(expression.value); this.emit('AWAIT', null, span); return;
      case 'Yield':
        if (expression.value) this.expression(expression.value); else this.emit('CONST', null, span);
        this.emit('YIELD', null, span);
        return;
      case 'Binary':
        this.expression(expression.left); this.expression(expression.right); this.emit('BINARY', expression.op, span); return;
      case 'Logical': {
        this.expression(expression.left);
        this.emit('DUP', null, span);
        const skip = this.emit(expression.op === 'and' ? 'JUMP_IF_FALSE' : expression.op === 'or' ? 'JUMP_IF_TRUE' : 'JUMP_IF_NOT_NULL', null, span);
        this.emit('POP', null, span);
        this.expression(expression.right);
        this.patch(skip);
        return;
      }
      case 'Compare': this.comparison(expression); return;
      case 'Conditional': {
        this.expression(expression.test);
        const alternate = this.emit('JUMP_IF_FALSE', null, span);
        this.expression(expression.consequent);
        const end = this.emit('JUMP', null, span);
        this.patch(alternate);
        this.expression(expression.alternate);
        this.patch(end);
        return;
      }
      case 'List': case 'Tuple': case 'Set':
        expression.elements.forEach(element => {
          if (element.type === 'Starred') {
            this.expression(element.value);
            this.emit('UNPACK_STARRED', null, element.span);
          } else {
            this.expression(element);
          }
        });
        this.emit(`BUILD_${expression.type.toUpperCase()}`, expression.elements.length, span);
        return;
      case 'Starred':
        this.error("can't use starred expression here", expression);
      case 'YieldFrom': {
        this.expression(expression.value);
        this.emit('ITER', null, span);
        const loopStart = this.instructions.length;
        const doneJump = this.emit('FOR_NEXT', null, span);
        this.emit('YIELD', null, span);
        this.emit('POP', null, span);
        this.emit('JUMP', loopStart, span);
        this.patch(doneJump);
        this.emit('CONST', null, span);
        return;
      }
      case 'Dict':
        expression.pairs.forEach(pair => { this.expression(pair.key); this.expression(pair.value); });
        this.emit('BUILD_DICT', expression.pairs.length, span);
        return;
      case 'Attribute':
        this.expression(expression.target);
        this.emit('GET_ATTR', { name: expression.name, optional: expression.optional }, span);
        return;
      case 'Subscript':
        this.expression(expression.target); this.expression(expression.index);
        this.emit('GET_ITEM', expression.optional ? { optional: true } : null, span);
        return;
      case 'Slice':
        this.expression(expression.target);
        for (const item of [expression.start, expression.stop, expression.step]) {
          if (item) this.expression(item); else this.emit('CONST', null, span);
        }
        this.emit('GET_SLICE', null, span);
        return;
      case 'Call':
        this.expression(expression.callee);
        expression.args.forEach(arg => this.expression(arg.value));
        this.emit('CALL', expression.args.map(arg => ({ kind: arg.kind, ...(arg.name === undefined ? {} : { name: arg.name }) })), span);
        return;
      case 'Function': {
        const code = this.functionCode(expression.name, expression.params, expression.body);
        this.makeFunction(expression.name, expression.params, code, expression.span, { isGenerator: this.containsYield(expression.body), isAsync: Boolean(expression.isAsync) });
        return;
      }
      case 'Lambda': {
        const code = this.functionCode('<lambda>', expression.params, [], expression.value);
        this.makeFunction('<lambda>', expression.params, code, span);
        return;
      }
      case 'Comprehension': {
        const names = expression.clauses.flatMap(clause => [clause.target].flat(Infinity));
        const scope = { kind: 'comprehension', parent: this.scope, locals: new Set(names), globals: new Set(), nonlocals: new Set(), control: null };
        this.emit('COMPREHENSION', { kind: expression.kind, element: this.expressionChunk(expression.element, '<comprehension-element>', scope),
          key: expression.key ? this.expressionChunk(expression.key, '<comprehension-key>', scope) : null,
          clauses: expression.clauses.map((clause, index) => ({ target: clause.target,
            iter: this.expressionChunk(clause.iter, '<comprehension-iter>', index === 0 ? this.scope : scope),
            filters: clause.filters.map(filter => this.expressionChunk(filter, '<comprehension-filter>', scope)) })) }, span);
        return;
      }
      case 'Format':
        this.emit('FORMAT', expression.parts.map(part => Object.hasOwn(part, 'text') ? { text: part.text } :
          { code: this.expressionChunk(part.expression, '<fstring>'), conversion: part.conversion, spec: part.spec }), span);
        return;
      default: this.error(`Chưa hỗ trợ biểu thức '${expression.type}'.`, expression);
    }
  }

  comparison(expression) {
    const { operands, operators, span } = expression;
    const temporary = operators.length > 1 ? this.temp('comparison') : null;
    const exits = [];
    this.expression(operands[0]);
    for (let index = 0; index < operators.length; index++) {
      this.expression(operands[index + 1]);
      if (index < operators.length - 1) {
        this.emit('DUP', null, span);
        this.emit('STORE', temporary, span);
      }
      this.emit('COMPARE', operators[index], span);
      if (index < operators.length - 1) {
        this.emit('DUP', null, span);
        exits.push(this.emit('JUMP_IF_FALSE', null, span));
        this.emit('POP', null, span);
        this.emit('LOAD', temporary, span);
      }
    }
    exits.forEach(exit => this.patch(exit));
    if (temporary) this.emit('DELETE', temporary, span);
  }
}

export function compile(source, filename = '<string>') { return new Compiler(filename).compile(source, filename); }

export function disassemble(code) {
  const lines = [];
  const visited = new Set();
  const format = value => JSON.stringify(value, (_key, item) => {
    if (typeof item === 'bigint') return `${item}n`;
    if (item && typeof item === 'object' && Array.isArray(item.instructions)) return { chunk: item.name };
    return item;
  });
  const print = (current, indent = '') => {
    if (visited.has(current)) return;
    visited.add(current);
    lines.push(`${indent}${current.name} (${current.filename})`);
    current.instructions.forEach((instruction, index) => {
      const location = instruction.span ? ` ; ${instruction.span.line}:${instruction.span.column}` : '';
      lines.push(`${indent}${String(index).padStart(4, '0')} ${instruction.op}${instruction.arg === null || instruction.arg === undefined ? '' : ` ${format(instruction.arg)}`}${location}`);
    });
    const find = value => {
      if (!value || typeof value !== 'object') return;
      if (Array.isArray(value.instructions)) { print(value, `${indent}  `); return; }
      for (const item of Object.values(value)) find(item);
    };
    current.instructions.forEach(instruction => find(instruction.arg));
  };
  print(code);
  return lines.join('\n');
}
