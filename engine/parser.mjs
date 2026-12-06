import { lex } from './lexer.mjs';
import { KynError } from './diagnostics.mjs';

const AUGMENTED = new Set(['+=', '-=', '*=', '@=', '/=', '//=', '%=', '**=', '&=', '|=', '^=', '<<=', '>>=', '??=']);
const BINDING = new Map([
  ['|>', 7], ['??', 9], ['or', 10], ['and', 20],
  ['|', 50], ['^', 55], ['&', 60], ['<<', 70], ['>>', 70],
  ['..', 75], ['..=', 75], ['+', 80], ['-', 80],
  ['*', 90], ['@', 90], ['/', 90], ['//', 90], ['%', 90], ['**', 110],
]);
const COMPARISONS = new Set(['==', '!=', '<', '<=', '>', '>=', 'in', 'is']);
const UNSUPPORTED = new Set();

function node(type, span, fields = {}) { return { type, span, ...fields }; }

export class Parser {
  constructor(source, filename = '<string>') {
    this.filename = filename;
    this.source = typeof source === 'string' ? (source.charCodeAt(0) === 0xfeff ? source.slice(1) : source) : '';
    this.tokens = Array.isArray(source) ? source : lex(source, filename);
    this.index = 0;
  }

  get current() { return this.tokens[this.index] ?? this.tokens.at(-1); }
  peek(n = 1) { return this.tokens[this.index + n] ?? this.tokens.at(-1); }
  at(value) { const t = this.current; return t !== undefined && t.type !== 'STRING' && t.type !== 'FSTRING' && t.type !== 'NUMBER' && t.value === value; }
  kind(type) { return this.current?.type === type; }
  advance() { const token = this.current; this.index++; return token; }
  match(value) { if (this.at(value)) return this.advance(); return null; }
  matchKind(type) { if (this.kind(type)) return this.advance(); return null; }
  error(message, token = this.current) { throw new KynError('SyntaxError', message, token?.span); }
  expect(value) {
    if (!this.at(value)) this.error(`Cần '${value}', nhưng gặp '${String(this.current?.value ?? 'kết thúc')}'.`);
    return this.advance();
  }
  expectKind(type, message) {
    if (!this.kind(type)) this.error(message ?? `Cần token ${type}.`);
    return this.advance();
  }
  conditionalElse() {
    if (this.at('else')) return this.advance();
    if (this.at('if') && this.peek().value === 'not' && /^nếu[ \t]+không$/u.test(this.source.slice(this.current.span.offset, this.peek().span.endOffset).normalize('NFC'))) {
      this.advance();
      return this.advance();
    }
    return this.expect('else');
  }
  _rawTokenText(token) {
    if (!token?.span || !this.source) return String(token?.value ?? '');
    return this.source.slice(token.span.offset, token.span.endOffset).normalize('NFC');
  }
  contextualName(token = this.current) {
    if (token?.type !== 'KW') return null;
    if (token.value === 'match' || token.value === 'case') return this._rawTokenText(token) || token.value;
    if (token.value === 'del') {
      const raw = this._rawTokenText(token);
      if (raw === 'xóa' || raw === 'xoa') return raw;
    }
    if (token.value === 'else' && this._rawTokenText(token) === 'khác') return 'khác';
    return null;
  }
  attrName() {
    const tok = this.current;
    if (tok && (tok.type === 'NAME' || tok.type === 'KW')) {
      this.advance();
      const raw = tok.type === 'KW' ? (this._rawTokenText(tok) || tok.value) : tok.value;
      return { ...tok, type: 'NAME', value: raw };
    }
    return this.expectKind('NAME', 'Cần một tên hợp lệ.');
  }
  matchSuiteClause(value) {
    if (this.contextualName() === 'khác' && this.peek().value !== ':') return null;
    return this.match(value);
  }
  name() {
    if (this.at('in')) return this.advance();
    const contextual = this.contextualName();
    if (contextual) return { ...this.advance(), type: 'NAME', value: contextual };
    return this.expectKind('NAME', 'Cần một tên hợp lệ.');
  }
  skipNewlines() { while (this.matchKind('NEWLINE')) {} }
  lineEnd() { return this.kind('NEWLINE') || this.kind('EOF') || this.kind('DEDENT') || this.at(';'); }
  expressionEnd() {
    return this.lineEnd() || [')', ']', '}', ':', '='].some(value => this.at(value)) || AUGMENTED.has(this.current?.value);
  }

  parse() {
    const span = this.current?.span;
    const body = [];
    this.skipNewlines();
    while (!this.kind('EOF')) {
      if (this.kind('INDENT') || this.kind('DEDENT')) this.error('Thụt lề không đúng vị trí.');
      body.push(...this.statement());
      this.skipNewlines();
    }
    return node('Module', span, { body, filename: this.filename });
  }

  expressionOnly() {
    const result = this.expressionList();
    this.skipNewlines();
    this.expectKind('EOF', 'Biểu thức chứa token dư.');
    return result;
  }

  statement() {
    if (this.kind('STRING') || this.kind('FSTRING') || this.kind('NUMBER')) return this.simpleLine();
    if (UNSUPPORTED.has(this.current?.value)) this.error(`Chưa hỗ trợ cú pháp '${this.current.value}'.`);
    if (this.at('@')) return [this.decorated()];
    if (this.contextualName() === 'khác' && this.peek().value !== ':') return this.simpleLine();
    switch (this.current?.value) {
      case 'if': return [this.ifStatement()];
      case 'while': return [this.whileStatement()];
      case 'for': return [this.forStatement()];
      case 'async':
        if (this.peek().value === 'def') { this.advance(); return [this.functionStatement(true)]; }
        this.error("'async' hiện hỗ trợ với 'def'.");
      case 'def': return [this.functionStatement(false)];
      case 'class': return [this.classStatement()];
      case 'match':
        if (!['=', '(', '.', ',', ';', ':'].includes(this.peek().value) && !AUGMENTED.has(this.peek().value)) {
          return [this.matchStatement()];
        }
        break;
      case 'case':
        this.error("'case' chỉ hợp lệ bên trong khối 'match'.");
      case 'try': return [this.tryStatement()];
      case 'with': return [this.withStatement()];
      case 'elif': case 'else': case 'except': case 'finally':
        this.error(`'${this.current.value}' không có khối tương ứng.`);
    }
    return this.simpleLine();
  }

  simpleLine() {
    const result = [this.simpleStatement()];
    while (this.match(';')) {
      if (this.lineEnd()) break;
      result.push(this.simpleStatement());
    }
    if (!this.matchKind('NEWLINE') && !this.kind('EOF') && !this.kind('DEDENT')) {
      this.error('Cần xuống dòng hoặc dấu chấm phẩy sau câu lệnh.');
    }
    return result;
  }

  suite() {
    this.expect(':');
    if (!this.matchKind('NEWLINE')) return this.simpleLine();
    this.skipNewlines();
    this.expectKind('INDENT', 'Khối lệnh cần được thụt lề.');
    const body = [];
    this.skipNewlines();
    while (!this.kind('DEDENT') && !this.kind('EOF')) {
      body.push(...this.statement());
      this.skipNewlines();
    }
    this.expectKind('DEDENT', 'Khối lệnh chưa kết thúc đúng cách.');
    if (!body.length) this.error('Khối lệnh không được để trống; hãy dùng pass.');
    return body;
  }

  ifStatement() {
    const start = this.advance();
    const branches = [{ test: this.expression(), body: this.suite() }];
    while (this.match('elif')) branches.push({ test: this.expression(), body: this.suite() });
    const otherwise = this.matchSuiteClause('else') ? this.suite() : [];
    return node('If', start.span, { branches, otherwise });
  }

  whileStatement() {
    const start = this.advance();
    const test = this.expression();
    const body = this.suite();
    const otherwise = this.matchSuiteClause('else') ? this.suite() : [];
    return node('While', start.span, { test, body, otherwise });
  }

  _targetItem() {
    if (this.at('*')) {
      const star = this.advance();
      return node('Starred', star.span, { value: this.checkTarget(this.expression(41)) });
    }
    return this.expression(41);
  }
  targetList() {
    const first = this._targetItem();
    if (!this.match(',')) return this.checkTarget(first);
    const elements = [first];
    while (!this.at('in') && !this.at('=') && !this.lineEnd() && !this.at(')') && !this.at(']')) {
      elements.push(this._targetItem());
      if (!this.match(',')) break;
    }
    return this.checkTarget(node('Tuple', first.span, { elements }));
  }

  forStatement() {
    const start = this.advance();
    const target = this.targetList();
    this.expect('in');
    const iterable = this.expressionList();
    const body = this.suite();
    const otherwise = this.matchSuiteClause('else') ? this.suite() : [];
    return node('For', start.span, { target, iterable, body, otherwise });
  }

  parameters(end) {
    const params = [];
    const names = new Set();
    let keywordOnly = false;
    let seenDefault = false;
    let seenVararg = false;
    let seenKwarg = false;
    let bareStar = false;
    let keywordCount = 0;
    let seenSlash = false;
    while (!this.at(end)) {
      if (this.at('/')) {
        if (seenSlash || keywordOnly || !params.length) this.error('Dấu / cần các tham số vị trí đứng trước và chỉ được xuất hiện một lần.');
        this.advance();
        seenSlash = true;
        for (const param of params) param.kind = 'posonly';
        if (this.match(',')) continue;
        if (!this.at(end)) this.error('Sau dấu / cần dấu phẩy hoặc kết thúc danh sách tham số.');
        break;
      }
      if (seenKwarg) this.error('**kwargs phải là tham số cuối cùng.');
      let kind = keywordOnly ? 'keyword' : 'positional';
      if (this.match('**')) { kind = 'kwarg'; seenKwarg = true; keywordOnly = true; }
      else if (this.match('*')) {
        if (seenVararg || keywordOnly) this.error('Chỉ được có một dấu * trong danh sách tham số.');
        seenVararg = true;
        keywordOnly = true;
        if (this.match(',')) { bareStar = true; continue; }
        kind = 'vararg';
      }
      const token = this.name();
      if (names.has(token.value)) this.error(`Tham số '${token.value}' bị khai báo trùng.`, token);
      names.add(token.value);
      let annotation = null;
      if (end !== ':' && this.match(':')) annotation = this.expression();
      let defaultValue = null;
      if (this.match('=')) {
        if (kind === 'vararg' || kind === 'kwarg') this.error('Tham số *args/**kwargs không được có giá trị mặc định.');
        defaultValue = this.expression();
        if (kind === 'positional') seenDefault = true;
      } else if (kind === 'positional' && seenDefault) {
        this.error('Tham số không có mặc định không được đứng sau tham số có mặc định.', token);
      }
      if (kind === 'keyword') keywordCount++;
      params.push({ name: token.value, kind, defaultValue, annotation, span: token.span });
      if (!this.match(',')) break;
    }
    if (bareStar && !keywordCount) this.error('Sau dấu * phải có tham số chỉ nhận theo tên.');
    return params;
  }

  functionStatement(isAsync = false) {
    const start = this.advance();
    const name = this.name().value;
    this.expect('(');
    const params = this.parameters(')');
    this.expect(')');
    let returnAnnotation = null;
    if (this.match('->')) returnAnnotation = this.expression();
    return node('Function', start.span, { name, params, returnAnnotation, body: this.suite(), decorators: [], isAsync });
  }

  classStatement() {
    const start = this.advance();
    const name = this.name().value;
    const bases = [];
    let metaclass = null;
    if (this.match('(')) {
      while (!this.at(')')) {
        if (this.at('*') || this.at('**')) {
          this.error('Lớp chưa hỗ trợ mở rộng *args/**kwargs trong phần kế thừa.');
        }
        if (this.kind('NAME') && this.peek().value === '=') {
          const kwName = this.advance().value;
          this.expect('=');
          if (kwName === 'metaclass' || kwName === 'siêu_lớp') {
            if (metaclass !== null) this.error('Chỉ được chỉ định một metaclass.');
            metaclass = this.expression();
          } else {
            this.error(`Đối số lớp '${kwName}' không được hỗ trợ.`);
          }
        } else {
          bases.push(this.expression());
        }
        if (!this.match(',')) break;
      }
      this.expect(')');
    }
    return node('Class', start.span, { name, bases, metaclass, body: this.suite(), decorators: [] });
  }

  decorated() {
    const decorators = [];
    while (this.match('@')) {
      decorators.push(this.expression());
      this.expectKind('NEWLINE', 'Decorator phải nằm trên dòng riêng.');
      this.skipNewlines();
    }
    let result;
    if (this.at('async') && this.peek().value === 'def') { this.advance(); result = this.functionStatement(true); }
    else if (this.at('def')) result = this.functionStatement(false);
    else if (this.at('class')) result = this.classStatement();
    else this.error('Decorator chỉ áp dụng cho hàm hoặc lớp.');
    result.decorators = decorators;
    return result;
  }

  tryStatement() {
    const start = this.advance();
    const body = this.suite();
    const handlers = [];
    let bare = false;
    while (this.match('except')) {
      if (bare) this.error('except không chỉ định kiểu phải đứng cuối.');
      if (this.at('*')) this.error('Chưa hỗ trợ except*.');
      const type = this.at(':') ? null : this.expression();
      if (type === null) bare = true;
      const name = this.match('as') ? this.name().value : null;
      handlers.push({ type, name, body: this.suite() });
    }
    let otherwise = null;
    if (this.matchSuiteClause('else')) {
      if (!handlers.length) this.error('try/else cần ít nhất một except.');
      otherwise = this.suite();
    }
    const final = this.match('finally') ? this.suite() : null;
    if (!handlers.length && !final) this.error('try cần except hoặc finally.');
    return node('Try', start.span, { body, handlers, otherwise, final });
  }

  withStatement() {
    const start = this.advance();
    const items = [];
    const parenthesized = !!this.match('(');
    do {
      const context = this.expression();
      let target = null;
      if (this.match('as')) {
        target = this.expression(41);
        if (target.type !== 'Name') this.error('with/as hiện chỉ hỗ trợ một tên đích.', { span: target.span });
      }
      items.push({ context, target: target?.name ?? null });
      if (!this.match(',')) break;
      if (parenthesized && this.at(')')) break;
    } while (true);
    if (parenthesized) this.expect(')');
    return node('With', start.span, { items, body: this.suite() });
  }


  matchStatement() {
    const start = this.advance();
    const subject = this.expressionList();
    this.expect(':');
    this.expectKind('NEWLINE', 'Cần xuống dòng sau tiêu đề match.');
    this.skipNewlines();
    this.expectKind('INDENT', 'Khối match cần được thụt lề.');
    const cases = [];
    this.skipNewlines();
    while (!this.kind('DEDENT') && !this.kind('EOF')) {
      if (!this.match('case')) this.error('Trong khối match chỉ cho phép các nhánh case.');
      const pattern = this.matchPattern();
      const guard = this.match('if') ? this.expression() : null;
      const body = this.suite();
      cases.push({ pattern, guard, body });
      this.skipNewlines();
    }
    this.expectKind('DEDENT', 'Khối match chưa kết thúc đúng cách.');
    if (!cases.length) this.error('Khối match cần ít nhất một nhánh case.');
    return node('Match', start.span, { subject, cases });
  }

  matchPattern() {
    const parts = [this.matchAtomPattern()];
    while (this.match('|')) parts.push(this.matchAtomPattern());
    return parts.length === 1 ? parts[0] : node('MatchOr', parts[0].span, { patterns: parts });
  }

  matchAtomPattern() {
    const token = this.current;
    if (token.value === '_') { this.advance(); return node('MatchWildcard', token.span); }
    if (token.value === '-' && this.peek().type === 'NUMBER') {
      this.advance();
      const num = this.advance();
      return node('MatchLiteral', token.span, { value: typeof num.value === 'bigint' ? -num.value : -num.value });
    }
    if (token.type === 'NUMBER' || token.type === 'STRING') {
      this.advance();
      return node('MatchLiteral', token.span, { value: token.value });
    }
    if (token.value === 'True' || token.value === 'False' || token.value === 'None') {
      this.advance();
      return node('MatchLiteral', token.span, { value: token.value === 'None' ? null : token.value === 'True' });
    }
    if (this.match('[')) {
      const elements = [];
      while (!this.at(']')) {
        elements.push(this.matchPattern());
        if (!this.match(',')) break;
      }
      this.expect(']');
      return node('MatchSeq', token.span, { elements });
    }
    if (this.match('(')) {
      if (this.match(')')) return node('MatchSeq', token.span, { elements: [] });
      const first = this.matchPattern();
      if (!this.match(',')) {
        this.expect(')');
        return first;
      }
      const elements = [first];
      while (!this.at(')')) {
        elements.push(this.matchPattern());
        if (!this.match(',')) break;
      }
      this.expect(')');
      return node('MatchSeq', token.span, { elements });
    }
    if (this.match('{')) {
      const entries = [];
      while (!this.at('}')) {
        const keyTok = this.current;
        if (keyTok.type !== 'STRING' && keyTok.type !== 'NUMBER') this.error('Khóa mẫu mapping phải là hằng số.');
        this.advance();
        this.expect(':');
        const pat = this.matchPattern();
        entries.push({ key: keyTok.value, pattern: pat });
        if (!this.match(',')) break;
      }
      this.expect('}');
      return node('MatchMap', token.span, { entries });
    }
    if (token.type === 'NAME') {
      this.advance();
      return node('MatchCapture', token.span, { name: token.value });
    }
    this.error(`Mẫu match không hợp lệ tại '${String(token.value)}'.`, token);
  }

  simpleStatement() {
    const token = this.current;
    if (UNSUPPORTED.has(token?.value)) this.error(`Chưa hỗ trợ cú pháp '${token.value}'.`);
    switch (token?.value) {
      case 'pass': case 'break': case 'continue':
        this.advance(); return node(token.value === 'pass' ? 'Pass' : token.value === 'break' ? 'Break' : 'Continue', token.span);
      case 'return':
        this.advance(); return node('Return', token.span, { value: this.lineEnd() ? null : this.expressionList() });
      case 'yield':
        this.advance();
        if (this.match('from')) return node('YieldFrom', token.span, { value: this.expressionList() });
        return node('Yield', token.span, { value: this.lineEnd() ? null : this.expressionList() });
      case 'raise': {
        this.advance();
        const value = this.lineEnd() ? null : this.expression();
        const cause = this.match('from') ? this.expression() : null;
        return node('Raise', token.span, { value, cause });
      }
      case 'assert': {
        this.advance();
        const test = this.expression();
        const message = this.match(',') ? this.expression() : null;
        return node('Assert', token.span, { test, message });
      }
      case 'import': return this.importStatement();
      case 'from': return this.fromStatement();
      case 'global': case 'nonlocal': {
        this.advance();
        const names = [this.name().value];
        while (this.match(',')) names.push(this.name().value);
        if (new Set(names).size !== names.length) this.error('Tên khai báo phạm vi bị trùng.', token);
        return node(token.value === 'global' ? 'Global' : 'Nonlocal', token.span, { names });
      }
      case 'del': {
        if (this.contextualName(this.current) && (['=', '(', '.', ',', ';'].includes(this.peek().value) || AUGMENTED.has(this.peek().value))) {
          break;
        }
        this.advance();
        const target = this.checkTarget(this.expressionList());
        return node('Delete', token.span, { target });
      }
      case 'const': {
        this.advance();
        const target = this.targetList();
        this.expect('=');
        return node('Assign', token.span, { targets: [target], value: this.expressionList(), constant: true });
      }
      case 'defer':
        this.advance(); return node('Defer', token.span, { value: this.expression() });
    }
    const value = this.expressionList();
    if (this.match('=')) {
      const targets = [this.checkTarget(value)];
      let rhs = this.expressionList();
      while (this.match('=')) {
        targets.push(this.checkTarget(rhs));
        rhs = this.expressionList();
      }
      return node('Assign', token.span, { targets, value: rhs, constant: false });
    }
    if (AUGMENTED.has(this.current?.value)) {
      const op = this.advance().value.slice(0, -1);
      const target = this.checkTarget(value);
      if (['Tuple', 'List'].includes(target.type)) this.error('Gán kết hợp không hỗ trợ tháo gói.', token);
      return node('AugAssign', token.span, { target, op, value: this.expressionList() });
    }
    if (this.match(':')) {
      this.expression();
      if (this.match('=')) {
        return node('Assign', token.span, { targets: [this.checkTarget(value)], value: this.expressionList(), constant: false });
      }
      return node('Pass', token.span);
    }
    if (this.at(':=')) this.error('Chưa hỗ trợ biểu thức gán :=.');
    return node('Expr', token.span, { value });
  }

  dottedName() {
    let result = this.name().value;
    while (this.match('.')) result += `.${this.name().value}`;
    return result;
  }

  importStatement() {
    const token = this.advance();
    const imports = [];
    do {
      const module = this.dottedName();
      const alias = this.match('as') ? this.name().value : null;
      imports.push({ module, alias });
    } while (this.match(','));
    return node('Import', token.span, { imports });
  }

  fromStatement() {
    const token = this.advance();
    let level = 0;
    while (['.', '..', '...'].includes(this.current?.value)) level += this.advance().value.length;
    const module = level && this.at('import') ? '' : this.dottedName();
    this.expect('import');
    const names = [];
    const parentheses = !!this.match('(');
    if (this.match('*')) names.push({ name: '*', alias: null });
    else {
      do {
        if (parentheses && this.at(')')) break;
        const name = this.name().value;
        const alias = this.match('as') ? this.name().value : null;
        names.push({ name, alias });
      } while (this.match(','));
    }
    if (!names.length) this.error('Danh sách import không được rỗng.');
    if (parentheses) this.expect(')');
    return node('FromImport', token.span, { module, level, names });
  }

  checkTarget(target) {
    if (target.type === 'Name') return target;
    if (target.type === 'Attribute' || target.type === 'Subscript' || target.type === 'Slice') {
      if (target.optional) this.error('Không được gán qua truy cập tùy chọn.', { span: target.span });
      return target;
    }
    if (target.type === 'Starred') {
      return this.checkTarget(target.value);
    }
    if (target.type === 'Tuple' || target.type === 'List') {
      if (!target.elements.length) this.error('Đích tháo gói không được rỗng.', { span: target.span });
      target.elements.forEach(value => this.checkTarget(value));
      return target;
    }
    this.error('Đích gán phải là tên, thuộc tính, phần tử hoặc mẫu tháo gói.', { span: target.span });
  }

  expressionList(min = 0) {
    const first = this.expression(min);
    if (!this.match(',')) return first;
    const elements = [first];
    while (!this.expressionEnd() && !this.at('in')) {
      elements.push(this.expression(min));
      if (!this.match(',')) break;
    }
    return node('Tuple', first.span, { elements });
  }

  comparisonOperator() {
    if (this.at('not') && this.peek().value === 'in') return 'not in';
    if (this.at('is') && this.peek().value === 'not') return 'is not';
    return COMPARISONS.has(this.current?.value) ? this.current.value : null;
  }

  expression(min = 0) {
    let left = this.prefix(min);
    while (true) {
      if (min <= 120 && ['(', '[', '?[', '.', '?.'].includes(this.current?.value)) {
        left = this.postfix(left);
        continue;
      }
      if (this.at('if') && min <= 5) {
        this.advance();
        const test = this.expression(6);
        this.conditionalElse();
        left = node('Conditional', left.span, { test, consequent: left, alternate: this.expression(5) });
        continue;
      }
      const comparison = this.comparisonOperator();
      if (comparison && min <= 40) {
        const operands = [left];
        const operators = [];
        let op;
        while ((op = this.comparisonOperator())) {
          this.advance();
          if (op.includes(' ')) this.advance();
          operators.push(op);
          operands.push(this.expression(41));
        }
        left = node('Compare', left.span, { operands, operators });
        continue;
      }
      const op = this.current?.value;
      const bp = BINDING.get(op);
      if (bp === undefined || bp < min) break;
      this.advance();
      const right = this.expression(op === '**' ? 100 : op === '??' ? bp : bp + 1);
      left = node(op === 'and' || op === 'or' || op === '??' ? 'Logical' : 'Binary', left.span, { op, left, right });
    }
    return left;
  }

  prefix(min = 0) {
    const token = this.advance();
    if (!token) this.error('Thiếu biểu thức.');
    if (UNSUPPORTED.has(token.value)) this.error(`Chưa hỗ trợ cú pháp '${token.value}'.`, token);
    if ((token.value === 'not' && min > 30) || (token.value === 'lambda' && min > 5)) {
      this.error(`Biểu thức '${token.value}' cần được đặt trong ngoặc ở vị trí này.`, token);
    }
    if (token.type === 'NUMBER') return node('Literal', token.span, { value: token.value });
    if (token.type === 'STRING' || token.type === 'FSTRING') return this.strings(token);
    if (token.value === 'True' || token.value === 'False' || token.value === 'None') {
      return node('Literal', token.span, { value: token.value === 'None' ? null : token.value === 'True' });
    }
    const contextual = this.contextualName(token);
    if (token.type === 'NAME' || token.value === 'in' || contextual) return node('Name', token.span, { name: contextual ?? token.value });
    if (token.value === '+' || token.value === '-' || token.value === '~' || token.value === 'not') {
      return node('Unary', token.span, { op: token.value, operand: this.expression(token.value === 'not' ? 30 : 100) });
    }
    if (token.value === 'await') {
      return node('Await', token.span, { value: this.expression(100) });
    }
    if (token.value === 'yield') {
      if (this.match('from')) return node('YieldFrom', token.span, { value: this.expressionList() });
      const val = (this.lineEnd() || this.at(')') || this.at(']') || this.at(',') || this.at(':')) ? null : this.expressionList();
      return node('Yield', token.span, { value: val });
    }
    if (token.value === 'lambda') {
      const params = this.parameters(':');
      this.expect(':');
      return node('Lambda', token.span, { params, value: this.expression() });
    }
    if (token.value === '(') {
      if (this.match(')')) return node('Tuple', token.span, { elements: [] });
      const result = this.expressionList();
      if (this.at('for')) {
        const loops = [];
        while (this.match('for')) {
          const target = this.targetList();
          this.expect('in');
          const iter = this.expression(6);
          const filters = [];
          while (this.match('if')) filters.push(this.expression(6));
          loops.push({ target, iter, filters });
        }
        this.expect(')');
        let stmt = node('Expr', token.span, { value: node('Yield', token.span, { value: result }) });
        for (let i = loops.length - 1; i >= 0; i--) {
          const { target, iter, filters } = loops[i];
          let body = [stmt];
          for (let f = filters.length - 1; f >= 0; f--) {
            body = [node('If', token.span, { branches: [{ test: filters[f], body }], otherwise: [] })];
          }
          stmt = node('For', token.span, { target, iterable: iter, body, otherwise: [] });
        }
        const genFn = node('Function', token.span, { name: '<genexpr>', params: [], body: [stmt], decorators: [], isAsync: false });
        return node('Call', token.span, { callee: genFn, args: [] });
      }
      this.expect(')');
      return result;
    }
    if (token.value === '[') return this.listLiteral(token);
    if (token.value === '{') return this.braceLiteral(token);
    if (token.value === '*') return node('Starred', token.span, { value: this.expression(41) });
    if (token.value === '**') this.error('Chưa hỗ trợ tháo gói có dấu * ở vị trí này.', token);
    this.error(`Thiếu biểu thức hợp lệ tại '${String(token.value)}'.`, token);
  }

  postfix(target) {
    const token = this.advance();
    if (token.value === '.' || token.value === '?.') {
      return node('Attribute', token.span, { target, name: this.attrName().value, optional: token.value === '?.' });
    }
    if (token.value === '(') {
      const args = [];
      const keywords = new Set();
      let seenKeyword = false;
      let seenKwstar = false;
      while (!this.at(')')) {
        let kind = 'positional';
        let name;
        if (this.match('**')) { kind = 'kwstar'; seenKwstar = true; }
        else if (this.match('*')) {
          if (seenKwstar) this.error('*args không được đứng sau **kwargs.');
          kind = 'star';
        } else if ((this.kind('NAME') || this.at('in') || this.contextualName()) && this.peek().value === '=') {
          name = this.name().value;
          this.advance();
          if (keywords.has(name)) this.error(`Đối số '${name}' bị truyền trùng.`);
          keywords.add(name);
          kind = 'keyword';
          seenKeyword = true;
        } else if (seenKeyword || seenKwstar) this.error('Đối số theo vị trí không được đứng sau đối số theo tên.');
        const value = this.expression();
        if (this.at('for')) this.error('Chưa hỗ trợ đối số generator.');
        args.push({ kind, ...(name === undefined ? {} : { name }), value });
        if (!this.match(',')) break;
      }
      this.expect(')');
      return node('Call', token.span, { callee: target, args });
    }
    const optional = token.value === '?[';
    if (this.at(']')) this.error('Chỉ số không được rỗng.');
    const start = this.at(':') ? null : this.expression();
    if (this.match(':')) {
      if (optional) this.error('Chưa hỗ trợ lát cắt tùy chọn.');
      const stop = this.at(':') || this.at(']') ? null : this.expression();
      const step = this.match(':') ? (this.at(']') ? null : this.expression()) : null;
      this.expect(']');
      return node('Slice', token.span, { target, start, stop, step });
    }
    let index = start;
    if (this.match(',')) {
      const elements = [start];
      while (!this.at(']')) {
        elements.push(this.expression());
        if (!this.match(',')) break;
      }
      index = node('Tuple', start.span, { elements });
    }
    this.expect(']');
    return node('Subscript', token.span, { target, index, optional });
  }

  listLiteral(token) {
    if (this.match(']')) return node('List', token.span, { elements: [] });
    const first = this.expression();
    if (this.at('for')) {
      const clauses = this.comprehensionClauses();
      this.expect(']');
      return node('Comprehension', token.span, { kind: 'list', element: first, key: null, clauses });
    }
    const elements = [first];
    while (this.match(',')) {
      if (this.at(']')) break;
      elements.push(this.expression());
    }
    this.expect(']');
    return node('List', token.span, { elements });
  }

  braceLiteral(token) {
    if (this.match('}')) return node('Dict', token.span, { pairs: [] });
    const first = this.expression();
    if (this.match(':')) {
      const value = this.expression();
      if (this.at('for')) {
        const clauses = this.comprehensionClauses();
        this.expect('}');
        return node('Comprehension', token.span, { kind: 'dict', key: first, element: value, clauses });
      }
      const pairs = [{ key: first, value }];
      while (this.match(',')) {
        if (this.at('}')) break;
        const key = this.expression();
        this.expect(':');
        pairs.push({ key, value: this.expression() });
      }
      this.expect('}');
      return node('Dict', token.span, { pairs });
    }
    if (this.at('for')) {
      const clauses = this.comprehensionClauses();
      this.expect('}');
      return node('Comprehension', token.span, { kind: 'set', key: null, element: first, clauses });
    }
    const elements = [first];
    while (this.match(',')) {
      if (this.at('}')) break;
      elements.push(this.expression());
    }
    this.expect('}');
    return node('Set', token.span, { elements });
  }

  comprehensionClauses() {
    const clauses = [];
    while (this.match('for')) {
      const target = this.targetList();
      const pattern = value => {
        if (value.type === 'Name') return value.name;
        if (value.type === 'List' || value.type === 'Tuple') return value.elements.map(pattern);
        this.error('Đích comprehension chỉ hỗ trợ tên và mẫu tháo gói.', { span: value.span });
      };
      this.expect('in');
      const iter = this.expression(6);
      const filters = [];
      while (this.match('if')) filters.push(this.expression(6));
      clauses.push({ target: pattern(target), iter, filters });
    }
    return clauses;
  }

  strings(first) {
    const parts = [];
    let formatted = false;
    let token = first;
    do {
      if (token.type === 'STRING') parts.push({ text: token.value });
      else { formatted = true; parts.push(...this.fstringParts(token)); }
      if (!this.kind('STRING') && !this.kind('FSTRING')) break;
      token = this.advance();
    } while (true);
    if (!formatted) return node('Literal', first.span, { value: parts.map(part => part.text).join('') });
    return node('Format', first.span, { parts });
  }

  fstringParts(token) {
    const tokenText = token.span ? this.source.slice(token.span.offset, token.span.endOffset) : '';
    const literal = tokenText.match(/^([rRfF]*)("{3}|'{3}|"|')/u);
    const raw = literal ? tokenText.slice(literal[0].length, -literal[2].length) : token.value;
    const isRaw = literal ? /r/iu.test(literal[1]) : false;
    const parts = [];
    let text = '';
    const fail = message => this.error(message, token);
    const flush = () => { if (text) { parts.push({ text }); text = ''; } };
    for (let i = 0; i < raw.length;) {
      if (raw[i] === '{' && raw[i + 1] === '{') { text += '{'; i += 2; continue; }
      if (raw[i] === '}' && raw[i + 1] === '}') { text += '}'; i += 2; continue; }
      if (raw[i] === '}') fail('Dấu } đơn lẻ trong f-string.');
      if (raw[i] !== '{') {
        if (!isRaw && raw[i] === '\\' && i + 1 < raw.length) {
          const escapes = { n: '\n', r: '\r', t: '\t', b: '\b', f: '\f', v: '\v', a: '\x07', '\\': '\\', "'": "'", '"': '"' };
          const next = raw[i + 1];
          if (next === '{' || next === '}') { text += '\\'; i++; }
          else if (Object.hasOwn(escapes, next)) { text += escapes[next]; i += 2; }
          else if (['x', 'u', 'U'].includes(next)) {
            const count = next === 'x' ? 2 : next === 'u' ? 4 : 8;
            const digits = raw.slice(i + 2, i + 2 + count);
            if (digits.length !== count || !/^[0-9a-f]+$/iu.test(digits)) fail('Escape Unicode không hợp lệ trong f-string.');
            const point = Number.parseInt(digits, 16);
            if (point > 0x10ffff) fail('Mã Unicode vượt giới hạn trong f-string.');
            text += String.fromCodePoint(point);
            i += 2 + count;
          } else if (/[0-7]/u.test(next)) {
            const digits = raw.slice(i + 1).match(/^[0-7]{1,3}/u)[0];
            text += String.fromCodePoint(Number.parseInt(digits, 8));
            i += 1 + digits.length;
          } else if (next === '\n') i += 2;
          else if (next === '\r' && raw[i + 2] === '\n') i += 3;
          else { text += `\\${next}`; i += 2; }
        } else text += raw[i++];
        continue;
      }
      flush();
      const begin = ++i;
      const nesting = [];
      let quote = null;
      let triple = false;
      let separator = -1;
      let close = -1;
      for (; i < raw.length; i++) {
        const c = raw[i];
        if (quote) {
          if (c === '\\') { i++; continue; }
          if (triple ? raw.slice(i, i + 3) === quote.repeat(3) : c === quote) {
            if (triple) i += 2;
            quote = null;
          }
          continue;
        }
        if (c === '"' || c === "'") {
          quote = c;
          triple = raw.slice(i, i + 3) === c.repeat(3);
          if (triple) i += 2;
          continue;
        }
        if (c === '(' || c === '[' || c === '{') { nesting.push(c); continue; }
        if (c === ')' || c === ']' || (c === '}' && nesting.length)) {
          const opening = nesting.pop();
          if ((opening === '(' && c !== ')') || (opening === '[' && c !== ']') || (opening === '{' && c !== '}') || !opening) {
            fail('Ngoặc không khớp trong f-string.');
          }
          continue;
        }
        if (!nesting.length && separator < 0 && ((c === '!' && raw[i + 1] !== '=') || c === ':')) separator = i;
        if (!nesting.length && c === '}') { close = i; break; }
      }
      if (close < 0) fail('Trường f-string thiếu dấu }.');
      const endExpression = separator < 0 ? close : separator;
      const source = raw.slice(begin, endExpression).trim();
      if (!source) fail('Trường f-string không được rỗng.');
      if (source.endsWith('=') && !/[!<>=]=$/.test(source)) fail('Chưa hỗ trợ trường gỡ lỗi = trong f-string.');
      let conversion = null;
      let spec = '';
      let cursor = endExpression;
      if (raw[cursor] === '!') {
        conversion = raw[++cursor];
        if (!['s', 'r'].includes(conversion)) fail('f-string chỉ hỗ trợ chuyển đổi !s hoặc !r.');
        cursor++;
      }
      if (raw[cursor] === ':') { spec = raw.slice(cursor + 1, close); cursor = close; }
      if (cursor !== close) fail('Chuyển đổi f-string không hợp lệ.');
      if (spec.includes('{') || spec.includes('}')) fail('Chưa hỗ trợ định dạng f-string lồng biểu thức.');
      const parser = new Parser(source, this.filename);
      const original = token.span;
      if (original) {
        const tokenText = this.source.slice(original.offset, original.endOffset);
        const quoteIndex = tokenText.search(/["']/);
        const prefixLength = quoteIndex < 0 ? 2 : quoteIndex + (tokenText.slice(quoteIndex, quoteIndex + 3) === tokenText[quoteIndex].repeat(3) ? 3 : 1);
        const leading = raw.slice(begin, endExpression).length - raw.slice(begin, endExpression).trimStart().length;
        const preceding = raw.slice(0, begin + leading);
        const lines = preceding.split('\n');
        const lineShift = lines.length - 1;
        const columnShift = lineShift ? [...lines.at(-1)].length : original.column - 1 + prefixLength + [...preceding].length;
        for (const item of parser.tokens) {
          const span = item.span;
          if (!span) continue;
          item.span = { ...span, line: span.line + original.line - 1 + lineShift, endLine: span.endLine + original.line - 1 + lineShift,
            column: span.column + (span.line === 1 ? columnShift : 0), endColumn: span.endColumn + (span.endLine === 1 ? columnShift : 0),
            offset: span.offset + original.offset + prefixLength + begin + leading,
            endOffset: span.endOffset + original.offset + prefixLength + begin + leading };
        }
      }
      if (this.source) parser.source = this.source;
      parts.push({ expression: parser.expressionOnly(), conversion, spec });
      i = close + 1;
    }
    flush();
    return parts;
  }
}

export function parse(source, filename = '<string>') { return new Parser(source, filename).parse(); }
