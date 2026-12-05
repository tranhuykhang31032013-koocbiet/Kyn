import { KynError } from './diagnostics.mjs';

const ENGLISH = new Set(('if elif else while for in def return class try except finally raise assert import from as with break continue pass and or not is True False None lambda global nonlocal del async await yield match case const defer').split(' '));
const OPERATORS = [
  '**=', '//=', '<<=', '>>=', '..=', '??=', '...',
  '**', '//', '<<', '>>', '==', '!=', '<=', '>=', '+=', '-=', '*=', '/=',
  '%=', '@=', '&=', '|=', '^=', ':=', '->', '|>', '??', '?.', '?[', '..',
  '+', '-', '*', '/', '%', '@', '&', '|', '^', '~', '<', '>', '=', ':',
  ',', '.', ';', '(', ')', '[', ']', '{', '}',
];
const START_NAME = /[\p{ID_Start}_]/u;
const CONTINUE_NAME = /[\p{ID_Continue}_]/u;

export class Lexer {
  constructor(source, filename = '<string>') {
    this.source = source.charCodeAt(0) === 0xfeff ? source.slice(1) : source;
    this.filename = filename;
    this.offset = 0;
    this.line = 1;
    this.column = 1;
    this.tokens = [];
    this.indents = [0];
    this.brackets = [];
    this.lineStart = true;
    this.lineHasCode = false;
  }

  position() {
    return { filename: this.filename, line: this.line, column: this.column, offset: this.offset };
  }

  span(start) {
    return { ...start, endLine: this.line, endColumn: this.column, endOffset: this.offset };
  }

  error(message, start = this.position(), code = 'E_LEX') {
    throw new KynError(code, message, this.span(start));
  }

  peek(ahead = 0) {
    return this.source[this.offset + ahead] ?? '';
  }

  advance() {
    const char = String.fromCodePoint(this.source.codePointAt(this.offset));
    this.offset += char.length;
    if (char === '\n') {
      this.line++;
      this.column = 1;
    } else {
      this.column++;
    }
    return char;
  }

  emit(type, value, start = this.position()) {
    const token = { type, value, span: this.span(start) };
    this.tokens.push(token);
    if (!['INDENT', 'DEDENT', 'NEWLINE', 'EOF'].includes(type)) this.lineHasCode = true;
    return token;
  }

  indentation() {
    const start = this.position();
    let count = 0;
    let spaces = false;
    let tabs = false;
    while (this.peek() === ' ' || this.peek() === '\t') {
      if (this.peek() === '\t') {
        tabs = true;
        count += 8 - count % 8;
      } else {
        spaces = true;
        count++;
      }
      this.advance();
    }
    this.lineStart = false;
    if (this.brackets.length || ['#', '\r', '\n', ''].includes(this.peek())) return;
    if (spaces && tabs) this.error('Không trộn tab và dấu cách trong thụt lề.', start, 'E_INDENT');
    const previous = this.indents.at(-1);
    if (count > previous) {
      if (this.indents.length >= 128) this.error('Khối lệnh lồng nhau vượt giới hạn 128 tầng.', start, 'E_DEPTH');
      this.indents.push(count);
      this.emit('INDENT', count, start);
    } else if (count < previous) {
      while (count < this.indents.at(-1)) {
        this.indents.pop();
        this.emit('DEDENT', count, start);
      }
      if (count !== this.indents.at(-1)) this.error('Thụt lề không khớp khối lệnh trước.', start, 'E_INDENT');
    }
  }

  number() {
    const start = this.position();
    const text = this.source.slice(this.offset);
    let matched;
    if (/^0[xXbBoO]/u.test(text)) {
      matched = text.match(/^0(?:[xX][0-9a-fA-F](?:_?[0-9a-fA-F])*|[bB][01](?:_?[01])*|[oO][0-7](?:_?[0-7])*)/u)?.[0];
      if (!matched) this.error('Số nguyên theo cơ số không hợp lệ.', start);
    } else {
      matched = text.match(/^(?:(?:[0-9](?:_?[0-9])*)(?:\.(?!\.)(?:[0-9](?:_?[0-9])*)?)?|\.[0-9](?:_?[0-9])*)(?:[eE][+-]?[0-9](?:_?[0-9])*)?/u)?.[0];
    }
    if (!matched) this.error('Số không hợp lệ.', start);
    for (let index = 0; index < matched.length; index++) this.advance();
    if (CONTINUE_NAME.test(this.peek()) || /^[0-9]$/u.test(this.peek())) this.error('Ký tự không hợp lệ ngay sau số.', start);
    const cleaned = matched.replaceAll('_', '');
    if (/^0[0-9]+$/u.test(cleaned) && /[1-9]/u.test(cleaned)) this.error('Số nguyên thập phân không được có số 0 ở đầu.', start);
    const isFloat = !/^0[xXbBoO]/u.test(cleaned) && /[.eE]/u.test(cleaned);
    const value = isFloat ? Number(cleaned) : BigInt(cleaned);
    if (isFloat && !Number.isFinite(value)) this.error('Số thực vượt giới hạn biểu diễn.', start);
    this.emit('NUMBER', value, start);
  }

  string(prefix = '') {
    const start = this.position();
    for (let index = 0; index < prefix.length; index++) this.advance();
    const quote = this.advance();
    const triple = this.peek() === quote && this.peek(1) === quote;
    if (triple) { this.advance(); this.advance(); }
    const terminator = triple ? quote.repeat(3) : quote;
    const raw = prefix.toLowerCase().includes('r');
    const formatted = prefix.toLowerCase().includes('f');
    let value = '';
    while (this.offset < this.source.length) {
      if (this.source.startsWith(terminator, this.offset)) {
        for (let index = 0; index < terminator.length; index++) this.advance();
        this.emit(formatted ? 'FSTRING' : 'STRING', value, start);
        return;
      }
      const char = this.advance();
      if (!triple && (char === '\n' || char === '\r')) this.error('Chuỗi chưa đóng trước khi xuống dòng.', start);
      if (char !== '\\') { value += char; continue; }
      if (this.offset >= this.source.length) this.error('Chuỗi chưa được đóng.', start);
      const escaped = this.advance();
      if (raw) { value += `\\${escaped}`; continue; }
      if (escaped === '\n') continue;
      if (escaped === '\r' && this.peek() === '\n') { this.advance(); continue; }
      const simple = { n: '\n', r: '\r', t: '\t', b: '\b', f: '\f', v: '\v', a: '\x07', '\\': '\\', "'": "'", '"': '"' };
      if (Object.hasOwn(simple, escaped)) { value += simple[escaped]; continue; }
      if (['x', 'u', 'U'].includes(escaped)) {
        const digits = escaped === 'x' ? 2 : escaped === 'u' ? 4 : 8;
        const hex = this.source.slice(this.offset, this.offset + digits);
        if (hex.length !== digits || !/^[0-9a-fA-F]+$/u.test(hex)) this.error('Escape Unicode không hợp lệ.', start);
        for (let index = 0; index < digits; index++) this.advance();
        const point = Number.parseInt(hex, 16);
        if (point > 0x10ffff) this.error('Mã Unicode vượt giới hạn.', start);
        value += String.fromCodePoint(point);
      } else if (/[0-7]/u.test(escaped)) {
        let octal = escaped;
        while (octal.length < 3 && /^[0-7]$/u.test(this.peek())) octal += this.advance();
        value += String.fromCodePoint(Number.parseInt(octal, 8));
      } else {
        value += `\\${escaped}`;
      }
    }
    this.error('Chuỗi chưa được đóng.', start);
  }

  name() {
    const start = this.position();
    let value = this.advance();
    while (this.peek() && CONTINUE_NAME.test(String.fromCodePoint(this.source.codePointAt(this.offset)))) value += this.advance();
    value = value.normalize('NFC');
    if (['r', 'f', 'rf', 'fr', 'R', 'F', 'RF', 'FR', 'rF', 'Rf', 'fR', 'Fr'].includes(value) && ['"', "'"].includes(this.peek())) {
      this.offset = start.offset;
      this.line = start.line;
      this.column = start.column;
      this.string(value);
      return;
    }
    this.emit(ENGLISH.has(value) ? 'KW' : 'NAME', value, start);
  }

  operator() {
    const start = this.position();
    const operator = OPERATORS.find(op => this.source.startsWith(op, this.offset));
    if (!operator) this.error(`Ký tự không hợp lệ: ${JSON.stringify(this.peek())}.`, start);
    for (let index = 0; index < operator.length; index++) this.advance();
    if (['(', '[', '{', '?['].includes(operator)) {
      if (this.brackets.length >= 128) this.error('Dấu ngoặc lồng nhau vượt giới hạn 128 tầng.', start, 'E_DEPTH');
      this.brackets.push({ operator: operator === '?[' ? '[' : operator, start });
    }
    if ([')', ']', '}'].includes(operator)) {
      const open = this.brackets.pop();
      const pairs = { ')': '(', ']': '[', '}': '{' };
      if (!open || open.operator !== pairs[operator]) this.error('Dấu ngoặc đóng không khớp.', start);
    }
    this.emit('OP', operator, start);
  }

  scan() {
    while (this.offset < this.source.length) {
      if (this.lineStart) this.indentation();
      if (this.offset >= this.source.length) break;
      const char = this.peek();
      if (char === ' ' || char === '\t' || char === '\f') { this.advance(); continue; }
      if (char === '#') {
        while (this.peek() && !['\r', '\n'].includes(this.peek())) this.advance();
        continue;
      }
      if (char === '\r' || char === '\n') {
        const start = this.position();
        if (char === '\r') {
          this.advance();
          if (this.peek() !== '\n') this.error('Dùng LF hoặc CRLF để xuống dòng.', start);
        }
        this.advance();
        if (!this.brackets.length && this.lineHasCode) {
          this.emit('NEWLINE', '\n', start);
          this.lineHasCode = false;
        }
        this.lineStart = true;
        continue;
      }
      if (char === '\\') {
        const start = this.position();
        this.advance();
        if (this.peek() === '\r') this.advance();
        if (this.peek() !== '\n') this.error('Sau dấu nối dòng phải là xuống dòng.', start);
        this.advance();
        while (this.peek() === ' ' || this.peek() === '\t') this.advance();
        this.lineStart = false;
        continue;
      }
      if (['"', "'"].includes(char)) { this.string(); continue; }
      if (/^[0-9]$/u.test(char) || (char === '.' && /^[0-9]$/u.test(this.peek(1)))) { this.number(); continue; }
      const point = String.fromCodePoint(this.source.codePointAt(this.offset));
      if (START_NAME.test(point)) { this.name(); continue; }
      this.operator();
    }
    if (this.brackets.length) this.error('Dấu ngoặc chưa được đóng.', this.brackets.at(-1).start);
    if (this.lineHasCode) this.emit('NEWLINE', '\n');
    while (this.indents.length > 1) { this.indents.pop(); this.emit('DEDENT', this.indents.at(-1)); }
    this.emit('EOF', null);
    return this.tokens;
  }

}

export const LANGUAGE_KEYWORDS = Object.freeze([...ENGLISH]);

export function lex(source, filename = '<string>') {
  if (typeof source !== 'string') throw new TypeError('Mã nguồn phải là chuỗi.');
  return new Lexer(source, filename).scan();
}
