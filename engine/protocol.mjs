export const VERSION = '1.1.7';
export const VERSION_NAME = 'Ascension';
export const BYTECODE_VERSION = 2;

export const OPCODES = Object.freeze([
  'CONST', 'LOAD', 'STORE', 'DELETE', 'POP', 'DUP', 'ROT2', 'BINARY', 'UNARY',
  'COMPARE', 'JUMP', 'JUMP_IF_FALSE', 'JUMP_IF_TRUE', 'JUMP_IF_NOT_NULL',
  'BUILD_LIST', 'BUILD_TUPLE', 'BUILD_SET', 'BUILD_DICT', 'GET_ITEM', 'GET_SLICE',
  'GET_ATTR', 'SET_ATTR', 'SET_ITEM', 'UNPACK', 'UNPACK_STAR', 'UNPACK_STARRED', 'CALL', 'MAKE_FUNCTION', 'RETURN',
  'ITER', 'FOR_NEXT', 'BUILD_CLASS', 'TRY', 'RAISE', 'ASSERT', 'IMPORT',
  'COMPREHENSION', 'FORMAT', 'WITH', 'DEFER', 'DECLARE_CONST', 'STORE_GLOBAL',
  'STORE_NONLOCAL', 'INPLACE', 'SET_SLICE', 'DELETE_ATTR', 'DELETE_ITEM',
  'DELETE_SLICE', 'DELETE_GLOBAL', 'DELETE_NONLOCAL', 'YIELD', 'AWAIT', 'HALT',
]);

export function chunk(name, filename, instructions = []) {
  return { version: BYTECODE_VERSION, name, filename, instructions };
}
