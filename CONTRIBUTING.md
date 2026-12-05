# Contributing to Kyn

## Workflow
1. Fork and create a branch `feat/<description>` or `fix/<description>`.
2. Keep changes focused and accompanied by tests in `engine/tests/*.test.mjs`.
3. Run checks before pushing:
   ```sh
   npm run lint
   npm test
   node engine/cli.mjs bench --json
   ```
4. Document user-facing changes in `CHANGELOG.md`.
   The canonical version lives in `package.json`, `editors/vscode/package.json`, and `engine/protocol.mjs`.

## Style
- Pure ESM JavaScript (`engine/`, `playground/`) targeting **Node.js >= 18** with **zero external runtime dependencies** and **zero `node:*` imports in `playground/browser_runtime.mjs`**.
- Use 2-space indentation and **LF line endings** across text files (`.gitattributes`).
- Keep language syntax Python-ergonomic and English-only; localized user diagnostics belong in `engine/i18n.mjs`.

## Testing
- Run `npm test` (`node --test engine/tests/*.test.mjs`) and verify `0` failures.
- Snapshot/continuation changes must include roundtrip tests in `engine/tests/ksnap.test.mjs` verifying frame preservation, cycle-safe heap graphs, `fork()` isolation, and `E_SNAPSHOT_MISMATCH`.

## License
- All contributions are licensed under **MPL-2.0** (see [LICENSE](./LICENSE)).
