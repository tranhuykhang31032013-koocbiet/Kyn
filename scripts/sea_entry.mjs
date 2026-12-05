import { main } from '../engine/cli.mjs';

main().then((code) => {
  process.exitCode = code ?? 0;
});
