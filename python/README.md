# `kyn-vm` — Python Host Bridge for Kyn (`.ksnap`)

Zero-dependency Python host bridge allowing Python applications to run durable, sandboxed Kyn workflows, freeze `.ksnap` continuations, fork parallel branches, and resume across processes.

## Installation

```bash
pip install kyn-vm
```

Requires **Node.js >= 18** (`kyn-engine` / Kyn CLI) available on `PATH` or passed via `KynVM(kyn_bin=...)`.

```bash
npm install -g kyn-engine
```

## Quick Start

```python
from kyn_vm import KynVM

vm = KynVM()
res = vm.run(
    '''
total = 0
for i in range(100):
    total += i
print("done", total)
''',
    max_steps=150,
    preempt=True,
    freeze_path="checkpoint.ksnap",
)
print(res.status, res.bytes)

# Inspect, fork, and resume a suspended .ksnap timeline
info = vm.inspect("checkpoint.ksnap")
vm.fork("checkpoint.ksnap", "branch_a.ksnap")
resumed = vm.resume("branch_a.ksnap", resume_val=42)
print(resumed.stdout)
```

## Links

- **GitHub:** https://github.com/tranhuykhang31032013-koocbiet/Kyn
- **npm (`kyn-engine`):** https://www.npmjs.com/package/kyn-engine
- **Live Playground:** https://tranhuykhang31032013-koocbiet.github.io/Kyn/playground/
- **License:** MPL-2.0
