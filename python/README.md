# `kyn_vm` — Python Host Bridge for Kyn (`.ksnap`)

Zero-dependency Python bridge allowing Python applications to run durable, sandboxed Kyn workflows, freeze `.ksnap` continuations, fork parallel branches, and resume across processes.

## Usage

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
```
