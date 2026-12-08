"""Run in a fresh CPU process: no tensor-factory warmup before the assertion."""
import ast,builtins,types,sys
from pathlib import Path
import torch
root=Path(sys.argv[1])
source=root/'qlib/contrib/model/tcn_npu_v102/runtime.py'
node=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='bind')
ns={'types':types,'builtins':builtins}
exec(compile(ast.Module(body=[node],type_ignores=[]),'bind','exec'),ns)
module=types.ModuleType('cold_bind_example')
exec('def factory(): return torch.tensor([1, 2], dtype=torch.int32)',module.__dict__)
context=ns['bind'](module,{'torch':torch})
result=context['factory']()
assert result.tolist()==[1,2] and result.dtype==torch.int32
assert context['__name__']==module.__name__ and context['__builtins__'] is builtins.__dict__
print('COLD_BIND_CPU_PASS')
