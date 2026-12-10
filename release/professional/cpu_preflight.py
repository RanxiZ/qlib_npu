"""CPU-only install/config/identity gate; never invokes NPU availability or qlib.init.
Activate .venv, cd examples, then:
qrun --delivery-check-only /absolute/path/to/clone
"""
import hashlib
import json
import pickle
import importlib
import importlib.metadata
import shutil
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[2]
import torch
import torch_npu  # register the installed backend, without probing device availability
assert torch.npu.is_initialized() is False
import yaml
from qlib.contrib.model.GRU_NPU import GRUNPUModel
from qlib.contrib.model import npu_rnn
from qlib.contrib.model.gru_gspec16 import GRU_GSPEC16, GSPEC16Network
import qlib

modules = [qlib, importlib.import_module('qlib.cli.run'),
           importlib.import_module('qlib.contrib.model.gru_gspec16'),
           importlib.import_module('qlib.contrib.model.GRU_NPU'), npu_rnn,
           importlib.import_module('qlib.contrib.model.infer_utils'),
           importlib.import_module('qlib.contrib.model.torch_device')]
assert 'qlib.cli.run' in sys.modules
# A wheel install must own every loaded module, independently of clone cwd.
installed_hashes = {}
for module in modules:
    loaded = Path(module.__file__).resolve()
    assert loaded.is_relative_to(root / '.venv'), str(loaded)
    relative = loaded.relative_to(Path(qlib.__file__).resolve().parent)
    source = root / 'qlib' / relative
    digest = hashlib.sha256(loaded.read_bytes()).hexdigest()
    assert digest == hashlib.sha256(source.read_bytes()).hexdigest(), str(loaded)
    installed_hashes[module.__name__] = {'path': str(loaded), 'sha256': digest}
# runpy through the real qrun preserves its normal console-script sys.path.
assert Path(sys.path[0]).absolute() == root / '.venv/bin', sys.path[0]
for name in ('rolling', 'expanding'):
    extension = importlib.import_module('qlib.data._libs.' + name)
    loaded = Path(extension.__file__).resolve()
    assert loaded.is_relative_to(root / '.venv'), str(loaded)
    assert loaded.suffix == '.so', str(loaded)
    installed_hashes[extension.__name__] = {'path': str(loaded), 'sha256': hashlib.sha256(loaded.read_bytes()).hexdigest()}
venv = root / '.venv'
assert Path(sys.prefix).resolve() == venv.resolve(), sys.prefix
# Keep the executable's textual location: venv/bin/python may be a symlink.
assert Path(sys.executable).absolute().parent == venv / 'bin', sys.executable
qrun = shutil.which('qrun')
assert qrun and Path(qrun).absolute().parent == venv / 'bin', qrun
qrun_text = Path(qrun).read_text()
shebang = qrun_text.splitlines()[0]
assert shebang.startswith('#!'), shebang
interpreter = Path(shebang[2:].strip())
assert interpreter.is_absolute() and interpreter.parent == venv / 'bin', shebang
entries = [ep for ep in importlib.metadata.entry_points(group='console_scripts')
           if ep.name == 'qrun']
assert entries and all(ep.value == 'qlib.cli.run:run' for ep in entries), entries
assert 'from qlib.cli.run import run' in qrun_text, qrun_text
assert torch.npu.is_initialized() is False
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(root/'qlib/contrib/model/GRU_NPU.py') == 'c1493c69421f8ff71c1df706969b4b050675a6dc0e824fa3a72ff74f61531594'
assert sha(root/'qlib/contrib/model/npu_rnn.py') == 'c7ea94b3293ea04b390befa15f86eac1ee13ad0f381879ba021a63c59f4610eb'
assert sha(root/'restore/npu.yaml') == '26b44bcbf060a2a9dded8a3ccc482fbeb00f1df227a948f302c69d027b6407f5'
frozen = yaml.safe_load((root/'restore/npu.yaml').read_text())
actual = yaml.safe_load((root/'examples/benchmarks/GRU/workflow_config_gru_Alpha158.yaml').read_text())
frozen['task']['model']['class'] = 'GRU_GSPEC16'
frozen['task']['model']['module_path'] = 'qlib.contrib.model.gru_gspec16'
frozen['qlib_init']['provider_uri'] = '~/.qlib/qlib_data/cn_data'
assert actual == frozen
native = npu_rnn.gru_layer_forward
torch.manual_seed(20261123)
original = GRUNPUModel(d_feat=20, hidden_size=64, num_layers=2, dropout=0.)
optimizer = torch.optim.Adam(original.parameters(), lr=.0002)
params = list(original.parameters())
state = original.state_dict()
rng = torch.get_rng_state().clone()
wrapped = GSPEC16Network(original)
assert torch.equal(rng, torch.get_rng_state())
assert wrapped.rnn is original.rnn and wrapped.fc_out is original.fc_out
assert list(wrapped.state_dict()) == list(state)
assert all(a is b for a, b in zip(params, wrapped.parameters()))
assert all(a is b for a, b in zip(params, optimizer.param_groups[0]['params']))
assert not optimizer.state
for k, v in state.items():
    assert torch.equal(v, wrapped.state_dict()[k])
x = torch.randn(2, 3, 20)
for training in (True, False):
    original.train(training)
    wrapped.train(training)
    assert torch.equal(original(x), wrapped(x))
wrapped.load_state_dict(state)
model = GRU_GSPEC16.__new__(GRU_GSPEC16)
model.GRU_model = wrapped
try:
    with model._phase('train'):
        assert wrapped.phase == 'train'
        raise ValueError('phase restoration probe')
except ValueError:
    pass
assert wrapped.phase is None
assert npu_rnn.gru_layer_forward is native
model.train_optimizer = optimizer
restored = pickle.loads(pickle.dumps(model))
assert all(a is b for a, b in zip(restored.GRU_model.parameters(), restored.train_optimizer.param_groups[0]['params']))
assert torch.equal(restored.GRU_model(x), wrapped(x))
# Include every Qlib module loaded during CPU execution, including late imports.
namespace_modules = []
for name, module in sorted(list(sys.modules.items())):
    if name != 'qlib' and not name.startswith('qlib.'):
        continue
    filename = getattr(module, '__file__', None)
    if filename is None:
        assert getattr(module, '__path__', None) is not None, name
        namespace_modules.append({'module': name, 'status': 'namespace without file; hash skipped',
                                  'search_locations': list(module.__path__)})
        continue
    loaded = Path(filename).resolve()
    assert loaded.is_relative_to(root / '.venv'), (name, str(loaded))
    digest = hashlib.sha256(loaded.read_bytes()).hexdigest()
    if loaded.suffix == '.py':
        relative = loaded.relative_to(Path(qlib.__file__).resolve().parent)
        source = root / 'qlib' / relative
        assert source.is_file(), (name, str(source))
        assert digest == hashlib.sha256(source.read_bytes()).hexdigest(), (name, str(loaded))
        kind = 'Python source matched clone'
    elif loaded.suffix == '.so':
        kind = 'compiled extension in venv'
    else:
        raise AssertionError(('unexpected Qlib module file format', name, str(loaded)))
    installed_hashes[name] = {'path': str(loaded), 'sha256': digest, 'kind': kind}
assert torch.npu.is_initialized() is False
print(json.dumps({'status': 'passed', 'torch': torch.__version__, 'qlib': qlib.__file__, 'loaded_modules': installed_hashes, 'namespace_modules': namespace_modules,
                  'checks': ['clone module ownership', 'venv executable and qrun entrypoint', 'NPU remains uninitialized', 'frozen identities', 'full configuration equality',
                             'same parameter objects/order', 'optimizer identity',
                             'no initialization RNG consumption', 'CPU original path equality',
                             'state restore', 'whole model pickle roundtrip', 'phase exception restoration', 'no global replacement'],
                  'npu_execution': False}, indent=2))
