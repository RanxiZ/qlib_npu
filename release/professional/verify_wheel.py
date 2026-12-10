"""Verify a built wheel's complete Python tree and required host extensions."""
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile

root = Path(__file__).resolve().parents[2]
wheel = Path(sys.argv[1]).resolve()
with ZipFile(wheel) as archive:
    names = set(archive.namelist())
    sources = sorted(p for p in (root / 'qlib').rglob('*.py') if '__pycache__' not in p.parts)
    for source in sources:
        name = source.relative_to(root).as_posix()
        assert name in names, f'missing Python subpackage file: {name}'
        assert archive.read(name) == source.read_bytes(), f'wheel/source mismatch: {name}'
    for helper in ('gru_gspec16', 'GRU_NPU', 'npu_rnn', 'infer_utils', 'torch_device'):
        assert f'qlib/contrib/model/{helper}.py' in names
    extensions = {}
    for name in ('rolling', 'expanding'):
        matching = sorted(n for n in names if n.startswith(f'qlib/data/_libs/{name}.') and n.endswith('.so'))
        assert len(matching) == 1, (name, matching)
        extensions[name] = matching[0]
    entry = next(n for n in names if n.endswith('.dist-info/entry_points.txt'))
    assert 'qrun = qlib.cli.run:run' in archive.read(entry).decode()
    result = {'wheel': str(wheel), 'sha256': hashlib.sha256(wheel.read_bytes()).hexdigest(),
              'python_files_checked': len(sources), 'extensions': extensions,
              'qlib_members': sorted(n for n in names if n.startswith('qlib/'))}
print(json.dumps(result, indent=2))
