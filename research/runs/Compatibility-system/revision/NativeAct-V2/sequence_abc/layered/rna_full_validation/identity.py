"""Content-addressed identity for a shared FP32/H64 GRU cell package."""
import hashlib
import json
from pathlib import Path
import re

SHA = re.compile(r'[0-9a-f]{64}')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fail_if(condition, message):
    if condition:
        raise ValueError(message)


def read_revision(path, expected_sha):
    fail_if(not SHA.fullmatch(expected_sha) or digest(path) != expected_sha,
            'revision manifest SHA mismatch')
    data = json.loads(path.read_text())
    fail_if(data.get('schema') != 1 or data.get('scope') != 'aten-gru-cell-fp32-h64',
            'unsupported revision contract')
    fail_if(not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,63}', data['version']),
            'invalid version')
    fail_if(data.get('implementation') not in {
        'manual-ascendc', 'cannbot-assisted', 'cannbot-generated', 'cannbot-tuned'
    }, 'implementation origin missing')
    for field in ('changed_mechanism','native_evidence','execution_evidence','unknown'):
        fail_if(not isinstance(data.get(field), str) or not data[field].strip(), f'missing {field}')
    wrapper = data.get('wrapper')
    files = data['files']
    fail_if(wrapper not in files or Path(wrapper).suffix != '.py', 'wrapper identity missing')
    fail_if(not any(Path(name).suffix=='.so' for name in files), 'shared library identity missing')
    root = path.resolve().parent
    for name, checksum in files.items():
        component = root / name
        fail_if(Path(name).name!=name or component.is_symlink() or
                component.suffix not in ('.py','.so','.asc','.cpp','.h') or
                not SHA.fullmatch(checksum) or digest(component)!=checksum,
                f'unverified revision file: {name}')
    # Reject undeclared runtime code, including Python import shadowing files.
    actual = {p.name for p in root.iterdir() if p.name != path.name}
    fail_if(actual != set(files), 'revision directory has undeclared files')
    return data
