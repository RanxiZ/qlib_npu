"""Render the standalone A100 witness from the same diagnostic source."""
from pathlib import Path

here = Path(__file__).resolve().parent
src = (here/'n_boundary.py').read_text()
witness = (here.parent/'witness.py').read_text()
helpers = witness[witness.index('def controlled'):witness.index('def native')] + witness[
    witness.index('def fingerprint'):witness.index('def compact')]
src = (src[:src.index('import torch')]+'import hashlib\nimport torch\n\n'+helpers+
       src[src.index('# Mirror the source'):src.index('ASC =')]+src[src.index('COLS ='):])
a,b = src.index("    if platform == 'cuda':",src.index('def build')),src.index('    subprocess.run')
src = src[:a]+'''    cmd = ["nvcc","-arch=sm_80","--fmad=false","--ftz=false","--prec-div=true",
           "-Xcompiler","-fPIC","-shared","-O2"]
'''+src[b:]
a,b = src.index('    if platform ==',src.index('def main')), src.index('    args =')
src = src[:a]+'''    assert 'A100' in torch.cuda.get_device_name()
    assert torch.__version__ == '2.10.0a0+b4e4ee81d3.nv25.12' and torch.version.cuda == '13.1'
    sync = torch.cuda.synchronize
    stream = torch.cuda.current_stream().cuda_stream
'''+src[b:]
a,b = src.index('    if platform ==',src.index('    args =')),src.index('    assert saved.shape')
src = src[:a]+'''    y, saved = torch.ops.aten._thnn_fused_gru_cell(*x)
'''+src[b:]
src = src.replace("device=torch.cuda.get_device_name() if platform=='cuda' else torch.npu.get_device_name(0)", "device=torch.cuda.get_device_name(),\n                   nvcc=subprocess.check_output(['nvcc','--version'],text=True).splitlines()[-2]")
src = src.replace("    main(sys.argv[1])", "    main('cuda')")
compile(src,'a100_standalone','exec')
header = '''#!/usr/bin/env bash
set -euo pipefail
gpu=${A100_GPU:-5}
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES="$uuid"
command -v nvcc >/dev/null
while :; do
    pids=$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader,nounits)
    if [ -z "$pids" ]; then break; fi
    echo "等待 A100 $uuid 空闲" >&2
    sleep 10
done
python3 - <<'PYTHON'
'''
(here/'a100_n_boundary.sh').write_text(header+src+'PYTHON\n')
