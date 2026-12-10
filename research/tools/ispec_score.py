"""Official scoring entry: decimal-prefix truncation. Old interface archived."""
import sys,runpy
from pathlib import Path
if len(sys.argv)>1:
    raise SystemExit('旧评分/参考重建接口已停用；冻结A0不变。请无参数运行 tools/rescore_truncation.py；旧源码位于 runs/Truncation-review/historical_scripts。')
runpy.run_path(str(Path(__file__).resolve().with_name('rescore_truncation.py')),run_name='__main__')
