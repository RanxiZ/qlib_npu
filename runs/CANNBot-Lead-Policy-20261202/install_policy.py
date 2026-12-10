# -*- coding: utf-8 -*-
from pathlib import Path
import hashlib
import json
import shutil

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
SOURCE = Path('/Users/zranxi/.codex/attachments/0f78a709-0711-4ce2-9103-3c95e94c271a/已粘贴的文本.txt')
POLICY = ROOT / '_handoff/CANNBOT_PROFESSIONAL_LEAD_RULE_20261202.md'
shutil.copyfile(SOURCE, POLICY)
PROJECTS = {'GRU': 'gru_phase2', 'ALSTM': 'alstm_phase2', 'Transformer': 'Transformer_remigration', 'TCN': 'TCN_restart_20261125', 'LightGBM': 'lightgbm_evolution_20261202', 'XGBoost': 'xgboost'}
MARKER = '## CANNBot专业研发主导及官方工作流强制执行（2026-12-02，最新）'
SECTION = '''

## CANNBot专业研发主导及官方工作流强制执行（2026-12-02，最新）

执行用户最新[完整规范](../_handoff/CANNBOT_PROFESSIONAL_LEAD_RULE_20261202.md)，覆盖此前允许Codex自行承担CANNBot可覆盖研发与专业审核的规定。精度诊断、缩圈、根因及数值机制分析、硬件/API研究、组件选型、修复方案、核及有效反向改源、编译板测、专业代码审核、Profiling、性能策略、进化、世界模型与泛化评价由CANNBot实际主导完成。

Codex负责项目管理、官方文档核验、专业调用交接、证据与冻结标杆、身份/授权/FIFO、工程部署、完整qrun及独立业务/端到端验收；工程集成有专业能力覆盖时亦优先CANNBot。不能先设计全部实验或实现，再让专业Reviewer背书；不能以独立验收代替专业技术审核。

每个新插件任务先实际访问官网README、Quickstart、安装、示例、主流程及必要References，记录URL、日期、版本/commit、冻结安装版本、客户端、调用方式、依赖、实际能力、冻结差异及真实入口。在线失败如实登记，本地SKILL不替代在线核验；不擅自升级插件或CANN/Torch/torch-npu。完整Plugin可用时按完整工作流调用；单Skill足够时不启动无必要Plugin。严格区分源码、安装、发现Skills、加载Agent、实际调用、编译、设备及完整成果。

适用训练精度任务实际执行Intake→路由→Preflight→Scope Reducer→一个适用症状Agent→Reviewer，专业工作流负责症状、取证、根因等级和后续工具。E01/E02外标杆、E08受控重复门禁不省；优先复用历史，不默认全网dump。非PyTorch任务不能强塞神经训练诊断插件。客户端不支持时优先官方方式；经验证Codex桥必须披露限制，不冒充原生Claude hooks。替代专业开发需能力不足证据及审核，不能自行回到Codex独立研发。

本模型精度、性能、稳定性、正式底座、历史裁决及权限不变。LightGBM至少四位争取五位；XGBoost保持其现有成果，不套LightGBM放宽要求。新规范不增加上传、编译、设备、A100或qrun权限。共享950PR评估串行且不改guard；专业并行不能分离设备评估时设设备并行1。保留历史，不重跑已完成实验。
'''
changed = []
for model, directory in PROJECTS.items():
    path = ROOT / directory / 'AGENTS.md'
    text = path.read_text() if path.exists() else '# ' + model + '长期研发约束\n'
    if MARKER not in text:
        path.write_text(text + SECTION)
        changed.append(str(path))

common = ROOT / 'AGENTS.md'
text = common.read_text() if common.exists() else '# 六模型共同研发约束\n'
marker = '## 六模型CANNBot主导规范（2026-12-02）'
if marker not in text:
    common.write_text(text + '\n\n' + marker + '\n\n适用于GRU、ALSTM、Transformer、TCN、LightGBM及XGBoost后续研发。执行[_handoff/CANNBOT_PROFESSIONAL_LEAD_RULE_20261202.md](_handoff/CANNBOT_PROFESSIONAL_LEAD_RULE_20261202.md)。专业能力覆盖部分由CANNBot实际主导，Codex按规范承担管理、文档、调用交接、部署、身份授权、qrun及业务验收。各工程独立门槛、底座与权限保持，不回写冻结发布包或算法源码。\n')

rows = [
    ['GRU', '第二批RNA补证及FIFO144全业务退化诊断', 'CANNBot Scope/Numerical/Primary；曾有Codex专业式检查', 'model-train-precision-diagnose1.0.0', '历史attempt保留；本轮120秒已批准未提交', '专业角色决定技术事项及直接拉起任务；Codex仅部署/身份/权限/业务验收'],
    ['ALSTM', '独立Attention及联合反向、R1回接', 'Codex编排及已有专业安装', 'model-train-precision-diagnose及其选择的修复插件', '最近事件4Skills/5roles，完整工作流未执行；140/141不重跑', 'CANNBot实际主导诊断/选型/方案，不复制GRU完整失败组合'],
    ['Transformer', 'Profiler入口/PGID兼容及真实性能基线', 'Codex消费者适配/参数修正，已有进化工具桥', 'ops-profiling及适用性能完整工作流', 'FIFO145入口错误归档，尚无有效profile；新预算UNKNOWN', '停止Codex独立专业性能策略/变体，技术修复与审核交CANNBot'],
    ['TCN', 'V102标准qrun交付及必要回接', 'Codex工程交付', '交付运行Codex；专业机制/性能由适用CANNBot能力', 'V102及22项八位保护；历史state不能当当前授权', '不重启关闭精度研究；专业任务先官方核查并实际调用'],
    ['LightGBM', 'npa1真实输入适配、histogram基线及进化', '已有Codex capture/replay准备', 'CANNBot确认ops-profiling/perf-evolution适用方式', 'adapter compiled/device均false；intake记录146运行，未独立核查现场', '停止新增Codex专业编辑，保留既有源码交CANNBot；不干预已授权运行'],
    ['XGBoost', '精度闭环/泛化/最终验收遗留项', '历史Codex方案及native插桩', '按原生训练/算子需求由CANNBot选型', '旧prepared_not_executed仅历史证据；当前活动及权限UNKNOWN', '不套LightGBM门槛、不继承旧预算；新专业任务交CANNBot'],
]
keys = ['model', 'pending', 'previous_owner', 'professional_route', 'actual_state', 'required_adjustment']
inventory = [dict(zip(keys, row)) for row in rows]
for row in inventory:
    row['official_entry'] = 'https://github.com/hicann/cannbot'
    row['state_boundary'] = 'Local source/event audit; other conversations and current remote state not fully observed'
(OUT / 'unfinished_task_inventory.json').write_text(json.dumps(inventory, ensure_ascii=False, indent=2) + '\n')
(OUT / 'policy_installation.json').write_text(json.dumps({'policy': str(POLICY), 'policy_sha256': hashlib.sha256(POLICY.read_bytes()).hexdigest(), 'updated_project_AGENTS': changed, 'common_AGENTS': str(common), 'scope': 'Outside GRU only policy documents changed; no model source/state/baseline/authorization changes'}, ensure_ascii=False, indent=2) + '\n')
print('Policy installed in six project AGENTS; inventory saved; no kernel edits')
