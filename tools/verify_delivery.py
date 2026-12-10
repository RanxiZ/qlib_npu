"""Static offline recovery check, no Torch import/model load/device work."""
import pathlib,hashlib,ast,json
r=pathlib.Path(__file__).resolve().parents[1];checked=0
for l in (r/'MANIFEST.sha256').read_text().splitlines():
 sha,name=l.split('  ',1);assert hashlib.sha256((r/name).read_bytes()).hexdigest()==sha,name;checked+=1
for f in r.rglob('*.py'):ast.parse(f.read_text(),filename=str(f))
model=r/'runtime/qlib/contrib/model/pytorch_alstm_ts.py';text=model.read_text()
for s in ['fc_in','att_net','fc_out','GRU','backward','clip_grad_value_','Adam','load_state_dict']:assert s in text,s
for s in ['linked_layer.py','mature_l1_dw.py','l1_input_rna.py','full_path.py','cpu_check.py']:
 assert (r/'research/runs/ALSTM-FullCompatibility-V1/integration'/s).is_file(),s
for name,sha in json.loads((r/'runtime/release/manifest.json').read_text())['files'].items():
 if name.endswith('.so'):continue
 assert hashlib.sha256((r/'runtime/release'/name).read_bytes()).hexdigest()==sha,name
print(json.dumps({'manifest_files':checked,'python_syntax':'PASS','full_model_organization':'PASS','effective_backward_sources':'PASS','release_source_sha':'PASS','device_or_build_executed':False}))
