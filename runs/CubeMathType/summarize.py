"""Summarize returned device evidence without reading any tensor artifact."""
import ast
import json
from pathlib import Path

root = Path(__file__).resolve().parent
lines = (root / 'receipt.log').read_text().splitlines()
rows = {}
for line in lines:
    if line.startswith('RESULT '):
        row = json.loads(line.removeprefix('RESULT '))
        rows[row['tag']] = row
base = rows['0_0_0']
operands = next(ast.literal_eval(line.removeprefix('OPERANDS ')) for line in lines if line.startswith('OPERANDS '))
reference = {
    'Y': '908a8ad9ef9257a24989125a6b526174d88e1e80ba0ab498f60da46b45c94b19',
    'G': '9657aae1ad78f3799afebb45b8f41a2f7b1f9c24070561665044f879d8ce6038',
}
a100_fp64_rms = 2.797432342552004e-08
for row in rows.values():
    row['same_as_0'] = {k: v['sha'] == base['outputs'][k]['sha'] for k, v in row['outputs'].items()}
    if 'linear' in row['outputs']:
        output = row['outputs']['linear']
        row['linear_bridge_a100_exact'] = output['sha'] == reference['Y']
        row['linear_bridge_a100_rms_bounds'] = [
            abs(output['rms'] - a100_fp64_rms), output['rms'] + a100_fp64_rms
        ]
    print(row['tag'], row['cube'], row['hf32'], row['same_as_0'], row['median_us'], list(row['errors']))
out = {
    'remote': lines[0].partition('=')[2],
    'statuses': [line for line in lines if line.startswith('PROCESS_STATUS ')],
    'operands': operands,
    'a100_reference_scope': 'GSPEC-05 E projection; common X/W/b; dW and db unpaired if G differs',
    'a100': reference,
    'upstream_matches_a100': operands['G'] == reference['G'],
    'results': rows,
}
(root / 'comparison.json').write_text(json.dumps(out, indent=2) + '\n')
