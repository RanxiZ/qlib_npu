bash <<'GRU_LAYERED_PREFLIGHT'
set -euo pipefail
echo GRU_LAYERED_PREFLIGHT_BEGIN
trap 'printf "GRU_LAYERED_PREFLIGHT_END status=%s\n" "$?"' EXIT
export CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=20261123
work=$(mktemp -d /tmp/gru_layered_preflight.XXXXXX)
cat > "$work/payload.b64" <<'FROZEN_PAYLOAD'
UEsDBBQAAAAIAOZ1gV2GS98bQhAAAJEnAAAIAAAAcHJvYmUucHmVOmtvo8iW3/MrWFZ7BU6FAH5ibV0p090zE+l2b2u6Z3VHloUK
KGzaGHwpSOyJcn/7nlNV2GA73bPWTMdUnVedOm+cbXdlVRtrJtZ5FhEjK8SOxzUxvomyIMaW1WtiiLpqcE0cBDHqbMtv0qrcGjvY
BCQjUzQ+w+PNzbv/+fTz4y8GlY+WeV9vd/erqgmZ57phmj3x0BuOy+mBf7sXnCc8cQ5sm5v2zYMLSGY0SgLGxyMejbzRMAoCNk4n
o1GQDlN37E9c8+anh6/vfkXQcTBjSeKyYDwb8zT2p2PuJYE3GwWJO+T+0A1czx8OA3fmT6d84sXueOxGbjALpjMX6Jo3j58ev0qm
s9SbBd4wStPInSbRMPa8eMzjSTKZpeMoiJgXTYde4o55MEl5MIyTqZt43nA4nU6jGTNv3v+BdCbJeDpL/XTqjbnvBsPh2E3dmTf0
hn40iUbDYcxHo8ibTZKYgehT3x1PIn8ymY6jaRJHE/Pm88NvDx+/AC3LfObZal2H2dokRvuwlg9RxoRel19h1b75+Pge0TzHJQb8
c+sPBneed4d//GF3qfv99mLbtW8+f/jty+OXr1KI3z59CqO8jDefeSUyUYfpLvzlt9+R9U6tIASc5ScQBFcvECKJEP788QGE/Pr4
8UP47uHLB3nEGwM+luUS4G4Ta0KkNGP46gXkDhdtcgFzp74AhIbuwBzxJ+QI1afj642gw2t6hLFvbhKeGmLNrITVzJ5LrIrXTVW0
LuLArj+eKABnzfdJtuKitjRuvGusuo9YOwmvWby2bAd34d+yqLNVUzaixarFORLKoGg5RbPdHQCtLqNDzQFHI1Uc3c7aZEVCjMEg
K9JS09hVWVHD5X348vs/vsKtKBD0aCcBYsJCWGKwPC+fw4IV9GeWCw7+zXesYnVZCWqZBK9zboJejDRvxJp+rRquWae757JKrKcz
mWWYcJpix+KNZf73o0n0kl5ITfJk2wt3qakM/R+RSH9AoiqbIgnr1HqCWFUmXFOLslqAhR3FlItZEcPayA3Gt5aFEH//uze0/+bZ
RpZKZErNquCmwUEZCDf5f0kGp5VUb4GP/bd/z7zA6wiKUTOUB2Z5w4WWE4V0HVd+T8vKeAIhDQWhAFogxBS3+iCtRNriwJqqMg9j
JtA4tDrLZ0EXS8UkWxU8ASKLJ8lEIBPLA6u3T0wXYrCXT3t8gmCyXB6lyogE4WCIHMyDW4qifRIR2Tlst+NFYlkZMeA2jj4L9mP+
Cmb0BvCtpwKWwhgNnhTGLy2GEkCdMouaOisL0ZfmFFSI735HKMmkbnY5tyxIZqPBbgBBoFZKqMkOqfbYoBx4b60ord7B63hiIXnt
DlvORFPxLQevYyTSMiTUipykbCJgaN+x41fbYRFclJPmrK55YSniBU3Q03lu9ZglWVxb1VbQNC9ZbSWO+FfDKqDiAFPAhWeIAeCk
W8aPMGpLB73uZxcER6BNvZaWZllBMChug8C+v4ccbTvaQoHiPgRJT1TZ/irRpuAgU04x5jCn4FYEUjVbhIUotuM0hzwAO/KhDV4F
q7EWiCEGWQXbcuW+OTEwAm2hzIBLeWYVhK09MdZwcQ0xwJk3Wrey/oBAFa+dXVWmWc6rtgzRz8T4rDceYmCV1QcCOo0hHoRpU8R4
wSoqKCxJS7lLzfB+Kd68sy2Lsi6LLNa38pzV65aDxRThjIOrnTNz3n3+nVwu/v7+YUm0GFIfQoVVgwlJ9mS9ktOZwFJTt2aodWN2
jB0/cMI11Gw5FlIaxFJa3ZO1a/8l0hEEs2u0VxUDlUiFs6Yu8dHBfyxgaiF5MlA3p80Hb99oTjwVatwkYAeHIl5XoNQ/udYqz9lO
XFH5nb4LBfQE7iUoaslR3zV2uRNU+yR38BjSobkMEhIO47vewchnQtAo5vMQhCmKsCoKSHXnSx09KCYbDqkhPzJ6eZsTZAWQI+FP
WczD+gAm70AEEqh0y5QWYNoXPoQfViTw/8HaSHqSvgMJmleWClEbJb2uu0BokBnEKXfwVaz4dot/d3lWb+ALlNwg+qvW7x5relCw
jwIiYUh1ElQnO0+CMSE4uALoE0qUBiuIC03ZlH5nu6M1SlumuiLBW9ujq4V4+ZAM64rFkEpAW+jX96n5goK9OnLdwWLlFHdloWMm
mYCWI4bCl1VbKqMG3j38T9rr0X97QUorDO4nZGB5WN1g1DmqWpyyokbv6FsXw/2wpwMAuDA4Edwt1QZMDiGcJ0t0yDs46gl9Yd/b
2Z92tA03NX0xBQRSXsTcnB+ImWYFy805eLSZ/NOco7NBNQEPv7r6yVt2pBoMXlIzcV42r7Cr5CcrPMGf2c7SQVVi+fOl/fqqYl+K
wSITBnic8aks+BwFWZg5O/DKNZc0d0/SbeZYjz5p3aiSADacrOZbcMXXrgmhfqOyzC3YFnAQgIFUhau2Trct9jFadJMebHSzRDeI
qah0IOuCylXrFNo0Mu4RPIwu5tHMLylchP3vZJRraeNqDFU+FeZuN3rmJQjkKmnhAqXAi7m3tH9Mx+vSWWdAx9N0vKWFdN2FN1/2
Tg9QOtRCzraAMSKB/eVl2zQwVSpaBa+lQkhD0AFJ669vKQgxKSA54OjKp6VRUVWhwKaMWEkol3kNTtfeKqPdbG+qB5MgDtGWqda6
8tg9e3I2/AD0TlFFL/TiAwNRkY3yclNOL+I1pFiwXdlhndAXm6W2Y2mJ7GjFiqLsYCGrK1UWhQMtrPWcJfWaTEYkQrJhmlWiltmb
qGBPTUxvpo0RLCt00JZIMnD7LuDauiSX96sV+PJ6sgTNsAxlbu3cviqDt/3KV4l5lqnlsfhBBi85TehvS/ZVTBXzBYRdAH4N85fs
1VxeQCbQ2tIVtK81xOktOUK7V3IYwkJm2B1CCxhc7ncPfcaXIm4PYduWxz17Usrrm5PKY0TpgnSZqIdLo7p28ScllfWaV1SAhRyX
smRPFy6p2wL9/n5I/EHv8fhw553wWsOUTrdjGdikytl0A80jg2qm2znURLK2tTNgfUil2epD6WcNdK5eaPHBBgUFWVsCKrbS+tRp
LGB36dSlTEItXQ0m6b4F2ne0NsyFAq4bPFlLJk6Zo1f6d9Z1E9CTXksL5JIMImGdH8IyArd/goJFDiYUc+UagkE+eGljyJzpksec
i1d5w/cnZTu72rR7PbLV6SAu4psMrLTn8dJlCVxsKOUX1P+rvi8p7jW1P3lVCmvmutCf4n9nKBVkfTi4kD4fatx1D9cniA3hQ+41
1+i2m7LzP5sJ/MX4Ir0GvUKqwuk63lxtSpatiEelve2qKmrFrKoyXhFlaCREFihmJ7eBd2UE6pn1wpNfqD9osfTfnqQ1uTopkcpZ
QAYk2fKWPvXWodap52r3Dngs7+jTvS8h/tN4LBKOYwLwwvyAVg7XDZk0gQWDJd9K6GyFY3xpdmgywoDawhA8l4nEaKB8xlOKEpQA
z9jDGND+CqejgfA7Z39mRa2SqG68jzuaNXWd/uElDWg4KoFjCFasOFiqfZYGWmScHKkOvtWMfeuMB3q7H6XbbKtRKYrmQPSH0OQ6
bQgQTV73I7C2NiiITaIKLXkcZRtXioI221/tgtBviOoUrUvfII3e6YTzA1VCLU71swrB2nIERauaE09WhcuB8gEViK2FPxhYd95d
3alLjyrVpZWmg4EywzmaIiCHHtZhMUfSy9ZM9fXJABHKEj5saw7ARDtHaGNgyPmzKq9zV0NeY9CeTbUDS02AXOVwdPSCi+P4T/tg
a4E4C740QrgZqEQW+LrHyROgZ8UEdDJ4Gjj++NLlOimufKYvBpgAFLAgSw0xeeH5s1vpzYaJ3My5mj+bkgm+rZjLb+f3b7ZRX4Io
m21PnzjHNyBYFi+PPC4S4YlK9jaV7K9TSaKr4ugXLx0yPyByTRr9Iuf7RPiexfLNz1zeToqjNak/HE+qTaTtDy62zynJqUuZl6sM
/FbdQzuV1himDiv9zWOsUVC61cMPBFW82/+gak56NjKiylig6YF+BQ2ptw2WszBLaPZzyW5JX7bzhWTXzvRjsrUHK5vgYjw4Lq9g
2Vbl+1aNRHBqD7IXkE1fL3koHal7XJL+UoaMV1DMrbrTMXSfdnIM8P3i5xTtwuTZJDLfahzSixS090T6Xk77jxcljjISXdKcWHZq
mq0sNHrFzL/yLPpOd4vbTlNnuWgBsDMPswJqUYiaYXQIgVOarU4oVQNhO5evaFucPx4+/kPFGZCNyre84gDqqlZPi7arPQ6c5Dsn
sPpEWH1If4nBHWJ6zffH+lLnn86sUI/R1LwJ+jdPTsk6AJCdQg2EmQZhzE//+/j+8cF48Fz37ss/P47uZu4vP5mXHMIQ7Roa7jAE
LN/xXMdl7m004iPOZ14ydIonf+x4vtnhqlEkd8Dyho53hTQOwnDq58jZWIuE0gXe1HU79PAAMi4M/RA8eNtA8QpVcNbCm2uIWD/m
wAsWgX10CJ8BqJd9NfjSGzDMUew7kF2uOCK6SjjBtL4FSxJ1Fkvab4JGkJzXW1ZtuoTxTaf60YAyiPYlJxw9nU75dDabRGnCYy+d
RnEwCqbBbJZEQZAwz02maTybTV02jVJ3NmM89WcuHw5H3mQ8nI6V2pRNU7Rbqz7sqClYyqHuRrPUnHvmp+AXZs3EBuKyKesY/IKj
zZXAb/jLBQgc1Hf9ief5Q4ku3Qs9yhoMWhq4FuKaqT1jSxJBrTf8zjpjvVn2Jr9KEGLiq2fBa7PvNahH6WP6JxxoWfI1Bc6gLQiZ
9oV+k8CPErgjHo0myYxPh54XDdnYZVHi+T7nwdCLZqN0xoJ0NJ6maRIELAX4BH/okPix0m/Ba7rFfimUAqp3Xzh5q3FG0X0hd3q1
HZmmg0WmtQHLjUuchN4qwTz7Vs0ZL997dyePOIiSDEJZa9ptH3+mEyUCpfKXHmibW0d1cCL7k1M6066IFrtVvVtY7iCXwW6l6CsT
yoGg8a7c7nKwduvDPuY7nNTJvkiI45FlUWahYUGLfjo4CtttDCU4XCJ5pgWGP5C9arFOEHuKMLK+nN952ItbWx0Q8eUhlhJvNI/d
YCGsPZxf/WhGOr6wNNk7fAW87A7FoE2P0NRbwOfepmB4/FCVUJ1Zkc5aEMewU67XaGV4jxeiyFevez0CoPTUEdvqEtRs0UmqcocT
Z+qe+kO6dwr+HJ51w2+f/lv7rkrV8gA/8N0BNPMJeoPehB6n7Zrx01ALPt8G3ng0vP12fz+aDibe9Hbo2f/lu6Opfee5/vCo+YH8
ucwYZZAH6vThukW5chUNHPv9HxfzoQw7z6w+4Ew05RW2MPTBJRhljiFGTR6ovE85POJUWzdZu7i8tknyB5VMOu/az8e959PehX6L
JNoApSPmaVxyfoxLn/qR93SPGmsfMkmzAzvkgrpyEBwybEB80qmu5ErHjIA+9NqtE6poqrkCcdCN9D5VSFWHk/dtnRRiciIIFlYh
/miNHt86mU0BDbwqq9rSBX37yOY8et2cJPkNahKoej9UFfSR5tc1l9o2lB9DW69eq7Q9AJZtUC6HskyRBUcYYgkXhrpsVvXczf8B
UEsDBBQAAAAIAOZ1gV36eV4UhgIAAG4EAAALAAAAYW5jaG9yLmpzb25dlEuSVEcMRecso8YEoU+mUskKWAKzDqU+7o5ot22qCQYE
e7ee8Q9mNag6unmuVF9vz3by+fb+hok1eQzbSkdSxh6CJ08G4pZ1Jp/UEsDlrHM6hYmFkkPYBsfb29vdfv39OR++5NMvj6+NTDl6
1ObIkVWQkuYz5jGZU0C5KRPtkIib0li+nbGoZxmoT2/ka77cf/t0v73/ervnH5/zxfPKSinIgCSZ1ZxV0xjKcDY4dNWelVwnYs9R
ks7sOMnU1hbFanA9vdj17AlnbMaUiFVHqKMBEXFx2UB3lZwEkOVSVuOoKyRcciblHNao+Ngcn7RxjSEDbcrWGkW6GrBiD5uT19lT
TvimfnJ6BW+fME6h1F56cT5Ag3qwQ7JPwTISFx4MNk0bOaanVG4D7JZs8GZP3fts1JZaqHtcoHffK3h4enx4hr/CRZ2jGR7oDCHW
eomPmY/qzzy0kbg3r+thZ+2VxLpCkLo8+D/z8W8m5GIJ6PDdVR7A0TraXaye4tyTRvcTBz0YsmcsMI3Zcmatou85z5Pd/01ZNPsZ
NC0F2qUpEnCzUcNHh6busOE09FjLFxVfxxDJu/yJ5z/iPxm3QrUj7HXY/VzvxdoOtHyN8j2RmFDzNFfDoAu0wlYbSIFQMX92iRez
Qk//OmCv7t8BxkhDMRBl4q6opeCxs0p7Sbs/s4NnhPYWGe+fXV7MNU5uNa7durZFT7exg/oWe4W0NQAldOpz2nAXY0v6dCYgp2vw
jy4vYn+9EymD99KAV18EWNfA3Jlk13LqhQHpAw8bkoStJfs2xfqrY/7o8iLOvvXeIlnVp2ITGYfFwM1iTAVxZLPFXtF/Ix1KeUeX
hhhlq8fS7du3N38CUEsBAhQDFAAAAAgA5nWBXYZL3xtCEAAAkScAAAgAAAAAAAAAAAAAAIABAAAAAHByb2JlLnB5UEsBAhQDFAAA
AAgA5nWBXfp5XhSGAgAAbgQAAAsAAAAAAAAAAAAAAIABaBAAAGFuY2hvci5qc29uUEsFBgAAAAACAAIAbwAAABcTAAAAAA==
FROZEN_PAYLOAD
python3 - "$work" <<'UNPACK'
import base64, hashlib, io, sys, zipfile
from pathlib import Path

work = Path(sys.argv[1])
expected = {
    "probe.py": "00ba1751d03f2a9e6e215785d2f934580da449ba4a621c2c012e19f6fe6554ce",
    "anchor.json": "6668adc4247762b54f49b7d9ce0a00238dc2b2a9a1102d39f01a8dc8a2ba7ad9",
}
archive = base64.b64decode(b"".join((work/"payload.b64").read_bytes().split()), validate=True)
with zipfile.ZipFile(io.BytesIO(archive)) as z:
    if sorted(z.namelist()) != sorted(expected):
        raise SystemExit("Unexpected frozen payload members")
    files = {name: z.read(name) for name in expected}
for name, data in files.items():
    if hashlib.sha256(data).hexdigest() != expected[name]:
        raise SystemExit(f"Frozen SHA mismatch: {name}")
compile(files["probe.py"], "probe.py", "exec")
for name,data in files.items():
    (work/name).write_bytes(data)
    print("FROZEN_SHA_OK", name, expected[name], flush=True)
UNPACK
python3 - "$work" <<'CPU_CHECK'
import importlib.util
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

work = Path(sys.argv[1])
probe = runpy.run_path(str(work / "probe.py"))
cases = probe["control_cases"]()
assert len(cases) == 24
for _, carrier, steps, _ in cases:
    desired = dict(steps)
    following = 0.0
    for step in reversed(range(20)):
        value = desired.get(step, 0.0)
        dy = probe["f32"](value - 0.5 * following)
        assert probe["f32"](dy + 0.5 * following) == value
        following = value
print("CHECK_OK control_adjoint 24/24")

if importlib.util.find_spec("torch") is None:
    print("CHECK_SKIPPED CPU_GRU_VJP no_torch")
    sys.exit(2)

import torch

torch.manual_seed(20261123)
torch.set_num_threads(1)
gru_class = torch.nn.GRU
model = gru_class(20, 64, num_layers=2, batch_first=True, device="cpu")
x = torch.linspace(-0.25, 0.25, 240).reshape(3, 4, 20).requires_grad_()
h0 = torch.zeros(2, 3, 64, requires_grad=True)
u = torch.linspace(-0.125, 0.125, 768).reshape(3, 4, 64)

def host_call(name, model, params, forward, x, h0, u, work):
    y, hn, l0 = forward(model, x, h0)
    grads = torch.autograd.grad(y, (x, h0, *params.values()), u)
    out = {"sequence": y, "final": hn, "dX": grads[0], "dH0": grads[1]}
    out.update((f"d.{key}", value) for key, value in zip(params, grads[2:]))
    if l0 is not None:
        out["layer0"] = l0
    assert all(t.device.type == "cpu" and bool(t.isfinite().all()) for t in out.values())
    return {key: t.detach() for key, t in out.items()}

def host_gru(*args, device=None, **kwargs):
    return gru_class(*args, device="cpu", **kwargs)

real_case = probe["real_case"]
params = dict(model.named_parameters())
wanted = {k: probe["ts"](v) for k, v in host_call(
    "native", model, params, probe["native"], x, h0, u, work).items()}
records = []
with patch.object(torch.nn, "GRU", host_gru), patch.dict(real_case.__globals__, {
    "native_call": host_call, "report": lambda kind, **data: records.append((kind, data)),
}):
    real_case(SimpleNamespace(rnn=model), x, h0, u, work, wanted)
pairs = [d for kind, d in records if kind == "real_pair"]
assert len(pairs) == 12 and {p["tensor"] for p in pairs} == wanted.keys()
assert all(p["stats"]["max_abs"] < 1e-6 for p in pairs)
assert records[0][0] == "archive_anchor" and all(records[0][1]["matches"].values())
assert not torch.cuda.is_initialized()
print("CHECK_OK CPU_GRU_VJP 12/12 CUDA_initialized=false")
CPU_CHECK
GRU_LAYERED_PREFLIGHT
