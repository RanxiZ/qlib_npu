# TCN V102 on Ascend950PR

Validated delivery source: CPU initialization, fresh source builds, bounded NPU
integration, fixed-seed full reproduction and default-random full execution passed.
Delivery branch: `qlib_npu_TCN_npa0`.

Use Ascend950PR (dav-3510). Validation used driver 25.7.rc1.10
(ascendhal 7.35.23) and CANN 9.1.0.
Validated host versions: Python 3.12.13, torch 2.10.0+cpu,
torch-npu 2.10.0.post4, triton-ascend 3.2.2, NumPy 2.0.0, pandas 2.3.3.
Other recorded dependencies: SciPy 1.13.1, scikit-learn 1.9.1, MLflow 3.12.0.
Prepare the same Qlib cn_data dataset separately at the YAML provider_uri.
Data, checkpoints, recorder archives and compiler caches are not distributed.
The dataset must contain the CSI300 universe, SH000300 benchmark and all Alpha158
input fields for 2008-01-01 through 2020-08-01. The YAML selects 20 features;
training is 2008-2014, validation 2015-2016, and testing/backtesting 2017-2020-08-01.
Use the same data snapshot for historical precision reproduction; another data
revision can change predictions, sample counts and backtest results.

Clone (private repository access required):

```bash
git clone -b qlib_npu_TCN_npa0 --single-branch https://github.com/RanxiZ/qlib_npu.git /workspace/qlib
```

One-time preparation, inside a dedicated Python environment with the matching stack:
Install Qlib's Python dependencies and build tools (`setuptools`, `setuptools-scm`,
`Cython`, `wheel`, NumPy and a C++ compiler) in that environment first.

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
cd /workspace/qlib
python -m pip install --no-build-isolation .
python -m qlib.contrib.model.tcn_npu_v102.ops_loader
```

Activate that environment for each shell; verify `which qrun` points to its installed
entry point, rather than a machine-wide workflow routing wrapper. A system-site-packages
environment can let a system Qlib shadow an editable install; use the wheel install above
and verify imports from the examples directory. CANN must be available.
Missing compatible operators are built automatically on first use. Build artifacts live
under ~/.cache/qlib/tcn_v102, or QLIB_TCN_BUILD_CACHE. Initial compilation is separate
from steady-state model timing. CANNBot is not required.

The package includes the frozen V102 convolution forward/backward, WeightNorm,
Philox Dropout, reductions, loss and Adam calculation path. Ascend C sources and
the C++ queue adapter are under `qlib/contrib/model/tcn_npu_v102/ascendc` and `csrc`;
Triton sources are under `triton`. Building requires the CANN `bisheng` compiler,
a C++17 compiler and the installed Torch/torch-npu development headers. Seven
shared libraries are built from these sources. Research directories, historical
weights, recorder files and previously populated caches are not runtime inputs.

Run:

```bash
cd /workspace/qlib/examples
qrun benchmarks/TCN/workflow_config_tcn_Alpha158.yaml
```

The default `task.model.kwargs.seed` is `null`: model initialization, sampling and
Dropout use normal runtime random state. Independent runs may have different epoch
counts, best models and metrics. There is no forced epoch count or model selection.
To request a seed, edit the same YAML:

```yaml
task:
  model:
    kwargs:
      seed: 20261117
```

Other integers in [0, 2**32) including 0 are supported. Keep all other YAML fields.
Use the same qrun command. To reproduce the historical experiment also use identical
data, software, model/backtest configuration and PYTHONHASHSEED=0 set before Python
startup. This hash condition is explicitly a reproduction setting, not a default.

Historical seed=20261117 evidence:
40 natural epochs, best epoch 20, 9800 updates, 261207 predictions, 871 backtest days;
22 business metrics agree to eight decimal places and four signals agree exactly.
NPU end-to-end 772.353 s versus the sole frozen A100 A0 baseline 1043.929 s
(single-run ratio 1.35162). Known per-epoch MSE deviations and pending five-run joint
stability acceptance remain. Default random runs can take different amounts of time.

Delivery-candidate fixed-seed standard-qrun validation (2026-12-08): 40 natural
epochs, best epoch 20, 9800 updates, 261207 predictions and 871 backtest dates.
All 80 epoch MSE values and all 22 business metric original values match the frozen
950PR run. Seventeen metrics are recorder-native; the five benchmark risk metrics
are recomputed from the saved backtest report using Qlib's unchanged `risk_analysis`,
as standard `PortAnaRecord` prints these five but does not log them as metrics.
Complete process duration was 744.420735 s, excluding queue and one-time build,
including startup, data preparation, training, model selection, prediction,
signals, backtest, artifact writes and shutdown. The ratio to frozen A100 A0
1043.929 s is 1.402337. This single run is not the five-run joint stability acceptance.

Default `seed: null` standard-qrun validation (2026-12-08) naturally completed
51 epochs, selected epoch 31, made 12495 updates and produced 261207 predictions
and 871 backtest dates. Complete process duration was 945.418336 s. The numerical
ratio to 1043.929 s is 1.104198; this run has a different initialization and 51 rather
than 40 epochs, and is not the matched fixed-seed performance comparison.
Both complete runs exited normally without device contention or timeout.
The bounded integration test used 36.626991 s of its 180 s ceiling.
CPU seed checks cover `None`, explicit `0`, explicit repeatability and differing
initializations. Full NPU runs cover `20261117` and `None`; no full seed-0 NPU
reproduction is claimed. Five-run joint stability acceptance remains incomplete.
