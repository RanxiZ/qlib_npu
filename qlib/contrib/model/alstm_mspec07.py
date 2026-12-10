"""Standard-qrun packaging of the validated MSPEC-07 ALSTM calculation.

No new numerical implementation: the projection context is the archived
first_layer.py verbatim. Fit includes train/validation/selection; prediction
re-enters the same context, including on a restored wrapper instance.
"""
from contextlib import contextmanager
from threading import RLock

from . import npu_rnn
from .pytorch_alstm_ts import ALSTM as _ALSTM, torch
from .alstm_mspec07_projection import input_projection_only

# The archived helper temporarily changes a module dispatch and process flag.
# Serialize adapter operations; no lock/context/closure is stored in the model.
_SCOPE_LOCK = RLock()


class ALSTM(_ALSTM):
    """MSPEC-07 default: L0 input projection HF32 in fit and production predict."""

    @contextmanager
    def _mspec07_scope(self):
        if self.device.type != "npu":
            raise RuntimeError("MSPEC-07 delivery requires an NPU device")
        with _SCOPE_LOCK:
            with input_projection_only(npu_rnn, self.ALSTM_model.rnn, torch.npu.matmul):
                yield

    def fit(self, *args, **kwargs):
        with self._mspec07_scope():
            return super().fit(*args, **kwargs)

    def predict(self, *args, **kwargs):
        with self._mspec07_scope():
            return super().predict(*args, **kwargs)
