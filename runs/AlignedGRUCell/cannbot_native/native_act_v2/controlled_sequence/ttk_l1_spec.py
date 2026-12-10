"""Exact dyadic CPU oracle for the isolated multiply-and-subtract columns."""
import numpy as np

__spec__ = {"torch.ops.gru_l1_fp32_validation.projection_words": "ProjectionSpec"}


class ProjectionSpec:
    def golden(seed, sign, **unused):
        delta = np.array([0, 2**-11-2**-23, 2**-11, 2**-11+2**-23, 2**-10], dtype=np.float32)
        expected = np.empty((5, 6), dtype=np.float32)
        expected[:, 0] = 2*sign*delta
        expected[:, 1:] = 2*sign*delta
        return [np.add(expected, np.float32(0)).view(np.int32)]

    tolerance = {"int32": {"standard": "binary_equal"}}
