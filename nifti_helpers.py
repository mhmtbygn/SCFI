"""Data parsing and graph helpers for SCFI."""

import numpy as np
import struct


def read_nii(b):
    endian = "<" if struct.unpack_from("<i", b, 0)[0] == 348 else ">"
    assert struct.unpack_from(endian + "i", b, 0)[0] == 348
    n, *dims = struct.unpack_from(endian + "8h", b, 40)
    assert n == 3
    dims = tuple(dims[:n])
    dt, bit = struct.unpack_from(endian + "hh", b, 70)
    assert (dt, bit) == (64, 64)
    pix = struct.unpack_from(endian + "8f", b, 76)[1:4]
    offset, scale, inter = struct.unpack_from(endian + "3f", b, 108)
    assert b[123] & 7 == 2  # mm
    assert b"speed units of microns/s" in b[148:228]
    a = np.frombuffer(b, dtype=endian + "f8", offset=int(offset), count=np.prod(dims)).reshape(
        dims, order="F"
    )
    a = a * (scale if scale else 1) + (inter if scale else 0)
    assert np.all(a[np.isfinite(a)] >= 0)
    return a, np.array(pix) * 1000


def faces(mask, axes, step):
    u, v = axes
    shape = mask.shape

    def cut(du, dv):
        s = [slice(None)] * 3
        s[u] = slice(du, shape[u] - step + du)
        s[v] = slice(dv, shape[v] - step + dv)
        return mask[tuple(s)]

    base = cut(0, 0) & cut(step, 0) & cut(step, step) & cut(0, step)
    c = np.array(np.where(base)).T
    i = np.ravel_multi_index(c.T, shape)
    stride = np.array([shape[1] * shape[2], shape[2], 1])
    return c, np.stack(
        [i, i + step * stride[u], i + step * (stride[u] + stride[v]), i + step * stride[v]], 1
    )
