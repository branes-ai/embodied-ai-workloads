"""Q4_K and Q6_K quantization in numpy: ggml's reference quantizers, ported (MIT License,
the ggml authors; see THIRD_PARTY_NOTICES.md).

gguf-py (the `gguf` package) quantizes F16, BF16, Q4_0, Q5_0 and Q8_0, but raises
NotImplementedError for the K-quants. This module ports ggml's quantize_row_q4_K_ref and
quantize_row_q6_K_ref (ggml/src/ggml-quants.c, MIT License, the ggml authors), the
functions llama-quantize calls for those types when it has no importance matrix.

The port gives ggml's bytes, bit for bit: every operation is float32, in ggml's order, with
its sums accumulated element by element, and nearest_int as round half to even. It is
vectorized across blocks only. ggml's C must likewise be compiled without contracting
multiply-adds into FMAs (-ffp-contract=off, or a target without FMA), which can change the
last bit of a sum. tests/test_kquants.py checks the bytes against ggml's own output,
recorded from llama.cpp e6f2ec01f.

quantize(x, "q4_k" | "q6_k") takes a float32 array whose last axis is a multiple of 256 and
returns uint8 rows of 144 (Q4_K) or 210 (Q6_K) bytes per 256 values, as GGUFWriter's
add_tensor(..., raw_dtype=...) takes them.
"""

import numpy as np

QK_K = 256
BLOCK_BYTES = {"q4_k": 144, "q6_k": 210}
GROUP_MAX_EPS = np.float32(1e-15)

f32 = np.float32


def _nearest_int(v):
    """ggml's nearest_int: round half to even, for |v| < 2^22."""
    return np.rint(v).astype(np.int32)


def _fp16(v):
    """GGML_FP32_TO_FP16 then GGML_FP16_TO_FP32: the stored scale, as the kernel reads it."""
    return v.astype(np.float16).astype(np.float32)


def _make_qkx2_quants(x, w, nmax, rmin, rdelta, nstep):
    """make_qkx2_quants over groups x[g, :n] (use_mad false): (scale[g], the_min[g], L[g, n])."""
    groups, n = x.shape
    nmax_f = f32(nmax)
    mn = x[:, 0].copy()
    mx = x[:, 0].copy()
    sum_w = w[:, 0].copy()
    sum_x = sum_w * x[:, 0]
    for i in range(1, n):
        mn = np.where(x[:, i] < mn, x[:, i], mn)
        mx = np.where(x[:, i] > mx, x[:, i], mx)
        sum_w = sum_w + w[:, i]
        sum_x = sum_x + w[:, i] * x[:, i]
    mn = np.where(mn > 0, f32(0), mn)
    flat = mx == mn
    rng = np.where(flat, f32(1), mx - mn)        # only to keep the flat groups finite
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        iscale = nmax_f / rng
        scale = f32(1) / iscale
        L = np.clip(_nearest_int(iscale[:, None] * (x - mn[:, None])), 0, nmax)
        best = np.zeros(groups, np.float32)
        for i in range(n):
            diff = scale * L[:, i].astype(np.float32) + mn - x[:, i]
            best = best + w[:, i] * (diff * diff)
        for step in range(nstep + 1):
            # max - min with the min of the best step so far, as ggml updates it in place.
            rng = np.where(flat, f32(1), mx - mn)
            iscale = (f32(rmin) + f32(rdelta) * f32(step) + nmax_f) / rng
            laux = np.clip(_nearest_int(iscale[:, None] * (x - mn[:, None])), 0, nmax)
            lf = laux.astype(np.float32)
            sum_l = np.zeros(groups, np.float32)
            sum_l2 = np.zeros(groups, np.float32)
            sum_xl = np.zeros(groups, np.float32)
            for i in range(n):
                wl = w[:, i] * lf[:, i]
                sum_l = sum_l + wl
                sum_l2 = sum_l2 + wl * lf[:, i]
                sum_xl = sum_xl + wl * x[:, i]
            D = sum_w * sum_l2 - sum_l * sum_l
            ok = D > 0
            this_scale = (sum_w * sum_xl - sum_x * sum_l) / D
            this_min = (sum_l2 * sum_x - sum_l * sum_xl) / D
            pos = this_min > 0
            this_scale = np.where(pos, sum_xl / sum_l2, this_scale)
            this_min = np.where(pos, f32(0), this_min)
            cur = np.zeros(groups, np.float32)
            for i in range(n):
                diff = this_scale * lf[:, i] + this_min - x[:, i]
                cur = cur + w[:, i] * (diff * diff)
            take = ok & (cur < best) & ~flat
            L = np.where(take[:, None], laux, L)
            best = np.where(take, cur, best)
            scale = np.where(take, this_scale, scale)
            mn = np.where(take, this_min, mn)
    L = np.where(flat[:, None], 0, L)
    scale = np.where(flat, f32(0), scale)
    return scale.astype(np.float32), (-mn).astype(np.float32), L


def _quantize_q4_k(x):
    nb = x.shape[0]
    xs = x.reshape(nb * 8, 32)
    sum_x2 = np.zeros(nb * 8, np.float32)
    for i in range(32):
        sum_x2 = sum_x2 + xs[:, i] * xs[:, i]
    av_x = np.sqrt(sum_x2 / f32(32))
    weights = av_x[:, None] + np.abs(xs)
    scales, mins, L = _make_qkx2_quants(xs, weights, 15, -1.0, 0.1, 20)
    scales = scales.reshape(nb, 8)
    mins = mins.reshape(nb, 8)
    L = L.reshape(nb, 8, 32)
    max_scale = np.zeros(nb, np.float32)
    max_min = np.zeros(nb, np.float32)
    for j in range(8):
        max_scale = np.where(scales[:, j] > max_scale, scales[:, j], max_scale)
        max_min = np.where(mins[:, j] > max_min, mins[:, j], max_min)
    with np.errstate(divide="ignore"):
        inv_scale = np.where(max_scale > 0, f32(63) / max_scale, f32(0))
        inv_min = np.where(max_min > 0, f32(63) / max_min, f32(0))
    ls = np.minimum(_nearest_int(inv_scale[:, None] * scales) & 0xFF, 63).astype(np.uint8)
    lm = np.minimum(_nearest_int(inv_min[:, None] * mins) & 0xFF, 63).astype(np.uint8)
    sc = np.zeros((nb, 12), np.uint8)
    sc[:, 0:4] = ls[:, 0:4]
    sc[:, 4:8] = lm[:, 0:4]
    sc[:, 8:12] = (ls[:, 4:8] & 0xF) | ((lm[:, 4:8] & 0xF) << 4)
    sc[:, 0:4] |= (ls[:, 4:8] >> 4) << 6
    sc[:, 4:8] |= (lm[:, 4:8] >> 4) << 6
    d16 = (max_scale / f32(63)).astype(np.float16)
    dmin16 = (max_min / f32(63)).astype(np.float16)
    # get_scale_min_k4 reads back the 6-bit scales and mins just packed: ls and lm.
    d = d16.astype(np.float32)[:, None] * ls.astype(np.float32)
    dm = dmin16.astype(np.float32)[:, None] * lm.astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        requant = np.clip(_nearest_int((x.reshape(nb, 8, 32) + dm[:, :, None]) / d[:, :, None]), 0, 15)
    L = np.where((d != 0)[:, :, None], requant, L).reshape(nb, 256).astype(np.uint8)
    qs = np.empty((nb, 128), np.uint8)
    for k, j in enumerate(range(0, 256, 64)):
        qs[:, 32 * k:32 * k + 32] = L[:, j:j + 32] | (L[:, j + 32:j + 64] << 4)
    return np.concatenate([d16.view(np.uint8).reshape(nb, 2), dmin16.view(np.uint8).reshape(nb, 2), sc, qs],
                          axis=1)


def _make_qx_quants(x, nmax):
    """make_qx_quants(n, nmax, x, L, rmse_type 1, no weights) over groups: (scale[g], L[g, n])."""
    groups, n = x.shape
    ax = np.abs(x)
    first = np.argmax(ax, axis=1)                 # the first of equal magnitudes, as ggml's '>'
    amax = ax[np.arange(groups), first]
    mx = x[np.arange(groups), first]
    zero = amax < GROUP_MAX_EPS
    mxs = np.where(zero, f32(1), mx)
    w = x * x

    def sums(iscale):
        l = np.clip(_nearest_int(iscale[:, None] * x), -nmax, nmax - 1)
        lf = l.astype(np.float32)
        sumlx = np.zeros(groups, np.float32)
        suml2 = np.zeros(groups, np.float32)
        for i in range(n):
            sumlx = sumlx + w[:, i] * x[:, i] * lf[:, i]
            suml2 = suml2 + w[:, i] * lf[:, i] * lf[:, i]
        return l + nmax, sumlx, suml2

    with np.errstate(divide="ignore", invalid="ignore"):
        L, sumlx, suml2 = sums(f32(-nmax) / mxs)
        scale = np.where(suml2 != 0, sumlx / suml2, f32(0))
        best = scale * sumlx
        for step in range(-9, 10):
            if step == 0:
                continue
            Ls, sumlx, suml2 = sums(-(f32(nmax) + f32(0.1) * f32(step)) / mxs)
            take = (suml2 > 0) & (sumlx * sumlx > best * suml2)
            L = np.where(take[:, None], Ls, L)
            scale = np.where(take, sumlx / suml2, scale)
            best = np.where(take, scale * sumlx, best)
    L = np.where(zero[:, None], 0, L)
    scale = np.where(zero, f32(0), scale)
    return scale.astype(np.float32), L


def _quantize_q6_k(x):
    nb = x.shape[0]
    scales, L = _make_qx_quants(x.reshape(nb * 16, 16), 32)
    scales = scales.reshape(nb, 16)
    L = L.reshape(nb, 16, 16)
    max_scale = np.zeros(nb, np.float32)
    max_abs = np.zeros(nb, np.float32)
    for ib in range(16):
        a = np.abs(scales[:, ib])
        take = a > max_abs
        max_abs = np.where(take, a, max_abs)
        max_scale = np.where(take, scales[:, ib], max_scale)
    zero = max_abs < GROUP_MAX_EPS
    with np.errstate(divide="ignore", invalid="ignore"):
        iscale = f32(-128) / np.where(zero, f32(1), max_scale)
        d16 = (f32(1) / iscale).astype(np.float16)
        sc = np.minimum(127, _nearest_int(iscale[:, None] * scales)).astype(np.int8)
        d = d16.astype(np.float32)[:, None] * sc.astype(np.float32)
        requant = np.clip(_nearest_int(x.reshape(nb, 16, 16) / d[:, :, None]), -32, 31) + 32
    L = np.where((d != 0)[:, :, None], requant, L).reshape(nb, 256).astype(np.uint8)
    ql = np.empty((nb, 128), np.uint8)
    qh = np.empty((nb, 64), np.uint8)
    for k, j in enumerate((0, 128)):
        q = [L[:, j + 32 * m:j + 32 * m + 32] for m in range(4)]
        ql[:, 64 * k:64 * k + 32] = (q[0] & 0xF) | ((q[2] & 0xF) << 4)
        ql[:, 64 * k + 32:64 * k + 64] = (q[1] & 0xF) | ((q[3] & 0xF) << 4)
        qh[:, 32 * k:32 * k + 32] = (q[0] >> 4) | ((q[1] >> 4) << 2) | ((q[2] >> 4) << 4) | ((q[3] >> 4) << 6)
    out = np.concatenate([ql, qh, sc.view(np.uint8), d16.view(np.uint8).reshape(nb, 2)], axis=1)
    out[zero] = 0                                 # ggml memsets an all-zero block
    return out


def quantize(x, scheme):
    """x quantized to scheme ("q4_k" or "q6_k"): uint8, shape x.shape[:-1] + (bytes per row,)."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    if x.shape[-1] % QK_K:
        raise ValueError("rows of %d values are not a multiple of %d, the K-quants' block"
                         % (x.shape[-1], QK_K))
    if not np.all(np.isfinite(x)):
        raise ValueError("the values to quantize are not all finite")
    fn = {"q4_k": _quantize_q4_k, "q6_k": _quantize_q6_k}[scheme]
    blocks = fn(x.reshape(-1, QK_K))
    return blocks.reshape(x.shape[:-1] + (x.shape[-1] // QK_K * BLOCK_BYTES[scheme],))
