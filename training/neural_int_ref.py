#!/usr/bin/env python3
"""
Pure-NumPy / zero-PyTorch reference integer implementation of the 8-channel DNA
feature encoder and 4-layer INT8 1D Dilated CNN + L2 normalization + self-bias head.
Shared by `training/train_neural_scorer.py` and `tests/test_neural_isa_bitexact.py`.
"""

import math
import numpy as np


def isqrt_exact(n: int) -> int:
    return math.isqrt(int(n))


def c_trunc_div(a: int, b: int) -> int:
    if a >= 0:
        return a // b
    return -((-a) // b)


def encode_dna_8ch_int8_np(seq_u8: np.ndarray, L: int):
    """
    Exact integer 8-channel feature encoder matching C `nr_encode_8ch` bit-for-bit.
    Returns (feat: int8[L, 8], bidx: uint8[L]).
    """
    feat = np.zeros((L, 8), dtype=np.int8)
    bidx = np.full(L, 4, dtype=np.uint8)
    if L == 0:
        return feat, bidx

    s = seq_u8[:L]
    is_a = (s == ord('A')) | (s == ord('a'))
    is_c = (s == ord('C')) | (s == ord('c'))
    is_g = (s == ord('G')) | (s == ord('g'))
    is_t = (s == ord('T')) | (s == ord('t'))
    is_lower = ((s >= ord('a')) & (s <= ord('z'))) & (is_a | is_c | is_g | is_t)
    is_acgt  = is_a | is_c | is_g | is_t

    feat[is_a, 0] = 100
    feat[is_c, 1] = 100
    feat[is_g, 2] = 100
    feat[is_t, 3] = 100
    feat[is_lower, 4] = 100
    feat[~is_acgt, 4] = -100

    bidx[is_a] = 0
    bidx[is_c] = 1
    bidx[is_g] = 2
    bidx[is_t] = 3

    pad = 32
    gc2 = np.ones(L + 2 * pad, dtype=np.int32)
    gc2_core = np.ones(L, dtype=np.int32)
    gc2_core[is_c | is_g] = 2
    gc2_core[is_a | is_t] = 0
    gc2[pad : pad + L] = gc2_core
    pref_gc2 = np.zeros(L + 2 * pad + 1, dtype=np.int32)
    np.cumsum(gc2, out=pref_gc2[1:])

    idx = np.arange(L, dtype=np.int32) + pad
    sum16 = pref_gc2[idx + 8]  - pref_gc2[idx - 8]
    sum64 = pref_gc2[idx + 32] - pref_gc2[idx - 32]
    feat[:, 5] = (((sum16 - 16) * 25) >> 2).astype(np.int8)
    feat[:, 6] = (((sum64 - 64) * 25) >> 4).astype(np.int8)

    cpg_pad  = np.zeros(L + 2 * pad, dtype=np.int32)
    homo_pad = np.zeros(L + 2 * pad, dtype=np.int32)
    if L >= 2:
        b0 = bidx[:-1]
        b1 = bidx[1:]
        cpg_pad[pad : pad + L - 1]  = ((b0 == 1) & (b1 == 2)).astype(np.int32)
        homo_pad[pad : pad + L - 1] = ((b0 == b1) & (b0 < 4)).astype(np.int32)
    pref_cpg  = np.zeros(L + 2 * pad + 1, dtype=np.int32)
    pref_homo = np.zeros(L + 2 * pad + 1, dtype=np.int32)
    np.cumsum(cpg_pad,  out=pref_cpg[1:])
    np.cumsum(homo_pad, out=pref_homo[1:])

    cpg16  = pref_cpg[idx + 8]  - pref_cpg[idx - 8]
    homo16 = pref_homo[idx + 8] - pref_homo[idx - 8]
    ch7 = ((cpg16 * 2 - homo16) * 25) >> 2
    feat[:, 7] = np.clip(ch7, -100, 100).astype(np.int8)

    return feat, bidx


def exact_int_encode_seq_py(feat_s8: np.ndarray, w: dict):
    """100% pure integer reference forward pass matching C `nr_encode_arena` bit-for-bit."""
    L = feat_s8.shape[0]
    x = feat_s8.astype(np.int32)
    acc0 = x @ w["stem_w"].astype(np.int32).T + w["stem_b"][None, :]
    h = np.clip((acc0 + 64) >> 7, 0, 127).astype(np.int32)

    for blk in w["blocks"]:
        d = blk["dilation"]
        dw_w = blk["dw_w"].astype(np.int32)
        acc_dw = np.broadcast_to(blk["dw_b"][None, :], (L, 32)).copy()
        for m in range(5):
            shift = (m - 2) * d
            if shift < 0:
                src_s, dst_s, ln = 0, -shift, L + shift
            elif shift > 0:
                src_s, dst_s, ln = shift, 0, L - shift
            else:
                src_s, dst_s, ln = 0, 0, L
            if ln > 0:
                acc_dw[dst_s : dst_s + ln] += h[src_s : src_s + ln] * dw_w[None, :, m]
        z = np.clip((acc_dw + 64) >> 7, 0, 127)
        acc_pw = z @ blk["pw_w"].astype(np.int32).T + blk["pw_b"][None, :]
        h = np.clip(h + ((acc_pw + 64) >> 7), 0, 127)

    acc_u = h @ w["u_w"].astype(np.int32).T + w["u_b"][None, :]
    u_raw = np.clip((acc_u + 64) >> 7, -512, 512)
    u_q = np.zeros((L, 16), dtype=np.int8)
    for i in range(L):
        ei = int(np.sum(u_raw[i] * u_raw[i]))
        ri = max(isqrt_exact(ei), 16)
        for k in range(16):
            u_q[i, k] = max(-64, min(64, c_trunc_div(int(u_raw[i, k]) * 64, ri)))

    acc_b = h @ w["bh_w"].astype(np.int32) + x @ w["bx_w"].astype(np.int32) + w["b_bias"]
    b_q = np.clip((acc_b + 64) >> 7, 0, 512).astype(np.int16)
    return u_q, b_q
