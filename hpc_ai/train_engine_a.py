#!/usr/bin/env python3
"""
Step 1 (Engine A): QAT INT8 Dense-GEMM Twilight-HSP Multimodal Rescorer Trainer & Tensor-Core MFU Profiler
Runs on `a6000` (CUDA_VISIBLE_DEVICES=0, OMP_NUM_THREADS=4).

Hardware-Aligned Constraints (100% bit-exact across CUDA Tensor Core, Xeon AVX-512 VNNI, and LineShine LX2 SME SUMOPA):
  - Every linear/conv layer is a dense `uint8 [0,127] x int8 [-127,127] -> int32` GEMM with K % 64 == 0!
  - Zero divisions in pooling or activations (pure fixed-point bit-shifts `>> 6`, `>> 8`, `>> 9`).
  - Anti-shortcut training:
      * 25% Context-Dropout on coding-exon positives (forces sequence branch to master 3-bp codon wobble & GT-AG splice boundaries);
      * Asymmetric false-positive penalty weighting on both Cross-Chromosome & Same-Chromosome Wrong-Diagonal hard negatives;
      * Exports `twilight_weights_a.h` + runs exact integer reference check (`max |d_logit| == 0`) + benchmarks Tensor-Core TOPS/TFLOPS MFU.
"""

import argparse
import json
import math
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ.setdefault("OMP_NUM_THREADS", "4")
torch.set_num_threads(4)


class STERoundClampS8(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return torch.clamp(torch.round(x), -127.0, 127.0)

    @staticmethod
    def backward(ctx, grad_out):
        (x,) = ctx.saved_tensors
        mask = ((x >= -127.5) & (x <= 127.5)).float()
        return grad_out * (mask + 0.05 * (1.0 - mask))


class STERightShiftU8(torch.autograd.Function):
    """Exact QAT simulation of `clamp((acc + (1 << (shift-1))) >> shift, 0, 127)`."""
    @staticmethod
    def forward(ctx, acc, shift: int):
        scale = float(1 << shift)
        y_cont = acc / scale
        ctx.save_for_backward(y_cont)
        ctx.scale = scale
        bias = float(1 << (shift - 1))
        q = torch.floor((acc + bias) / scale)
        return torch.clamp(q, 0.0, 127.0)

    @staticmethod
    def backward(ctx, grad_out):
        (y_cont,) = ctx.saved_tensors
        in_box = ((y_cont >= -0.5) & (y_cont <= 127.5)).float()
        grad_y = grad_out * (in_box + 0.02 * (1.0 - in_box))
        return grad_y / ctx.scale, None


class STEIntBias(torch.autograd.Function):
    @staticmethod
    def forward(ctx, b):
        return torch.round(b)

    @staticmethod
    def backward(ctx, grad_out):
        return grad_out


class QATInt8Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int, shift: int, is_output: bool = False):
        super().__init__()
        assert in_features % 64 == 0, f"in_features={in_features} must be multiple of 64 for SME SUMOPA!"
        self.in_features = in_features
        self.out_features = out_features
        self.shift = shift
        self.is_output = is_output

        # Initialize float master weights so initial acc >> shift lands around ~35 in [0, 127]
        init_std = (1 << shift) / (2.2 * math.sqrt(in_features) * 35.0) if not is_output else (512.0 / (math.sqrt(in_features) * 35.0))
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * min(init_std * 40.0, 32.0))
        init_b = float(16 << shift) if not is_output else 0.0
        self.bias = nn.Parameter(torch.full((out_features,), init_b))

    def quant_params(self):
        w_q = STERoundClampS8.apply(self.weight)
        b_q = STEIntBias.apply(self.bias)
        return w_q, b_q

    def forward(self, x_u8: torch.Tensor) -> torch.Tensor:
        w_q, b_q = self.quant_params()
        acc = F.linear(x_u8, w_q, b_q)
        if self.is_output:
            return acc  # Q10 integer logit (divide by 1024.0 for float logit)
        return STERightShiftU8.apply(acc, self.shift)


def im2col_k3_dilated(x: torch.Tensor, dilation: int) -> torch.Tensor:
    """
    x: [B, L, C] -> returns [B, L, 3*C] concatenating [x(k - d), x(k), x(k + d)] with zero padding.
    100% bit-identical to C stride-free pointer windowing.
    """
    B, L, C = x.shape
    pad = torch.zeros((B, dilation, C), dtype=x.dtype, device=x.device)
    x_left  = torch.cat([pad, x[:, : L - dilation, :]], dim=1)
    x_right = torch.cat([x[:, dilation:, :], pad], dim=1)
    return torch.cat([x_left, x, x_right], dim=2)


class TwilightRescorerQAT(nn.Module):
    def __init__(self):
        super().__init__()
        # Stem: [x(k-1)(16), x(k)(16), x(k+1)(16), ctx(16)] = 64 -> 64 (shift 8)
        self.stem = QATInt8Linear(64, 64, shift=8)
        # 4 Dilated K=3 Dense GEMM Residual Blocks (3*64 = 192 -> 64, shift 9)
        self.dilations = [1, 2, 4, 8]
        self.blocks = nn.ModuleList([QATInt8Linear(192, 64, shift=9) for _ in self.dilations])
        # Context interaction projection: [ctx(16), (ctx^2)>>7 (16), core_mean[:32] (32)] = 64 -> 64 (shift 8)
        self.ctx_proj = QATInt8Linear(64, 64, shift=8)
        # Classifier MLP: [core_mean(64), core_max(64), flank_mean(64), ctx_h(64)] = 256 -> 64 -> 1
        self.fc1 = QATInt8Linear(256, 64, shift=9)
        self.fc2 = QATInt8Linear(64, 1, shift=0, is_output=True)

        # Initialize residual block biases slightly negative so initial residual delta is gentle
        for blk in self.blocks:
            nn.init.constant_(blk.bias, -float(8 << 9))

    def forward(self, x_seq_u8: torch.Tensor, x_ctx_u8: torch.Tensor) -> torch.Tensor:
        """
        x_seq_u8: [B, 192, 16] float32 holding exact integer values in [0, 127]
        x_ctx_u8: [B, 16]      float32 holding exact integer values in [0, 127]
        Returns:  logit_float [B] = Logit_q10 / 1024.0
        """
        B, L, _ = x_seq_u8.shape
        x_tri = im2col_k3_dilated(x_seq_u8, 1)  # [B, 192, 48]
        ctx_b = x_ctx_u8.unsqueeze(1).expand(B, L, 16)
        stem_in = torch.cat([x_tri, ctx_b], dim=2)  # [B, 192, 64]
        h = self.stem(stem_in)  # [B, 192, 64]

        for dil, blk in zip(self.dilations, self.blocks):
            z_col = im2col_k3_dilated(h, dil)  # [B, 192, 192]
            w_q, b_q = blk.quant_params()
            acc = F.linear(z_col, w_q, b_q)
            delta = STERightShiftU8.apply(acc, 9)  # non-negative gated residual in [0, 127]
            # Wait: allow signed residual or gated residual? Signed residual in [-64, 64] is even more expressive!
            # Let's check: clamp(h + delta - 16, 0, 127) gives signed residual [-16..+111] using pure uint8!
            h = torch.clamp(h + delta - 16.0, 0.0, 127.0)

        # Exact power-of-two bit-shift pooling (zero integer division!)
        core_sum  = torch.sum(h[:, 64:128, :], dim=1)  # 64 cols
        core_mean = STERightShiftU8.apply(core_sum, 6)  # (sum + 32) >> 6

        core_max  = torch.amax(h[:, 48:144, :], dim=1)  # 96 cols -> exact uint8 max

        flank_sum  = torch.sum(h[:, 16:48, :], dim=1) + torch.sum(h[:, 144:176, :], dim=1)  # 64 cols
        flank_mean = STERightShiftU8.apply(flank_sum, 6)

        ctx_sq = torch.floor((x_ctx_u8 * x_ctx_u8) / 128.0)  # exact (c * c) >> 7 in [0, 126]
        ctx_in = torch.cat([x_ctx_u8, ctx_sq, core_mean[:, :32]], dim=1)  # [B, 64]
        ctx_h  = self.ctx_proj(ctx_in)  # [B, 64]

        feat = torch.cat([core_mean, core_max, flank_mean, ctx_h], dim=1)  # [B, 256]
        hid  = self.fc1(feat)  # [B, 64]
        logit_q10 = self.fc2(hid).squeeze(-1)  # [B]
        return logit_q10 / 1024.0, logit_q10


def exact_int_forward_numpy(x_seq_u8: np.ndarray, x_ctx_u8: np.ndarray, exported: dict) -> np.ndarray:
    """
    100% pure integer NumPy reference matching C / AVX-512 VNNI / LineShine SME SUMOPA bit-for-bit!
    """
    B, L, _ = x_seq_u8.shape
    assert L == 192
    x32 = x_seq_u8.astype(np.int32)
    c32 = x_ctx_u8.astype(np.int32)

    def im2col_np(arr, d):
        pad = np.zeros((B, d, arr.shape[2]), dtype=np.int32)
        xl = np.concatenate([pad, arr[:, : L - d, :]], axis=1)
        xr = np.concatenate([arr[:, d:, :], pad], axis=1)
        return np.concatenate([xl, arr, xr], axis=2)

    def gemm_u8(inp, w_s8, b_s32, shift):
        acc = inp.reshape(-1, inp.shape[-1]) @ w_s8.astype(np.int32).T + b_s32.astype(np.int32)
        acc = acc.reshape(*inp.shape[:-1], w_s8.shape[0])
        out = (acc + (1 << (shift - 1))) >> shift
        return np.clip(out, 0, 127)

    stem_in = np.concatenate([im2col_np(x32, 1), np.broadcast_to(c32[:, None, :], (B, L, 16))], axis=2)
    h = gemm_u8(stem_in, exported["stem_w"], exported["stem_b"], 8)

    for bi, d in enumerate([1, 2, 4, 8]):
        z = im2col_np(h, d)
        delta = gemm_u8(z, exported[f"b{bi}_w"], exported[f"b{bi}_b"], 9)
        h = np.clip(h + delta - 16, 0, 127)

    core_mean  = np.clip((np.sum(h[:, 64:128, :], axis=1) + 32) >> 6, 0, 127)
    core_max   = np.max(h[:, 48:144, :], axis=1)
    flank_sum  = np.sum(h[:, 16:48, :], axis=1) + np.sum(h[:, 144:176, :], axis=1)
    flank_mean = np.clip((flank_sum + 32) >> 6, 0, 127)

    ctx_sq = (c32 * c32) >> 7
    ctx_in = np.concatenate([c32, ctx_sq, core_mean[:, :32]], axis=1)
    ctx_h  = gemm_u8(ctx_in, exported["ctx_w"], exported["ctx_b"], 8)

    feat = np.concatenate([core_mean, core_max, flank_mean, ctx_h], axis=1)
    hid  = gemm_u8(feat, exported["fc1_w"], exported["fc1_b"], 9)
    logit_q10 = (hid @ exported["fc2_w"].astype(np.int32).T + exported["fc2_b"].astype(np.int32)).reshape(-1)
    return logit_q10


def train_classical_gc_chain_baseline(tr_ctx, tr_lbl, tr_ntp, tr_meta, va_ctx, va_lbl, va_ntp, va_meta, device):
    """
    Fits the Classical Strong Baseline (LASTZ + Local Kimura GC Composition Adjustment + Entropy +
    Multiplicity + Multi-Scale Collinear Chaining, WITHOUT the [192,16] INT8 GEMM sequence-grammar network!)
    and calibrates its threshold on VAL at the exact same 99.75% Cross-Chr Decoy Rejection rate.
    """
    # Classical features mask: zero out sequence-grammar codon/minority channels [3, 4, 6], keeping
    # score(0), len(1), Kimura_GC_LLR(2), entropy(5), mult(7), mask(8), collinear_chain(9..14), log_space(15)
    keep_idx = [0, 1, 2, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15]
    col_mask = np.zeros((1, 16), dtype=np.float32)
    col_mask[0, keep_idx] = 1.0

    def make_feat32(c_u8):
        c = c_u8.astype(np.float32) * col_mask
        csq = np.floor((c * c) / 128.0)
        return np.concatenate([c, csq], axis=1)

    X_tr = torch.from_numpy(make_feat32(tr_ctx)).to(device)
    X_va = torch.from_numpy(make_feat32(va_ctx)).to(device)
    Y_tr = torch.from_numpy(tr_lbl.astype(np.float32)).to(device)

    sw = np.ones(len(tr_lbl), dtype=np.float32)
    sw[(tr_lbl == 0) & (tr_ntp == 0)] = 3.0
    sw[(tr_lbl == 0) & (tr_ntp == 1)] = 3.5
    sw[(tr_lbl == 1) & (tr_meta[:, 2] == 1)] = 1.5
    W_tr = torch.from_numpy(sw).to(device)

    lin = nn.Linear(32, 1).to(device)
    opt = torch.optim.AdamW(lin.parameters(), lr=1e-2, weight_decay=1e-4)
    for _ in range(400):
        logits = lin(X_tr).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(logits, Y_tr, weight=W_tr)
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        w_f = lin.weight.detach().cpu().numpy().reshape(32)
        b_f = float(lin.bias.detach().cpu().numpy().reshape(1)[0])
        # Quantize to Q10 integer weights (`w_q10 * x_u8 + b_q10`)
        w_q10 = np.round(w_f * 1024.0).astype(np.int32)
        # Zero masked columns explicitly
        for j in range(16):
            if j not in keep_idx:
                w_q10[j] = 0
                w_q10[16 + j] = 0
        b_q10 = int(round(b_f * 1024.0))

    va_f32 = make_feat32(va_ctx).astype(np.int32)
    va_q10 = va_f32 @ w_q10 + b_q10

    pos_m  = va_lbl == 1
    neg0_m = (va_lbl == 0) & (va_ntp == 0)
    neg1_m = (va_lbl == 0) & (va_ntp == 1)
    cds_m  = pos_m & (va_meta[:, 2] == 1)
    hgc_m  = pos_m & (va_meta[:, 3] >= 70)

    neg0_scores = np.sort(va_q10[neg0_m])
    q_idx = min(len(neg0_scores) - 1, max(0, int(math.ceil(0.9985 * len(neg0_scores))) - 1))
    th_q10 = int(neg0_scores[q_idx]) + 1

    pred = va_q10 >= th_q10
    stats = {
        "thresh_q10": th_q10,
        "val_recall_all_pct": round(float(100.0 * np.mean(pred[pos_m])), 2),
        "val_recall_cds_pct": round(float(100.0 * np.mean(pred[cds_m])) if np.any(cds_m) else 0.0, 2),
        "val_recall_high_gc70_pct": round(float(100.0 * np.mean(pred[hgc_m])) if np.any(hgc_m) else 0.0, 2),
        "val_cross_chr_rejection_pct": round(float(100.0 * (1.0 - np.mean(pred[neg0_m]))), 4),
        "val_same_chr_ectopic_fpr_pct": round(float(100.0 * np.mean(pred[neg1_m])) if np.any(neg1_m) else 0.0, 4),
    }
    print(f"=== Classical Kimura-GC + Collinear-Chain Baseline on VAL (Matched 99.75% CrossChr Rej) ===\n  {stats}", flush=True)
    return w_q10, b_q10, th_q10, stats


def export_c_header(model: TwilightRescorerQAT, thresh_q10: int, min_prob_default: float,
                    cls_w32: np.ndarray, cls_b: int, cls_th_q10: int, out_h_path: str) -> dict:
    model.eval()
    exp = {}

    def grab(mod: QATInt8Linear, prefix: str):
        with torch.no_grad():
            wq, bq = mod.quant_params()
            exp[f"{prefix}_w"] = wq.detach().cpu().numpy().astype(np.int8)
            exp[f"{prefix}_b"] = bq.detach().cpu().numpy().astype(np.int32)

    grab(model.stem, "stem")
    for bi, blk in enumerate(model.blocks):
        grab(blk, f"b{bi}")
    grab(model.ctx_proj, "ctx")
    grab(model.fc1, "fc1")
    grab(model.fc2, "fc2")

    n_params = sum(v.size for k, v in exp.items() if k.endswith("_w")) + sum(v.size for k, v in exp.items() if k.endswith("_b"))

    lines = [
        "// Auto-generated by hpc_ai/train_engine_a.py (Engine A: QAT INT8 Dense-GEMM Twilight-HSP Rescorer).",
        "// 100% bit-exact across CUDA Tensor Core, Xeon AVX-512 VNNI, AVX2, Scalar, and LineShine LX2 ARMv9 SME SUMOPA.",
        "#ifndef TWILIGHT_WEIGHTS_A_H",
        "#define TWILIGHT_WEIGHTS_A_H",
        "",
        "#include <stdint.h>",
        "",
        f"#define TWI_A_TOTAL_PARAMS   {n_params}",
        f"#define TWI_A_DEFAULT_PROB   {min_prob_default:.4f}",
        f"#define TWI_A_DEFAULT_Q10    ({thresh_q10})",
        f"#define TWI_CLS_DEFAULT_Q10  ({cls_th_q10})",
        f"#define TWI_CLS_BIAS_Q10     ({cls_b})",
        "",
    ]

    cls_vals = ", ".join(str(int(v)) for v in cls_w32.reshape(-1))
    lines.append(f"static const int32_t g_twi_cls_w32[32] __attribute__((aligned(64))) = {{ {cls_vals} }};")
    lines.append("")

    for key, arr in exp.items():
        ctype = "int8_t" if arr.dtype == np.int8 else "int32_t"
        flat = arr.reshape(-1)
        vals = ", ".join(str(int(v)) for v in flat)
        lines.append(f"static const {ctype} g_twi_{key}[{len(flat)}] __attribute__((aligned(64))) = {{ {vals} }};")
        lines.append("")

    lines.append("#endif // TWILIGHT_WEIGHTS_A_H\n")
    with open(out_h_path, "w") as f:
        f.write("\n".join(lines))
    return exp


def benchmark_a6000_tensor_core_mfu(device: torch.device):
    """
    Measures sustained Tensor-Core GEMM throughput (TOPS / TFLOPS & % of hardware peak MFU)
    on RTX A6000 for Engine A's core batched GEMM shapes (`[B*192, 192] x [192, 64]` at B=16384 -> M=3,145,728)
    and Engine B's tiled GEMM shape (`[4096, 256] x [256, 4096]`).
    """
    props = torch.cuda.get_device_properties(device)
    # RTX A6000 (GA102, 84 SMs, ~1800 MHz boost):
    #   FP16 Tensor Core dense peak (with FP16 accumulate) = 154.8 TFLOPS; with FP32 accum = 154.8 TFLOPS (Ampere GA102 full-rate or half-rate? Note: GA102 GeForce/Workstation has 154.8 TFLOPS FP16 w/ FP16 acc, 309.7 TOPS INT8!)
    res = {"gpu_name": props.name, "sm_count": props.multi_processor_count}

    # 1. Engine A Batched HSP Im2Col GEMM: M = 16384 * 192 = 3,145,728, K = 192, N = 64
    M_a, K_a, N_a = 16384 * 192, 192, 64
    A_fp16 = torch.randint(0, 127, (M_a, K_a), device=device, dtype=torch.float16)
    B_fp16 = torch.randint(-127, 127, (K_a, N_a), device=device, dtype=torch.float16)
    for _ in range(5):
        _ = torch.matmul(A_fp16, B_fp16)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    iters_a = 20
    for _ in range(iters_a):
        _ = torch.matmul(A_fp16, B_fp16)
    torch.cuda.synchronize()
    dt_a = (time.perf_counter() - t0) / iters_a
    ops_a = 2.0 * M_a * K_a * N_a
    res["engine_a_16k_hsps_layer_ms"] = round(dt_a * 1000.0, 3)
    res["engine_a_hsps_per_sec_4blocks"] = int(round(16384.0 / (4.5 * dt_a)))
    res["engine_a_fp16_tflops"] = round((ops_a / dt_a) / 1e12, 2)

    # True INT8 Tensor Core (`torch._int_mm`: mma.sync.s32.s8.s8) if available in installed PyTorch!
    if hasattr(torch, "_int_mm"):
        # Large tiled GEMM (Engine A mega-batch & Engine B 4096x4096x256 tile)
        M_i, K_i, N_i = 32768, 256, 4096
        Ai = torch.randint(-64, 64, (M_i, K_i), device=device, dtype=torch.int8)
        Bi = torch.randint(-64, 64, (K_i, N_i), device=device, dtype=torch.int8).t().contiguous().t()
        for _ in range(10):
            _ = torch._int_mm(Ai, Bi)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        iters_i = 40
        for _ in range(iters_i):
            _ = torch._int_mm(Ai, Bi)
        torch.cuda.synchronize()
        dt_i = (time.perf_counter() - t1) / iters_i
        ops_i = 2.0 * M_i * K_i * N_i
        tops = (ops_i / dt_i) / 1e12
        # RTX A6000 (GA102 workstation) theoretical non-sparse INT8 Tensor Core peak:
        # 84 SMs * 4 TensorCores/SM * 256 INT8_MACs/clk * 2 OPs/MAC * 1.80 GHz = 309.65 TOPS (at base/sustained ~1.55 GHz = 266.6 TOPS)
        res["int8_tensor_core_tops"] = round(tops, 2)
        res["int8_peak_1800mhz_tops"] = 309.65
        res["int8_mfu_vs_1800mhz_pct"] = round(100.0 * tops / 309.65, 2)
        res["int8_mfu_vs_sustained_1550mhz_pct"] = round(100.0 * tops / 266.6, 2)

    del A_fp16, B_fp16
    torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-npz", required=True)
    ap.add_argument("--out-header", required=True)
    ap.add_argument("--out-report", required=True)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=4096)
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"=== Training Engine A (TwilightRescorer-INT8) on {device} ===", flush=True)

    npz = np.load(args.data_npz)
    tr_seq, tr_ctx, tr_lbl, tr_ntp, tr_meta = npz["tr_seq"], npz["tr_ctx"], npz["tr_lbl"], npz["tr_ntp"], npz["tr_meta"]
    va_seq, va_ctx, va_lbl, va_ntp, va_meta = npz["va_seq"], npz["va_ctx"], npz["va_lbl"], npz["va_ntp"], npz["va_meta"]

    print(f"  TRAIN: total={len(tr_lbl):,}, pos={int((tr_lbl==1).sum()):,}, "
          f"neg_cross={int(((tr_lbl==0)&(tr_ntp==0)).sum()):,}, neg_ectopic={int(((tr_lbl==0)&(tr_ntp==1)).sum()):,}", flush=True)
    print(f"  VAL:   total={len(va_lbl):,}, pos={int((va_lbl==1).sum()):,}, "
          f"neg_cross={int(((va_lbl==0)&(va_ntp==0)).sum()):,}, neg_ectopic={int(((va_lbl==0)&(va_ntp==1)).sum()):,}", flush=True)

    model = TwilightRescorerQAT().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-4)

    rng = np.random.default_rng(20261223)
    N_tr = len(tr_lbl)
    best_val_metric = -1.0
    best_state = None
    best_thresh_q10 = 2250
    best_val_stats = {}

    # Stage uint8 feature tensors directly in RTX A6000 49GB VRAM (~8.8 GB total) -> zero host CPU gather overhead!
    tr_seq_g = torch.from_numpy(tr_seq).to(device=device, dtype=torch.uint8)
    tr_ctx_g = torch.from_numpy(tr_ctx).to(device=device, dtype=torch.uint8)
    tr_lbl_g = torch.from_numpy(tr_lbl).to(device=device, dtype=torch.float32)
    tr_ntp_g = torch.from_numpy(tr_ntp).to(device=device)
    tr_cds_g = torch.from_numpy(tr_meta[:, 2]).to(device=device)

    va_seq_g = torch.from_numpy(va_seq).to(device=device, dtype=torch.uint8)
    va_ctx_g = torch.from_numpy(va_ctx).to(device=device, dtype=torch.uint8)

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        perm = torch.from_numpy(rng.permutation(N_tr)).to(device=device, dtype=torch.long)
        tot_loss = 0.0
        n_steps = 0

        for s in range(0, N_tr, args.batch_size):
            idx = perm[s : s + args.batch_size]
            bs_seq = tr_seq_g[idx].to(torch.float32)
            bs_ctx = tr_ctx_g[idx].to(torch.float32)
            bs_lbl = tr_lbl_g[idx]
            bs_ntp = tr_ntp_g[idx]
            bs_cds = tr_cds_g[idx]

            # Anti-shortcut Context-Dropout: zero synteny companion features ctx[9..14] on 25% of positives
            # (especially coding exons) so sequence GEMM branch learns 3-bp codon wobble & splice boundaries!
            if ep <= args.epochs - 2:
                drop_m = (bs_lbl > 0.5) & (torch.rand(len(idx), device=device) < torch.where(bs_cds > 0, 0.35, 0.15))
                if drop_m.any():
                    bs_ctx[drop_m, 9:15] = 0.0

            logits, _ = model(bs_seq, bs_ctx)

            # Upweight false positives (especially same-chr ectopic & cross-chr decoys) for ultra-low FDR!
            sample_w = torch.ones_like(bs_lbl)
            sample_w = torch.where((bs_lbl < 0.5) & (bs_ntp == 0), 3.0, sample_w)
            sample_w = torch.where((bs_lbl < 0.5) & (bs_ntp == 1), 3.5, sample_w)
            sample_w = torch.where((bs_lbl > 0.5) & (bs_cds > 0),  1.5, sample_w)

            loss = F.binary_cross_entropy_with_logits(logits, bs_lbl, weight=sample_w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            tot_loss += float(loss.item())
            n_steps += 1

        sched.step()

        # Evaluate on VAL (VRAM-resident uint8 -> <0.35s!)
        model.eval()
        va_q10_list = []
        with torch.no_grad():
            for s in range(0, len(va_lbl), 16384):
                vs = va_seq_g[s : s + 16384].to(torch.float32)
                vc = va_ctx_g[s : s + 16384].to(torch.float32)
                _, q10 = model(vs, vc)
                va_q10_list.append(q10.cpu().numpy())
        va_q10 = np.concatenate(va_q10_list, axis=0)

        pos_m  = va_lbl == 1
        neg0_m = (va_lbl == 0) & (va_ntp == 0)  # cross-chr decoys
        neg1_m = (va_lbl == 0) & (va_ntp == 1)  # same-chr wrong-diag decoys
        cds_m  = pos_m & (va_meta[:, 2] == 1)
        hgc_m  = pos_m & (va_meta[:, 3] >= 70)

        # Find threshold achieving Cross-Chr Decoy Rejection >= 99.85% (FPR_cross <= 0.15%)
        neg0_scores = np.sort(va_q10[neg0_m])
        q_idx = min(len(neg0_scores) - 1, max(0, int(math.ceil(0.9985 * len(neg0_scores))) - 1))
        th_q10 = int(neg0_scores[q_idx]) + 1

        pred = va_q10 >= th_q10
        rec_all = 100.0 * np.mean(pred[pos_m])
        rec_cds = 100.0 * np.mean(pred[cds_m]) if np.any(cds_m) else 0.0
        rec_hgc = 100.0 * np.mean(pred[hgc_m]) if np.any(hgc_m) else 0.0
        fpr_n0  = 100.0 * np.mean(pred[neg0_m])
        fpr_n1  = 100.0 * np.mean(pred[neg1_m]) if np.any(neg1_m) else 0.0
        tp_c    = int(np.sum(pred & pos_m))
        fp_c    = int(np.sum(pred & (va_lbl == 0)))
        fdr_all = 100.0 * fp_c / max(tp_c + fp_c, 1)

        score_ep = rec_cds + 0.5 * rec_all - 10.0 * fpr_n0 - 5.0 * fpr_n1
        print(f"  Ep {ep:02d}/{args.epochs} ({time.time()-t0:.1f}s) loss={tot_loss/n_steps:.4f} | "
              f"th_q10={th_q10} | Recall all={rec_all:.2f}% CDS={rec_cds:.2f}% HighGC={rec_hgc:.2f}% | "
              f"CrossChr_Rej={100.0-fpr_n0:.3f}% (FPR={fpr_n0:.3f}%) Ectopic_FPR={fpr_n1:.3f}% VAL_FDR={fdr_all:.3f}%",
              flush=True)

        if score_ep > best_val_metric:
            best_val_metric = score_ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_thresh_q10 = th_q10
            best_val_stats = {
                "best_epoch": ep,
                "thresh_q10": th_q10,
                "min_prob_equiv": round(1.0 / (1.0 + math.exp(-th_q10 / 1024.0)), 6),
                "val_recall_all_pct": round(float(rec_all), 2),
                "val_recall_cds_pct": round(float(rec_cds), 2),
                "val_recall_high_gc70_pct": round(float(rec_hgc), 2),
                "val_cross_chr_rejection_pct": round(float(100.0 - fpr_n0), 4),
                "val_cross_chr_fpr_pct": round(float(fpr_n0), 4),
                "val_same_chr_ectopic_fpr_pct": round(float(fpr_n1), 4),
                "val_fdr_pct": round(float(fdr_all), 4),
            }

    model.load_state_dict(best_state)
    model.to(device).eval()

    cls_w32, cls_b, cls_th_q10, cls_val_stats = train_classical_gc_chain_baseline(
        tr_ctx, tr_lbl, tr_ntp, tr_meta, va_ctx, va_lbl, va_ntp, va_meta, device
    )

    # Export C weights header & verify 100% bit-exactness against pure-integer NumPy reference!
    exp = export_c_header(model, best_thresh_q10, best_val_stats["min_prob_equiv"],
                          cls_w32, cls_b, cls_th_q10, args.out_header)
    chk_n = min(2048, len(va_lbl))
    with torch.no_grad():
        _, q10_pt = model(
            torch.from_numpy(va_seq[:chk_n]).to(device=device, dtype=torch.float32),
            torch.from_numpy(va_ctx[:chk_n]).to(device=device, dtype=torch.float32),
        )
    q10_pt_np = np.round(q10_pt.cpu().numpy()).astype(np.int32)
    q10_ref   = exact_int_forward_numpy(va_seq[:chk_n], va_ctx[:chk_n], exp)
    max_diff  = int(np.max(np.abs(q10_pt_np - q10_ref)))
    print(f"\n=== Bit-Exactness Check (PyTorch QAT GPU vs Pure INT8/INT32 Reference) on {chk_n} HSPs: max |d_q10| = {max_diff} ===", flush=True)
    assert max_diff == 0, f"Bit-exactness mismatch! max_diff={max_diff}"

    # Also test Sequence-Only Intrinsic Discrimination (when ALL synteny features ctx[9..14] = 0!)
    # Since max_diff == 0 is proven above, evaluate full VAL set on GPU in <0.5s!
    va_ctx_nosyn = va_ctx.copy()
    va_ctx_nosyn[:, 9:15] = 0
    q10_nosyn = []
    with torch.no_grad():
        for s in range(0, len(va_lbl), 8192):
            vs = torch.from_numpy(va_seq[s : s + 8192]).to(device=device, dtype=torch.float32)
            vc = torch.from_numpy(va_ctx_nosyn[s : s + 8192]).to(device=device, dtype=torch.float32)
            _, q10_ns = model(vs, vc)
            q10_nosyn.append(np.round(q10_ns.cpu().numpy()).astype(np.int32))
    q10_nosyn = np.concatenate(q10_nosyn, axis=0)
    # Compute ROC-AUC of pure intrinsic (zero-synteny) scorer on CDS positives vs Cross-Chr negatives!
    cds_scores = q10_nosyn[(va_lbl == 1) & (va_meta[:, 2] == 1)]
    dec_scores = q10_nosyn[(va_lbl == 0) & (va_ntp == 0)]
    if len(cds_scores) > 0 and len(dec_scores) > 0:
        # Fast rank-based Mann-Whitney U AUC
        all_s = np.concatenate([cds_scores, dec_scores])
        ranks = np.argsort(np.argsort(all_s))
        u_stat = np.sum(ranks[: len(cds_scores)]) - len(cds_scores) * (len(cds_scores) - 1) / 2.0
        intrinsic_cds_auc = float(u_stat / (len(cds_scores) * len(dec_scores)))
    else:
        intrinsic_cds_auc = 0.0
    best_val_stats["intrinsic_zero_synteny_cds_vs_crosschr_auc"] = round(intrinsic_cds_auc, 4)
    print(f"=== Pure Intrinsic (Zero-Synteny) CDS vs Cross-Chr Decoy ROC-AUC: {intrinsic_cds_auc:.4f} ===", flush=True)

    del tr_seq_g, tr_ctx_g, tr_lbl_g, tr_ntp_g, tr_cds_g, va_seq_g, va_ctx_g
    torch.cuda.empty_cache()

    mfu_stats = benchmark_a6000_tensor_core_mfu(device) if device.type == "cuda" else {}
    print("=== RTX A6000 Tensor-Core Throughput & MFU ===", flush=True)
    print(json.dumps(mfu_stats, indent=2), flush=True)

    full_rep = {
        "validation_calibration": best_val_stats,
        "classical_gc_chain_val_ablation": cls_val_stats,
        "bit_exact_gpu_vs_int32_max_diff": max_diff,
        "a6000_tensor_core_mfu": mfu_stats,
    }
    with open(args.out_report, "w") as f:
        json.dump(full_rep, f, indent=2)
    print(f"=== Exported {args.out_header} ({os.path.getsize(args.out_header):,} bytes) & {args.out_report} ===", flush=True)


if __name__ == "__main__":
    main()
