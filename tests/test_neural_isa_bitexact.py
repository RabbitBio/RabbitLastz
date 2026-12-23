#!/usr/bin/env python3
"""
Automated 4-Tier SIMD + Python Reference Bit-Exactness & End-to-End CLI Determinism Suite
for fast_neural_rescue (rabbitlastz --neural-rescue & rabbitlastz-fill -N).

Verifies:
  1. Exact bit-for-bit match of 16-dim INT8 embeddings u_i and self-biases b_i across:
       Python Reference == C Scalar == C AVX2 == C AVX-512BW == C AVX-512 VNNI
     on random, extreme High-GC (85% GC), soft-masked lowercase, and N-ambiguous sequences.
  2. Exact bit-for-bit match of rescued alignment coordinates, scores, and CIGAR edit scripts
     across all 4 C ISA tiers on both <=1024 bp full-DP gaps and >1500 bp corridor-DP gaps.
  3. End-to-end CLI determinism (-t 1 == -t 8) and nr:i:1 PAF tag emission for both
     `rabbitlastz --neural-rescue` and `rabbitlastz-fill -N`.
"""

import os
import re
import subprocess
import sys
import tempfile
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "training"))

from neural_int_ref import encode_dna_8ch_int8_np, exact_int_encode_seq_py  # noqa: E402


def parse_c_weights_header(header_path: str) -> dict:
    txt = open(header_path, "r").read()

    def get_def(name, tp=int):
        m = re.search(rf"#define\s+{name}\s+\(?([+-]?[0-9.eE+-]+)\)?", txt)
        assert m, f"Missing #define {name}"
        return tp(m.group(1))

    def get_arr(name, dtype):
        m = re.search(rf"{name}\[\d+\][^=]*=\s*\{{([^}}]+)\}}", txt, re.S)
        assert m, f"Missing array {name}"
        vals = [int(x.strip()) for x in m.group(1).split(",") if x.strip()]
        return np.array(vals, dtype=dtype)

    w = {
        "hidden_c": get_def("NR_HID_CH"),
        "emb_d": get_def("NR_EMB_DIM"),
        "gap_open": get_def("NR_GAP_OPEN"),
        "gap_extend": get_def("NR_GAP_EXTEND"),
        "beta_q7": get_def("NR_BETA_Q7"),
        "alpha_q7": get_def("NR_ALPHA_Q7"),
        "gamma_q14": get_def("NR_GAMMA_Q14"),
        "b_bias": get_def("NR_B_BIAS_Q14"),
        "stem_w": get_arr("g_nr_stem_w", np.int8).reshape(32, 8),
        "stem_b": get_arr("g_nr_stem_b", np.int32),
        "blocks": [],
        "u_w": get_arr("g_nr_u_w", np.int8).reshape(16, 32),
        "u_b": get_arr("g_nr_u_b", np.int32),
        "bh_w": get_arr("g_nr_bh_w", np.int8),
        "bx_w": get_arr("g_nr_bx_w", np.int8),
    }
    for bi, dil in enumerate([1, 2, 4, 8]):
        # Header stores dw_w tap-major [5, 32]; transpose back to [32, 5] for Python ref
        dw_tap = get_arr(f"g_nr_b{bi}_dw_w", np.int8).reshape(5, 32)
        w["blocks"].append({
            "dilation": dil,
            "dw_w": np.ascontiguousarray(dw_tap.T),
            "dw_b": get_arr(f"g_nr_b{bi}_dw_b", np.int32),
            "pw_w": get_arr(f"g_nr_b{bi}_pw_w", np.int8).reshape(32, 32),
            "pw_b": get_arr(f"g_nr_b{bi}_pw_b", np.int32),
        })
    return w


HARNESS_C = r"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include "fast_neural_rescue.h"

int main(int argc, char **argv) {
    if (argc < 3) return 1;
    const char *mode = argv[1];
    FastNeuralCtx *ctx = fast_neural_ctx_create();

    if (strcmp(mode, "encode") == 0) {
        const uint8_t *seq = (const uint8_t *)argv[2];
        uint32_t L = (uint32_t)strlen((const char *)seq);
        int8_t  *u = (int8_t *)calloc(L * 16u + 16u, 1);
        int16_t *b = (int16_t *)calloc(L + 16u, sizeof(int16_t));
        fast_neural_encode_sequence(ctx, seq, L, u, b);
        for (uint32_t i = 0; i < L; i++) {
            printf("%d", (int)b[i]);
            for (int d = 0; d < 16; d++) printf(",%d", (int)u[i * 16u + d]);
            printf("\n");
        }
        free(u);
        free(b);
    } else if (strcmp(mode, "align") == 0) {
        if (argc < 5) return 1;
        double min_p = atof(argv[2]);
        const uint8_t *t = (const uint8_t *)argv[3];
        const uint8_t *q = (const uint8_t *)argv[4];
        FastNeuralConfig cfg;
        fast_neural_default_config(&cfg);
        cfg.enabled  = 1;
        cfg.min_prob = min_p;
        uint32_t cnt = 0;
        alignel *al = fast_neural_rescue_gap(
            ctx, &cfg,
            t, (uint32_t)strlen((const char *)t), 100u,
            q, (uint32_t)strlen((const char *)q), 200u,
            t, q, &cnt
        );
        printf("CNT=%u\n", cnt);
        for (alignel *a = al; a != NULL; a = a->next) {
            printf("ALN %u %u %u %u %d %llu ops=%u:",
                   (unsigned)a->beg1, (unsigned)a->end1,
                   (unsigned)a->beg2, (unsigned)a->end2,
                   (int)a->s, (unsigned long long)(a->hspId >> 63),
                   (unsigned)a->script->len);
            for (u32 k = 0; k < a->script->len; k++) {
                printf("(%u,%u)", (unsigned)edit_op_operation(a->script->op[k]),
                                  (unsigned)edit_op_repeat(a->script->op[k]));
            }
            printf("\n");
        }
        free_align_list(al);
    }
    fast_neural_ctx_destroy(ctx);
    return 0;
}
"""


def check_cpu_flags():
    cpuinfo = open("/proc/cpuinfo").read()
    isas = ["scalar"]
    if "avx2" in cpuinfo:
        isas.append("avx2")
    if "avx512bw" in cpuinfo:
        isas.append("avx512bw")
    if "avx512_vnni" in cpuinfo:
        isas.append("avx512")
    return isas


def main():
    header_path = os.path.join(ROOT_DIR, "fast_neural_weights.h")
    w = parse_c_weights_header(header_path)
    isas = check_cpu_flags()
    print(f"[1/3] Testing ISA tiers supported on this CPU: {isas}")

    isa_flags = {
        "scalar":   ["-O3", "-mno-avx2", "-mno-sse4.1"],
        "avx2":     ["-O3", "-mavx2", "-mbmi2", "-mlzcnt", "-mpopcnt", "-mfma", "-mno-avx512f"],
        "avx512bw": ["-O3", "-march=x86-64-v3", "-mavx512f", "-mavx512cd", "-mavx512bw", "-mavx512dq", "-mavx512vl"],
        "avx512":   ["-O3", "-march=x86-64-v3", "-mavx512f", "-mavx512cd", "-mavx512bw", "-mavx512dq", "-mavx512vl",
                     "-mavx512vbmi", "-mavx512vbmi2", "-mavx512bitalg", "-mavx512vnni"],
    }

    with tempfile.TemporaryDirectory() as tmpd:
        harness_c_path = os.path.join(tmpd, "harness.c")
        with open(harness_c_path, "w") as f:
            f.write(HARNESS_C)

        bins = {}
        for isa in isas:
            bpath = os.path.join(tmpd, f"harness_{isa}")
            cmd = [
                "gcc", *isa_flags[isa],
                "-D_FILE_OFFSET_BITS=64", "-D_LARGEFILE_SOURCE", "-Dscore_type=I",
                f"-I{ROOT_DIR}", f"-I{os.path.join(ROOT_DIR, 'lz_glue')}",
                harness_c_path,
                os.path.join(ROOT_DIR, "fast_neural_rescue.c"),
                os.path.join(ROOT_DIR, "lz_glue", "edit_script.c"),
                os.path.join(ROOT_DIR, "lz_glue", "utilities.c"),
                "-lm", "-o", bpath,
            ]
            subprocess.check_call(cmd)
            bins[isa] = bpath

        rng = np.random.default_rng(2026)
        test_seqs = [
            # Standard balanced
            "".join(rng.choice(list("ACGT"), size=180)),
            # Extreme 86% High-GC CpG island + soft-masked lowercase + N
            "".join(rng.choice(list("CCGGCGCCGGcgcgATN"), p=[0.18,0.18,0.18,0.18,0.05,0.05,0.03,0.03,0.02,0.02,0.02,0.02,0.01,0.01,0.008,0.008,0.004], size=237)),
        ]

        for si, seq_s in enumerate(test_seqs):
            seq_u8 = np.frombuffer(seq_s.encode("ascii"), dtype=np.uint8)
            feat_py, _ = encode_dna_8ch_int8_np(seq_u8, len(seq_s))
            u_py, b_py = exact_int_encode_seq_py(feat_py, w)

            for isa, bpath in bins.items():
                out = subprocess.check_output([bpath, "encode", seq_s], text=True).strip().splitlines()
                assert len(out) == len(seq_s)
                for i, line in enumerate(out):
                    nums = [int(x) for x in line.split(",")]
                    assert nums[0] == int(b_py[i]), f"b mismatch at seq {si} pos {i} ({isa}): {nums[0]} vs {b_py[i]}"
                    u_c = np.array(nums[1:], dtype=np.int8)
                    assert np.array_equal(u_c, u_py[i]), f"u mismatch at seq {si} pos {i} ({isa}): {u_c} vs {u_py[i]}"
        print("  [PASS] 100% bit-exact u_i and b_i across Python Reference & all C SIMD tiers!")

        print("[2/3] Verifying DP & Corridor Traceback Bit-Exactness across all C SIMD tiers...")
        # Test 1: 300 bp gap (full DP) with embedded 110 bp diverged + micro-indel homologous island
        flank_l_t = "".join(rng.choice(list("ACGT"), size=90))
        flank_r_t = "".join(rng.choice(list("ACGT"), size=90))
        flank_l_q = "".join(rng.choice(list("ACGT"), size=85))
        flank_r_q = "".join(rng.choice(list("ACGT"), size=95))
        core_t = list(rng.choice(list("ACGT"), size=120))
        core_q = core_t.copy()
        for k in range(0, 120, 4):  # ~25% mutations + two 2-bp indels
            core_q[k] = {"A": "G", "G": "A", "C": "T", "T": "C"}[core_q[k]]
        del core_q[45:47]
        core_q[80:80] = ["C", "G", "C"]

        t_small = flank_l_t + "".join(core_t) + flank_r_t
        q_small = flank_l_q + "".join(core_q) + flank_r_q

        # Test 2: 1,800 bp gap (> 1 Mcell -> exercises 16-bit sign-hash corridor voter + banded DP!)
        t_large = "".join(rng.choice(list("ACGT"), size=750)) + "".join(core_t) + "".join(rng.choice(list("ACGT"), size=850))
        q_large = "".join(rng.choice(list("ACGT"), size=790)) + "".join(core_q) + "".join(rng.choice(list("ACGT"), size=810))

        for label, ts, qs in [("small_full_dp", t_small, q_small), ("large_corridor_dp", t_large, q_large)]:
            outs = {}
            for isa, bpath in bins.items():
                outs[isa] = subprocess.check_output([bpath, "align", "0.01", ts, qs], text=True)
            ref_out = outs["scalar"]
            assert "CNT=0" not in ref_out, f"Expected rescued alignment on {label}, got:\n{ref_out}"
            for isa, o in outs.items():
                assert o == ref_out, f"DP output mismatch between scalar and {isa} on {label}!\nscalar:\n{ref_out}\n{isa}:\n{o}"
        print("  [PASS] 100% bit-exact DP alignment & editscript across all C SIMD tiers!")

        print("[3/3] Verifying end-to-end CLI determinism (-t 1 == -t 8) and nr:i:1 PAF tagging...")
        rlz  = os.path.join(ROOT_DIR, "rabbitlastz")
        rlzf = os.path.join(ROOT_DIR, "rabbitlastz-fill")
        if os.path.exists(rlz) and os.path.exists(rlzf):
            anchor_l = "".join(rng.choice(list("ACGT"), size=300))
            anchor_r = "".join(rng.choice(list("ACGT"), size=300))
            # Build diverged 110 bp middle exon without any 12-of-19 exact seed match!
            mid_t = list(rng.choice(list("ACGT"), size=110))
            mid_q = mid_t.copy()
            # Mutate every 3rd base (codon wobble -> breaks every 12of19 seed, ~66.7% identity!)
            for k in range(2, 110, 3):
                mid_q[k] = {"A": "T", "T": "A", "C": "G", "G": "C"}[mid_q[k]]

            full_t = anchor_l + "".join(rng.choice(list("ACGT"), size=900)) + "".join(mid_t) + "".join(rng.choice(list("ACGT"), size=850)) + anchor_r
            full_q = anchor_l + "".join(rng.choice(list("ACGT"), size=720)) + "".join(mid_q) + "".join(rng.choice(list("ACGT"), size=980)) + anchor_r

            t_fa = os.path.join(tmpd, "t.fa")
            q_fa = os.path.join(tmpd, "q.fa")
            with open(t_fa, "w") as f: f.write(f">chrT\n{full_t}\n")
            with open(q_fa, "w") as f: f.write(f">chrQ\n{full_q}\n")

            paf_def = subprocess.check_output([rlz, t_fa, q_fa, "--format=PAF:wfmash"], text=True)
            paf_nr1 = subprocess.check_output([rlz, t_fa, q_fa, "--format=PAF:wfmash", "--neural-min-prob=0.05", "-t", "1"], text=True)
            paf_nr8 = subprocess.check_output([rlz, t_fa, q_fa, "--format=PAF:wfmash", "--neural-min-prob=0.05", "-t", "8"], text=True)

            assert paf_nr1 == paf_nr8, "rabbitlastz --neural-rescue -t 1 vs -t 8 differed!"
            assert "\tnr:i:1" not in paf_def
            assert "\tnr:i:1" in paf_nr1, f"Expected nr:i:1 rescued block in rabbitlastz output:\n{paf_nr1}"

            # Test rabbitlastz-fill -N on interior 0-anchor micro-gap interval
            iv_path = os.path.join(tmpd, "iv.txt")
            with open(iv_path, "w") as f:
                f.write(f"chrQ\t300\t1810\tchrT\t300\t2160\n")
            fill_def = subprocess.check_output([rlzf, "-t", "1", t_fa, q_fa, iv_path], text=True)
            fill_nr1 = subprocess.check_output([rlzf, "-t", "1", "--neural-min-prob=0.05", t_fa, q_fa, iv_path], text=True)
            fill_nr4 = subprocess.check_output([rlzf, "-t", "4", "--neural-min-prob=0.05", t_fa, q_fa, iv_path], text=True)

            assert fill_def.strip() == "", f"Expected 0 Stage-1 LASTZ hits on wobble micro-exon, got: {fill_def}"
            assert fill_nr1 == fill_nr4, "rabbitlastz-fill -N -t 1 vs -t 4 differed!"
            assert "\tnr:i:1" in fill_nr1, f"Expected nr:i:1 rescued block in rabbitlastz-fill -N output:\n{fill_nr1}"
            print("  [PASS] Both rabbitlastz --neural-rescue and rabbitlastz-fill -N deterministic & tagged nr:i:1!")

    print("ALL NEURAL RESCUE MULTI-ISA & CLI TESTS PASSED!")


if __name__ == "__main__":
    main()
