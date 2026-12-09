#!/usr/bin/env python3
"""RabbitLastz automated correctness and regression test suite (`make test`).

Verifies:
1. Exact byte-for-byte SHA-256 parity against upstream LASTZ 1.04.60 (commit 4a9267f)
   on synthetic boundary and regression cases across thread counts (-t 1, 2, 4, 8):
   - `--allocate:traceback=256K` cap enforcement across multithreaded workers
   - Negative gap-open penalties (`--gap=-90,100` and `--gap=-10,21`)
   - Positive gap-open control (`--gap=90,100`)
2. Multi-thread determinism (`-t 1` vs `-t 2, 4, 8`, plus optional `LASTZ_REF` oracle)
   across standard fast paths, `--self` (single-contig, `[multiple]`, `14of22`,
   `--nogapped`, compressed `.fa.gz`), 16-bit/32-bit scoring boundaries (`--gap=0,30`,
   `--gap=400,0`, `--gap=9700,300`, `--gap=9701,301`, `--noytrim`), and `--allocate:traceback`
   under `[multiple]` and `--self`.
3. `rabbitlastz-fill` multi-interval whole-genome gap-filling determinism (`-t 1` vs
   `-t 4, 8` sorted PAF SHA-256 identity and `-p` backbone PAF prepending).
4. Optional cross-ISA build sweep (`TEST_ALL_ISAS=1 make test` builds and tests
   `ISA=scalar`, `ISA=avx2`, and `ISA=native`).
"""

import gzip
import hashlib
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(__file__).resolve().parent / "data"

# Expected byte-exact SHA-256 digests from upstream LASTZ 1.04.60 (commit 4a9267f)
FIXED_SHA256_CASES = [
    (
        "traceback-256K",
        DATA_DIR / "traceback" / "A.fa",
        DATA_DIR / "traceback" / "B.fa",
        ["--format=paf:wfmash", "--allocate:traceback=256K"],
        2,
        "e4a466656e346263801458d8f98e1cb8c55ade60348e2ebb3b244119139a39fc",
    ),
    (
        "gap-open-neg90",
        DATA_DIR / "gap-open" / "A.fa",
        DATA_DIR / "gap-open" / "B.fa",
        ["--format=paf:wfmash", "--gap=-90,100", "--ydrop=500", "--strand=plus", "--hspthresh=2100", "--noentropy"],
        1,
        "55cbd91c5831cae5742f3a196dc4a8b4122d34693c9995aa9737d32a468abf78",
    ),
    (
        "gap-positive-control",
        DATA_DIR / "gap-positive-control" / "A.fa",
        DATA_DIR / "gap-positive-control" / "B.fa",
        ["--format=paf:wfmash", "--gap=90,100", "--ydrop=500", "--strand=plus", "--hspthresh=2100", "--noentropy"],
        1,
        "cc96db652fdf688c5aecbfcecd8882cfe9eeaa0caeded4afc547b13d9a84222d",
    ),
    (
        "gap-open-defaults-neg10",
        DATA_DIR / "gap-open-defaults" / "A.fa",
        DATA_DIR / "gap-open-defaults" / "B.fa",
        ["--format=paf:wfmash", "--gap=-10,21"],
        2,
        "6fd1a05eed1ec0c767a8544749b9b894b79d3ca23139238b6c24d0d74ea448d6",
    ),
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def run_cmd(cmd):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode != 0:
        raise AssertionError(
            f"Command failed (exit {p.returncode}): {' '.join(map(str, cmd))}\n"
            f"stderr:\n{p.stderr.decode(errors='replace')}"
        )
    return p.stdout


def mutate_seq(rng: random.Random, seq: str, sub_rate: float = 0.05, indel_rate: float = 0.008) -> str:
    bases = "ACGT"
    out = []
    i = 0
    n = len(seq)
    while i < n:
        r = rng.random()
        if r < indel_rate:
            if rng.random() < 0.5:
                i += rng.randint(1, 6)
                continue
            else:
                for _ in range(rng.randint(1, 6)):
                    out.append(rng.choice(bases))
        ch = seq[i]
        if rng.random() < sub_rate:
            ch = rng.choice([b for b in bases if b != ch.upper()])
        out.append(ch)
        i += 1
    return "".join(out)


def revcomp(seq: str) -> str:
    tr = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")
    return seq.translate(tr)[::-1]


def write_fa(path: Path, records):
    with open(path, "w") as f:
        for name, seq in records:
            f.write(f">{name}\n")
            for i in range(0, len(seq), 80):
                f.write(seq[i : i + 80] + "\n")


def build_synthetic_inputs(tmp: Path):
    rng = random.Random(20261201)
    bases = "ACGT"

    def rand_dna(length: int, mask_prob: float = 0.12) -> str:
        arr = []
        in_mask = False
        for _ in range(length):
            if rng.random() < 0.02:
                in_mask = not in_mask
            b = rng.choice(bases)
            arr.append(b.lower() if (in_mask and mask_prob > 0) else b)
        return "".join(arr)

    c1 = rand_dna(18_000)
    # Plant duplicated forward + inverted segments inside c1 for rich --self hits
    c1 = c1[:4000] + mutate_seq(rng, c1[1000:3500], 0.04) + c1[6500:12000] + revcomp(mutate_seq(rng, c1[2000:4200], 0.05)) + c1[14200:]
    c2 = rand_dna(14_000)
    c2 = c2[:5000] + mutate_seq(rng, c1[5000:8000], 0.05) + c2[8000:]

    q1 = mutate_seq(rng, c1[:9000], 0.06) + revcomp(mutate_seq(rng, c2[3000:9000], 0.05))
    q2 = mutate_seq(rng, c2[:7000], 0.05)

    single_t = tmp / "single_t.fa"
    single_q = tmp / "single_q.fa"
    multi_t = tmp / "multi_t.fa"
    multi_q = tmp / "multi_q.fa"
    single_t_gz = tmp / "single_t.fa.gz"

    write_fa(single_t, [("chr1", c1)])
    write_fa(single_q, [("qry1", q1)])
    write_fa(multi_t, [("ctg1", c1), ("ctg2", c2)])
    write_fa(multi_q, [("qry1", q1), ("qry2", q2)])
    with open(single_t, "rb") as src, gzip.open(single_t_gz, "wb") as dst:
        dst.write(src.read())

    # Gap-filling intervals & synthetic backbone PAF
    intervals = tmp / "intervals.txt"
    with open(intervals, "w") as f:
        f.write(f"qry1 0 {len(q1)} ctg1 0 {len(c1)}\n")
        f.write(f"qry1 0 {len(q1)} ctg2 0 {len(c2)}\n")
        f.write(f"qry2 0 {len(q2)} ctg2 0 {len(c2)}\n")
    backbone = tmp / "backbone.paf"
    with open(backbone, "w") as f:
        f.write("qry1\t15000\t100\t900\t+\tctg1\t18000\t100\t900\t800\t800\t60\tAS:i:72000\tcg:Z:800=\n")

    return {
        "single_t": single_t,
        "single_q": single_q,
        "multi_t": multi_t,
        "multi_q": multi_q,
        "single_t_gz": single_t_gz,
        "intervals": intervals,
        "backbone": backbone,
    }


def run_suite_for_binaries(rlz_bin: Path, rlz_fill: Path, label: str, lastz_ref: str = ""):
    checks = 0
    print(f"=== Running RabbitLastz regression suite [{label}] ===")

    # 1. Fixed SHA-256 upstream parity checks (across -t 1, 2, 4, 8)
    for name, a_fa, b_fa, extra_args, exp_lines, exp_sha in FIXED_SHA256_CASES:
        for th in (1, 2, 4, 8):
            out = run_cmd([str(rlz_bin), str(a_fa), str(b_fa), *extra_args, "-t", str(th)])
            got_sha = sha256_bytes(out)
            got_lines = out.count(b"\n")
            if got_sha != exp_sha or got_lines != exp_lines:
                raise AssertionError(
                    f"[{label}] Fixed SHA-256 mismatch on {name} (-t {th}): "
                    f"expected {exp_sha} ({exp_lines} lines), got {got_sha} ({got_lines} lines)"
                )
            checks += 1
        print(f"  [PASS] {name}: -t 1,2,4,8 match upstream SHA-256 ({exp_sha[:12]}...)")

    # 2. Multi-thread & boundary-condition determinism checks
    with tempfile.TemporaryDirectory(prefix="rlz_reg_") as td:
        tmp = Path(td)
        inp = build_synthetic_inputs(tmp)
        mt_cases = [
            ("pairwise-default-paf", [str(inp["single_t"]), str(inp["single_q"]), "--format=paf:wfmash"]),
            ("pairwise-14of22-maf", [str(inp["single_t"]), str(inp["single_q"]), "--seed=14of22", "--format=maf"]),
            ("multiple-iupac-paf", [f"{inp['multi_t']}[multiple]", str(inp["multi_q"]), "--ambiguous=iupac", "--ambiguous=n", "--format=paf:wfmash"]),
            ("multiple-tb-150K", [f"{inp['multi_t']}[multiple]", str(inp["multi_q"]), "--allocate:traceback=150K", "--format=paf:wfmash"]),
            ("gap-zero-open", [str(inp["single_t"]), str(inp["single_q"]), "--gap=0,30", "--format=paf:wfmash"]),
            ("gap-zero-extend", [str(inp["single_t"]), str(inp["single_q"]), "--gap=400,0", "--ydrop=2000", "--format=paf:wfmash"]),
            ("gap-16bit-upper", [str(inp["single_t"]), str(inp["single_q"]), "--gap=9700,300", "--ydrop=14000", "--format=paf:wfmash"]),
            ("gap-32bit-fallback", [str(inp["single_t"]), str(inp["single_q"]), "--gap=9701,301", "--ydrop=15000", "--format=paf:wfmash"]),
            ("noytrim-fallback", [str(inp["single_t"]), str(inp["single_q"]), "--noytrim", "--format=paf:wfmash"]),
            ("self-single-paf", [str(inp["single_t"]), "--self", "--format=paf:wfmash"]),
            ("self-single-gz-14of22", [str(inp["single_t_gz"]), "--self", "--seed=14of22", "--format=paf:wfmash"]),
            ("self-single-nogapped", [str(inp["single_t"]), "--self", "--nogapped", "--format=paf:wfmash"]),
            ("self-multiple-maf", [f"{inp['multi_t']}[multiple]", "--self", "--format=maf"]),
            ("self-tb-150K", [str(inp["single_t"]), "--self", "--allocate:traceback=150K", "--format=paf:wfmash"]),
        ]

        for cname, args in mt_cases:
            out_t1 = run_cmd([str(rlz_bin), *args, "-t", "1"])
            assert len(out_t1) > 0, f"[{label}] Empty output on {cname}"
            if lastz_ref and not any(x.endswith(".gz") for x in args):
                out_ref = run_cmd([lastz_ref, *args])
                if out_ref != out_t1:
                    raise AssertionError(f"[{label}] {cname} (-t 1) differs from LASTZ_REF={lastz_ref}")
                checks += 1
            for th in (2, 4, 8):
                out_mt = run_cmd([str(rlz_bin), *args, "-t", str(th)])
                if out_mt != out_t1:
                    raise AssertionError(f"[{label}] Multi-thread non-determinism on {cname} (-t 1 vs -t {th})")
                checks += 1
        print(f"  [PASS] {len(mt_cases)} fast-path, fallback, and --self cases identical across -t 1,2,4,8")

        # 3. rabbitlastz-fill determinism & -p backbone merge
        paf_1 = tmp / "fill_1.paf"
        run_cmd([str(rlz_fill), "-t", "1", "-p", str(inp["backbone"]), "-o", str(paf_1), str(inp["multi_t"]), str(inp["multi_q"]), str(inp["intervals"])])
        lines_1 = sorted(paf_1.read_bytes().splitlines())
        assert len(lines_1) >= 2, f"[{label}] rabbitlastz-fill produced too few records"
        for th in (2, 4, 8):
            paf_mt = tmp / f"fill_{th}.paf"
            run_cmd([str(rlz_fill), "-t", str(th), "-p", str(inp["backbone"]), "-o", str(paf_mt), str(inp["multi_t"]), str(inp["multi_q"]), str(inp["intervals"])])
            lines_mt = sorted(paf_mt.read_bytes().splitlines())
            if lines_mt != lines_1:
                raise AssertionError(f"[{label}] rabbitlastz-fill sorted PAF mismatch (-t 1 vs -t {th})")
            checks += 1
        print("  [PASS] rabbitlastz-fill multi-interval + backbone merge (-p) deterministic across -t 1,2,4,8")

        # 4. In-memory Red repeat soft-masking (--red-mask / -R) determinism across -t 1,2,4,8
        raw_t = tmp / "raw_upper_t.fa"
        raw_q = tmp / "raw_upper_q.fa"
        rep_unit = ("CCCAT" * 120) + ("ACGTACGTAGCTAGCTAGCTGATCGATCGT" * 20)
        u_t = [ln if ln.startswith(">") else ln.upper() for ln in inp["multi_t"].read_text().splitlines()]
        u_q = [ln if ln.startswith(">") else ln.upper() for ln in inp["multi_q"].read_text().splitlines()]
        # Inject unmasked high-copy satellite blocks to exercise Sketch + Red HMM
        raw_t.write_text("\n".join(u_t) + "\n" + (rep_unit * 8) + "\n")
        raw_q.write_text("\n".join(u_q) + "\n" + (rep_unit * 8) + "\n")

        red_cli_1 = run_cmd([str(rlz_bin), "--red-mask", f"{raw_t}[multiple]", f"{raw_q}[multiple]", "--format=paf:wfmash", "-t", "1"])
        assert len(red_cli_1) > 0, f"[{label}] Empty output on --red-mask"
        for th in (2, 4, 8):
            red_cli_mt = run_cmd([str(rlz_bin), "--red-mask", f"{raw_t}[multiple]", f"{raw_q}[multiple]", "--format=paf:wfmash", "-t", str(th)])
            if red_cli_mt != red_cli_1:
                raise AssertionError(f"[{label}] --red-mask multi-thread mismatch (-t 1 vs -t {th})")
            checks += 1

        paf_r1 = tmp / "fill_red_1.paf"
        run_cmd([str(rlz_fill), "-R", "-t", "1", "-p", str(inp["backbone"]), "-o", str(paf_r1), str(raw_t), str(raw_q), str(inp["intervals"])])
        rlines_1 = sorted(paf_r1.read_bytes().splitlines())
        for th in (2, 4, 8):
            paf_rmt = tmp / f"fill_red_{th}.paf"
            run_cmd([str(rlz_fill), "-R", "-t", str(th), "-p", str(inp["backbone"]), "-o", str(paf_rmt), str(raw_t), str(raw_q), str(inp["intervals"])])
            if sorted(paf_rmt.read_bytes().splitlines()) != rlines_1:
                raise AssertionError(f"[{label}] rabbitlastz-fill -R sorted PAF mismatch (-t 1 vs -t {th})")
            checks += 1
        print("  [PASS] in-memory Red soft-masking (--red-mask & fill -R) deterministic across -t 1,2,4,8")

    return checks


def main():
    lastz_ref = os.environ.get("LASTZ_REF", "")
    total_checks = 0

    if os.environ.get("TEST_ALL_ISAS", "0") == "1":
        cc = os.environ.get("CC", "")
        with tempfile.TemporaryDirectory(prefix="rlz_isa_build_") as bd:
            bdir = Path(bd)
            for isa in ("scalar", "avx2", "native"):
                wdir = bdir / isa
                shutil.copytree(ROOT, wdir, ignore=shutil.ignore_patterns(".git", "*.o", "dropin", "rabbitlastz", "rabbitlastz-fill", "bench_1core"))
                make_cmd = ["make", "-C", str(wdir), f"ISA={isa}", "-j", str(os.cpu_count() or 4), "rabbitlastz", "rabbitlastz-fill"]
                if cc:
                    make_cmd.insert(3, f"CC={cc}")
                run_cmd(make_cmd)
                total_checks += run_suite_for_binaries(wdir / "rabbitlastz", wdir / "rabbitlastz-fill", f"ISA={isa}", lastz_ref)
    else:
        rlz_bin = Path(os.environ.get("RABBITLASTZ_BIN", str(ROOT / "rabbitlastz")))
        rlz_fill = Path(os.environ.get("RABBITLASTZ_FILL_BIN", str(ROOT / "rabbitlastz-fill")))
        total_checks += run_suite_for_binaries(rlz_bin, rlz_fill, "current-build", lastz_ref)

    print(f"ALL {total_checks} REGRESSION CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
