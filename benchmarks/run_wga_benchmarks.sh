#!/usr/bin/env bash
# Reproduce whole-genome FastGA + alngap + gap-filling benchmarks (Table 1, Table S3, Table S4)
# including both single-child getrusage RSS and 50 ms simultaneous process-tree VmRSS sampling,
# plus sorted PAF SHA-256 verification against upstream alnfill.
#
# Usage:
#   FASTGA_BIN=FastGA ALNGAP_BIN=alngap ALNFILL_BIN=alnfill RLZ_FILL=./rabbitlastz-fill \
#   ./benchmarks/run_wga_benchmarks.sh /path/to/genomes /path/to/workdir out_wga.tsv

set -euo pipefail

if [[ $# -lt 3 ]]; then
    echo "Usage: $0 <genomes_dir> <workdir> <output.tsv>" >&2
    exit 1
fi

GEN="$(realpath "$1")"
WDIR="$(realpath -m "$2")"
OUT_TSV="$(realpath -m "$3")"

FASTGA_BIN="${FASTGA_BIN:-FastGA}"
ALNGAP_BIN="${ALNGAP_BIN:-alngap}"
ALNFILL_BIN="${ALNFILL_BIN:-alnfill}"
RLZ_FILL="${RLZ_FILL:-$(cd "$(dirname "$0")/.." && pwd)/rabbitlastz-fill}"
CORES="${CORES:-72}"
HT_THREADS="${HT_THREADS:-144}"

mkdir -p "$WDIR"
echo -e "clade\tfastga_s\talngap_s\tintervals\theavy_pct\talnfill_s\talnfill_single_rss_kib\talnfill_tree_rss_gib\trlz_72t_s\trlz_72t_rss_gib\trlz_144t_s\trlz_144t_rss_gib\tsorted_paf_sha256" > "$OUT_TSV"

run_with_tree_rss() {
    local out_json="$1"
    local stdout_file="$2"
    shift 2
    python3 - "$out_json" "$stdout_file" "$@" << 'PY'
import json, os, subprocess, sys, threading, time
out_json, stdout_file = sys.argv[1], sys.argv[2]
cmd = sys.argv[3:]
page_kb = os.sysconf("SC_PAGE_SIZE") // 1024
peak_kb = 0
stop_ev = threading.Event()
with open(stdout_file, "wb") as out_f:
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=out_f, start_new_session=True)
    pgrp = proc.pid
    def mon():
        global peak_kb
        while not stop_ev.is_set():
            cur = 0
            for e in os.scandir("/proc"):
                if e.name.isdigit():
                    try:
                        st = open(f"/proc/{e.name}/stat", "rb").read()
                        rp = st.rfind(b")")
                        if rp > 0 and int(st[rp+2:].split()[2]) == pgrp:
                            cur += int(open(f"/proc/{e.name}/statm", "rb").read().split()[1]) * page_kb
                    except Exception:
                        pass
            if cur > peak_kb:
                peak_kb = cur
            stop_ev.wait(0.05)
    th = threading.Thread(target=mon, daemon=True)
    th.start()
    _, status, rusage = os.wait4(proc.pid, 0)
    t1 = time.perf_counter()
    stop_ev.set()
    th.join()
rc = os.WEXITSTATUS(status) if os.WIFEXITED(status) else -1
if rc != 0:
    sys.exit(rc)
ru_kb = int(rusage.ru_maxrss)
tree_kb = max(peak_kb, ru_kb)
with open(out_json, "w") as f:
    json.dump({"wall_s": round(t1 - t0, 2), "ru_kb": ru_kb, "tree_gib": round(tree_kb / 1048576.0, 2)}, f)
PY
}

run_clade() {
    local clade="$1" ref_src="$2" qry_src="$3"
    local cdir="$WDIR/$clade"
    mkdir -p "$cdir"
    cd "$cdir"

    local ref_ext=".fa"; [[ "$ref_src" == *.gz ]] && ref_ext=".fa.gz"
    local qry_ext=".fa"; [[ "$qry_src" == *.gz ]] && qry_ext=".fa.gz"
    ln -sf "$ref_src" "$cdir/Target${ref_ext}"
    ln -sf "$qry_src" "$cdir/Query${qry_ext}"
    cat "$cdir/Target${ref_ext}" "$cdir/Query${qry_ext}" >/dev/null

    /usr/bin/time -f "%e" -o t_fga "$FASTGA_BIN" -pafx -T32 -P"$cdir" "Query${qry_ext}" "Target${ref_ext}" > Query_Target.paf
    fga_s=$(cat t_fga)

    # Note: -e0 extracts exact inter-anchor gap coordinates without flanking anchor bases
    /usr/bin/time -f "%e" -o t_gap "$ALNGAP_BIN" -t32 -e0 Query_Target.paf > intervals.txt
    gap_s=$(cat t_gap)
    read -r n_iv heavy_pct < <(awk '!/^#/ && NF>=6 {n++; a=($3-$2)*($6-$5); if(a>=64000000) h++} END {printf "%d %.1f\n", n, (n>0?100.0*h/n:0.0)}' intervals.txt)

    run_with_tree_rss up72.json up72.paf "$ALNFILL_BIN" -t "$CORES" "Target${ref_ext}" "Query${qry_ext}" intervals.txt
    read -r up_s up_ru up_tree < <(python3 -c 'import json; d=json.load(open("up72.json")); print(d["wall_s"], d["ru_kb"], d["tree_gib"])')

    run_with_tree_rss rlz72.json /dev/null "$RLZ_FILL" -t "$CORES" -o fast72.paf "Target${ref_ext}" "Query${qry_ext}" intervals.txt
    read -r f72_s _ f72_tree < <(python3 -c 'import json; d=json.load(open("rlz72.json")); print(d["wall_s"], d["ru_kb"], d["tree_gib"])')

    run_with_tree_rss rlz144.json /dev/null "$RLZ_FILL" -t "$HT_THREADS" -o fast144.paf "Target${ref_ext}" "Query${qry_ext}" intervals.txt
    read -r f144_s _ f144_tree < <(python3 -c 'import json; d=json.load(open("rlz144.json")); print(d["wall_s"], d["ru_kb"], d["tree_gib"])')

    # Stage breakdown (Table S4)
    "$RLZ_FILL" -t "$CORES" -P -o /dev/null "Target${ref_ext}" "Query${qry_ext}" intervals.txt 2> stage_profile.log

    sha_up=$(LC_ALL=C sort up72.paf | sha256sum | awk '{print $1}')
    sha_72=$(LC_ALL=C sort fast72.paf | sha256sum | awk '{print $1}')
    sha_144=$(LC_ALL=C sort fast144.paf | sha256sum | awk '{print $1}')
    if [[ "$sha_up" != "$sha_72" || "$sha_up" != "$sha_144" ]]; then
        echo "[FAIL] Sorted PAF SHA-256 mismatch on $clade!" >&2
        exit 1
    fi
    rm -f up72.paf fast72.paf fast144.paf
    echo -e "${clade}\t${fga_s}\t${gap_s}\t${n_iv}\t${heavy_pct}\t${up_s}\t${up_ru}\t${up_tree}\t${f72_s}\t${f72_tree}\t${f144_s}\t${f144_tree}\t${sha_up}" >> "$OUT_TSV"
}

run_clade "Insect" "$GEN/dm6.fa.gz"        "$GEN/dyak_v2.fna.gz"
run_clade "Plant"  "$GEN/sorghum_v3.fna.gz" "$GEN/rice_irgsp1.fna.gz"
run_clade "Bird"   "$GEN/melGal5.fa.gz"     "$GEN/galGal6.fa.gz"
run_clade "Mammal" "$GEN/hg38.fa"           "$GEN/mm39.fa.gz"

# 1,003-interval Bird single-core kernel benchmark (Table S2 row 9)
cd "$WDIR/Bird"
awk 'BEGIN{i=0} /^#/ {print; next} {if (i % 650 == 0) print; i++}' intervals.txt > dev_1k.txt
echo "Generated Bird 1,003-interval subset -> $WDIR/Bird/dev_1k.txt"
