#!/usr/bin/env python3
"""Compare all HAL genomes and their encoded alignment segment arrays."""
import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

import h5py


def native(hal, *options):
    return subprocess.check_output(['halStats', *options, str(hal)])


def summarize(hal):
    genomes = native(hal, '--genomes').decode().split()
    report = {'tree': native(hal, '--tree').decode().strip(), 'genomes': {}}
    with h5py.File(hal) as db:
        for genome in genomes:
            # Query names through HAL itself; some HDF5 releases refuse to open
            # the old fixed-width HAL string datatype when presented via h5py.
            data = {'sequence_names_and_spans': hashlib.sha256(
                native(hal, '--bedSequences', genome)).hexdigest()}
            for key in ('DNA_ARRAY', 'TOP_ARRAY', 'BOTTOM_ARRAY', 'SEQIDX_ARRAY'):
                value = db[genome][key]
                digest = hashlib.sha256()
                records = max(1, (8 * 1024 * 1024) // value.dtype.itemsize)
                for start in range(0, len(value), records):
                    digest.update(value[start:start + records].tobytes())
                data[key] = {'shape': value.shape, 'dtype': str(value.dtype), 'sha256': digest.hexdigest()}
            report['genomes'][genome] = data
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    args = parser.parse_args()
    # The two p3 workflows share a controls directory. Register the verified
    # optional filter only inside this verifier's HDF5 library instance.
    plugins = Path(__file__).resolve().parent.parent / 'software/hal-codec/plugins'
    if (plugins / 'libh5zstd.so').is_file():
        h5py.h5pl.prepend(os.fsencode(plugins))
    reference, alternate = summarize(args.baseline), summarize(args.candidate)
    same = reference == alternate
    print(json.dumps({'same_alignment_arrays': same, 'baseline': reference,
                      'candidate': alternate}, indent=2, sort_keys=True))
    return 0 if same else 1


if __name__ == '__main__':
    raise SystemExit(main())
