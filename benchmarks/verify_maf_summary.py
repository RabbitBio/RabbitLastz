#!/usr/bin/env python3
"""Verify a reference MAF and hash its ordered alignment records independently of gzip."""
import gzip
import hashlib
import json
import sys
from collections import Counter


def summarize(path):
    raw = hashlib.sha256()
    aligned = hashlib.sha256()
    seq_rows = Counter()
    bases = Counter()
    blocks = 0
    ref_positions = 0
    width = None
    have_ref = False
    with gzip.open(path, 'rb') as src:
        for line in src:
            raw.update(line)
            if line.startswith(b'a ') or line.strip() == b'a':
                if blocks and not have_ref:
                    raise ValueError(f'Missing chicken reference at block {blocks}')
                aligned.update(b'\0')
                blocks += 1
                width = None
                have_ref = False
            elif line.startswith(b's ') or line.startswith(b's\t'):
                tag, contig, start, size, strand, total, seq = line.split()
                n = int(size)
                if n != len(seq) - seq.count(b'-') or strand not in (b'+', b'-'):
                    raise ValueError(f'Invalid MAF sequence row for {contig!r}')
                if int(start) < 0 or int(start) + n > int(total):
                    raise ValueError(f'Invalid MAF coordinates for {contig!r}')
                if width is None:
                    width = len(seq)
                    if contig.split(b'.', 1)[0] != b'galGal6':
                        raise ValueError(f'Unexpected reference at block {blocks}: {contig!r}')
                    have_ref = True
                    ref_positions += n
                elif len(seq) != width:
                    raise ValueError(f'Inconsistent MAF width at block {blocks}')
                species = contig.split(b'.', 1)[0].decode('ascii')
                seq_rows[species] += 1
                bases[species] += n
                aligned.update(b' '.join((tag, contig, start, size, strand, total, seq)) + b'\n')
    if not blocks or not have_ref:
        raise ValueError('Empty MAF or final reference row missing')
    return dict(blocks=blocks, chicken_reference_bases_in_blocks=ref_positions,
                sequence_rows=seq_rows, row_bases_including_duplicates=bases,
                raw_uncompressed_sha256=raw.hexdigest(),
                ordered_alignment_record_sha256=aligned.hexdigest())


if __name__ == '__main__':
    print(json.dumps(summarize(sys.argv[1]), indent=2, sort_keys=True))
