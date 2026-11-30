#!/usr/bin/env python3
"""Compare block representation, exact anchor coverage and sampled reference-to-target coordinates."""
import argparse
from array import array
from bisect import bisect_left
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import random
import subprocess

import numpy as np


def read_sizes(args):
    if args.sizes:
        text = args.sizes.read_text()
    else:
        text = subprocess.check_output(['halStats', '--chromSizes', args.reference, str(args.reference_hal)], text=True)
    sizes = {}
    for line in text.splitlines():
        src, size = line.rsplit('\t', 1)
        if src in sizes or int(size) < 0:
            raise ValueError('Invalid reference sizes line: ' + line)
        sizes[src] = int(size)
    if not sum(sizes.values()):
        raise ValueError('Empty reference coordinate universe')
    return sizes


def choose_coordinates(sizes, n, seed):
    if n <= 0:
        raise ValueError('Sample size must be positive')
    total = sum(sizes.values())
    ranks = sorted(random.Random(seed).sample(range(total), min(n, total)))
    samples = {}
    offset = previous = 0
    for seq, length in sorted(sizes.items()):
        end = bisect_left(ranks, offset + length, lo=previous)
        samples[seq] = np.asarray(ranks[previous:end], dtype=np.int64) - offset
        previous, offset = end, offset + length
    return samples


def interval_coordinates(path, sizes):
    spans = defaultdict(lambda: array('q'))
    for line in path.read_text().splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        name, start, end, *_ = line.split()
        start, end = int(start), int(end)
        if name not in sizes or not 0 <= start < end <= sizes[name]:
            raise ValueError(f'Invalid reference BED interval: {line}')
        spans[name].extend((start, end))
    if not spans:
        raise ValueError('The coordinate BED is empty')
    chosen = {}
    for name in sizes:
        intervals = merge_intervals(spans.get(name, ()))
        chosen[name] = (np.concatenate([np.arange(lo, hi, dtype=np.int64) for lo, hi in intervals])
                        if intervals else np.empty(0, dtype=np.int64))
    return chosen


def maf_blocks(path):
    with path.open('rb') as raw:
        compressed = raw.read(2) == b'\x1f\x8b'
    opener = gzip.open if compressed else open
    with opener(path, 'rb') as src:
        rows = []
        for line in src:
            if line.startswith((b's ', b's\t')):
                fields = line.split()
                if len(fields) != 7:
                    raise ValueError(f'Invalid s-row in {path}')
                rows.append(fields)
            elif line.strip() == b'a' or line.startswith((b'a ', b'a\t')):
                if rows:
                    yield rows
                rows = []
        if rows:
            yield rows


def metric_dict():
    return Counter(sites_with_any_mapping=0, sites_same_nonempty_map_set=0,
                   sites_changed_map_set=0, sites_only_stock_mapping=0, sites_only_candidate_mapping=0,
                   sites_mapped_in_both_with_different_sets=0, sites_same_set_different_counts=0,
                   links_shared=0, links_only_stock=0, links_only_candidate=0,
                   duplicate_instances_stock=0, duplicate_instances_candidate=0,
                   sites_multiple_distinct_targets_stock=0, sites_multiple_distinct_targets_candidate=0,
                   sites_target_copy_count_changed=0)


def difference(tally, left, right):
    if not (left or right):
        return
    a, b = left.keys(), right.keys()
    tally['sites_with_any_mapping'] += 1
    tally['sites_same_nonempty_map_set'] += a == b
    tally['sites_changed_map_set'] += a != b
    tally['sites_only_stock_mapping'] += bool(a) and not bool(b)
    tally['sites_only_candidate_mapping'] += bool(b) and not bool(a)
    tally['sites_mapped_in_both_with_different_sets'] += bool(a and b and a != b)
    tally['sites_same_set_different_counts'] += a == b and left != right
    tally['sites_multiple_distinct_targets_stock'] += len(a) > 1
    tally['sites_multiple_distinct_targets_candidate'] += len(b) > 1
    tally['sites_target_copy_count_changed'] += len(a) != len(b)
    tally['links_shared'] += len(a & b)
    tally['links_only_stock'] += len(a - b)
    tally['links_only_candidate'] += len(b - a)
    tally['duplicate_instances_stock'] += sum(left.values()) - len(left)
    tally['duplicate_instances_candidate'] += sum(right.values()) - len(right)


def merge_intervals(packed):
    if not packed:
        return []
    coords = np.asarray(packed, dtype=np.int64).reshape(-1, 2)
    starts, ends = coords[np.argsort(coords[:, 0], kind='stable')].T
    prior_max = np.maximum.accumulate(ends)
    new = np.flatnonzero(starts[1:] > prior_max[:-1]) + 1
    return list(zip(starts[np.r_[0, new]].tolist(), prior_max[np.r_[new - 1, len(ends) - 1]].tolist()))


def intersection(left, right):
    i = j = count = 0
    while i < len(left) and j < len(right):
        alo, ahi = left[i]
        blo, bhi = right[j]
        count += max(0, min(ahi, bhi) - max(alo, blo))
        if ahi <= bhi:
            i += 1
        if bhi <= ahi:
            j += 1
    return count


def scan(path, reference, sizes, samples):
    intervals = defaultdict(lambda: array('q'))
    mappings = defaultdict(Counter)
    anchored = set()
    spans = Counter()
    digests = bytearray()
    exact_order = hashlib.sha256()
    intern_src = {}
    target_genomes = set()
    prefix = reference.encode() + b'.'
    for rows in maf_blocks(path):
        anchor = rows[0]
        if not anchor[1].startswith(prefix):
            raise ValueError(f'Unexpected first row {anchor[1]!r}')
        seq = anchor[1][len(prefix):].decode()
        start, length, strand, total = int(anchor[2]), int(anchor[3]), anchor[4], int(anchor[5])
        if sizes.get(seq) != total or strand not in (b'+', b'-') or not 0 <= start <= start + length <= total:
            raise ValueError(f'Incompatible reference coordinates for {seq} in {path}')
        anchor_columns = anchor[6]
        if len(anchor_columns) - anchor_columns.count(b'-') != length:
            raise ValueError('Anchor size differs from its sequence')
        lo = start if strand == b'+' else total - start - length
        hi = lo + length
        if length:
            intervals[seq].extend((lo, hi))
        spans[seq] += length
        canonical = [b' '.join(row) for row in rows]
        exact_order.update(b'\0' + b'\n'.join(canonical) + b'\n')
        block = hashlib.sha256(canonical[0] + b'\n')
        for row in sorted(canonical[1:]):
            block.update(row + b'\n')
        digests.extend(block.digest())
        positions = samples[seq]
        first, last = bisect_left(positions, lo), bisect_left(positions, hi)
        for row in rows[1:]:
            key = row[1]
            if key not in intern_src:
                name = key.decode()
                if '.' not in name:
                    raise ValueError(f'A species-qualified source name is required: {name}')
                intern_src[key] = name
                target_genomes.add(name.split('.', 1)[0])
        if first == last:
            continue
        selected = positions[first:last]
        offset = selected - lo if strand == b'+' else hi - 1 - selected
        anchor_nongap = np.frombuffer(anchor_columns, dtype='u1') != ord('-')
        cols = np.flatnonzero(anchor_nongap)[offset]
        sites = [(seq, int(p)) for p in selected]
        anchored.update(sites)
        for row in rows[1:]:
            src = intern_src[row[1]]
            tstart, tlength, tstrand, ttotal = int(row[2]), int(row[3]), row[4], int(row[5])
            text = row[6]
            if (len(text) != len(anchor_columns) or tstrand not in (b'+', b'-') or
                    not 0 <= tstart <= tstart + tlength <= ttotal or len(text) - text.count(b'-') != tlength):
                raise ValueError(f'Malformed target row for {src}')
            nongap = np.frombuffer(text, dtype='u1') != ord('-')
            relative = '+' if tstrand == strand else '-'
            keep = np.flatnonzero(nongap[cols])
            if len(keep) == 0:
                continue
            oriented = tstart + np.cumsum(nongap)[cols[keep]] - 1
            forward = oriented if tstrand == b'+' else ttotal - 1 - oriented
            for i, pos in zip(keep, forward):
                mappings[sites[i]][(src, int(pos), relative)] += 1
    if not digests:
        raise ValueError(f'Empty MAF: {path}')
    signatures = np.frombuffer(digests, dtype='V32')
    return dict(intervals={seq: merge_intervals(spans_) for seq, spans_ in intervals.items()},
                mappings=mappings, anchored=anchored, spans=spans, species=target_genomes,
                representation={'blocks': len(signatures), 'normalized_ordered_s_rows': exact_order.hexdigest(),
                                'ordered_blocks_sorted_nonref_rows': hashlib.sha256(digests).hexdigest(),
                                'sorted_multiset_of_blocks_and_nonref_rows': hashlib.sha256(np.sort(signatures).tobytes()).hexdigest()})


def summarize(left, right, sizes, samples, limit):
    exact = Counter()
    coverage = {}
    for seq, length in sizes.items():
        a, b = left['intervals'].get(seq, []), right['intervals'].get(seq, [])
        sa, sb = (sum(y - x for x, y in intervals) for intervals in (a, b))
        same = intersection(a, b)
        stats = dict(reference_length=length, covered_both=same, covered_only_stock=sa-same,
                     covered_only_candidate=sb-same, covered_neither=length-sa-sb+same,
                     stock_repeated_anchor_bases=left['spans'][seq]-sa, candidate_repeated_anchor_bases=right['spans'][seq]-sb)
        exact.update(stats)
        coverage[seq] = stats
    overall = metric_dict()
    by_sequence = {seq: metric_dict() for seq in sizes}
    by_species = {sp: metric_dict() for sp in sorted(left['species'] | right['species'])}
    examples = []
    empty = Counter()
    all_sites = sum(map(len, samples.values()))
    for k in left['mappings'].keys() | right['mappings'].keys():
        a, b = left['mappings'].get(k, empty), right['mappings'].get(k, empty)
        difference(overall, a, b)
        difference(by_sequence[k[0]], a, b)
        aa, bb = defaultdict(Counter), defaultdict(Counter)
        for src, dst in ((a, aa), (b, bb)):
            for target, multiplicity in src.items():
                dst[target[0].split('.', 1)[0]][target] = multiplicity
        for sp in aa.keys() | bb.keys():
            difference(by_species[sp], aa[sp], bb[sp])
        if a != b and limit:
            # Keep the lexically earliest examples, independent of hash/randomization and file order.
            if len(examples) < limit or k < examples[-1][0]:
                examples.append((k, a, b))
                examples.sort(key=lambda x: x[0])
                del examples[limit:]
    for t in (overall, *by_species.values()):
        t['sampled_reference_sites'] = all_sites
        t['sites_with_no_mapping_in_either'] = all_sites - t['sites_with_any_mapping']
    for seq, tally in by_sequence.items():
        tally['sampled_reference_sites'] = len(samples[seq])
        tally['sites_with_no_mapping_in_either'] = len(samples[seq]) - tally['sites_with_any_mapping']
    examples = [dict(sequence=k[0], position0=k[1],
                     stock_only_or_excess=[[*t, n] for t, n in sorted((a-b).items())],
                     candidate_only_or_excess=[[*t, n] for t, n in sorted((b-a).items())]) for k, a, b in examples]
    return {'full_reference_coverage': exact, 'full_reference_coverage_per_sequence': coverage,
            'sample_anchor_coverage': {'both': len(left['anchored'] & right['anchored']),
              'only_stock': len(left['anchored'] - right['anchored']), 'only_candidate': len(right['anchored'] - left['anchored']),
              'neither': all_sites - len(left['anchored'] | right['anchored'])},
            'sampled_coordinate_links_all_species': overall, 'sampled_coordinate_links_by_species': by_species,
            'sampled_coordinate_links_by_reference_sequence': by_sequence,
            'examples_of_changed_coordinate_or_multiplicity': examples}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stock', type=Path)
    p.add_argument('candidate', type=Path)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--sizes', type=Path, help='Complete baseline reference, halStats --chromSizes output')
    source.add_argument('--reference-hal', type=Path)
    p.add_argument('--reference', default='galGal6')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--samples', type=int, default=100_000)
    mode.add_argument('--intervals-bed', type=Path, help='Exhaustively compare every base in these reference intervals')
    p.add_argument('--seed', type=int, default=20261127)
    p.add_argument('--examples', type=int, default=12)
    args = p.parse_args()
    sizes = read_sizes(args)
    chosen = (interval_coordinates(args.intervals_bed, sizes) if args.intervals_bed else
              choose_coordinates(sizes, args.samples, args.seed))
    left, right = [scan(path, args.reference, sizes, chosen) for path in (args.stock, args.candidate)]
    selection = hashlib.sha256()
    for seq, positions in sorted(chosen.items()):
        selection.update(seq.encode() + b'\0' + len(positions).to_bytes(8, 'little'))
        selection.update(positions.astype('<i8', copy=False).tobytes())
    report = summarize(left, right, sizes, chosen, args.examples)
    a, b = left['representation'], right['representation']
    if a['normalized_ordered_s_rows'] == b['normalized_ordered_s_rows']:
        relation = 'identical normalized s-rows in block and row order'
    elif a['ordered_blocks_sorted_nonref_rows'] == b['ordered_blocks_sorted_nonref_rows']:
        relation = 'identical normalized s-rows after sorting nonreference rows within blocks'
    elif a['sorted_multiset_of_blocks_and_nonref_rows'] == b['sorted_multiset_of_blocks_and_nonref_rows']:
        relation = 'identical normalized s-rows after sorting nonreference rows and whole blocks'
    else:
        relation = 'block geometry or normalized s-row content differs even after row/block permutations'
    report['s_row_representation_relation'] = relation
    report.update(reference=args.reference, baseline=str(args.stock), candidate=str(args.candidate),
                  sample_seed=None if args.intervals_bed else args.seed, uniform_sample_without_replacement=not bool(args.intervals_bed),
                  exhaustive_intervals_bed=str(args.intervals_bed) if args.intervals_bed else None,
                  sampled_coordinate_sha256=selection.hexdigest(), reference_mapping_is_exhaustive=sum(map(len, chosen.values())) == sum(sizes.values()),
                  s_row_signatures={'stock': left['representation'], 'candidate': right['representation']},
                  definitions='Anchors are the first reference s-row. A link pairs one forward-plus reference coordinate with a target src, forward-plus coordinate and relative orientation. Additional reference-genome rows are target paralogs. Link sets ignore row/block order and duplicate instances; multiplicity differences are reported separately. Reference-gap columns, base characters, non-s annotations and non-reference-only homologies are outside these coordinate links. Coverage is exact over the complete supplied reference.')
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
