"""Single authoritative ownership-partition computation shared by intake and verification.

One pure pipeline: inputs (spec rows or receipt rows) -> validated leaf-group
specs -> split_from_psd replay -> member decomposition -> digests. The intake
(psd_zero_canvas / canvas_merge_intake) and the acceptance verifier
(canvas_ownership) call the SAME functions here instead of maintaining two
parallel copies of the partitioning rules. New input shapes must extend this
module exactly once; verification then re-runs the identical computation and
compares digests.

Byte-compatibility contract: the helpers extracted here preserve the exact
historical semantics of both call sites — verification keeps its fail-closed
leaf validation and ordering proofs, intake keeps its loader diagnostics.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def partition_digest(specs) -> str:
    """Canonical digest of a validated leaf-group spec list.

    Both sides must agree byte-for-byte on WHAT is being partitioned before
    any pixel work happens; the digest captures exactly that."""
    rows = []
    for spec in specs:
        rows.append({'id': spec.id, 'psd_indices': [int(i) for i in spec.psd_indices],
                     'draw_order': int(spec.draw_order)})
    blob = json.dumps(rows, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(blob).hexdigest()


def member_digest(members: Dict[str, np.ndarray]) -> str:
    """Digest of the decomposed member textures, ordered by member name."""
    acc = hashlib.sha256()
    for name in sorted(members):
        acc.update(name.encode())
        acc.update(np.ascontiguousarray(members[name]).tobytes())
    return acc.hexdigest()


@dataclass
class PartitionSpecRow:
    """One validated leaf-group spec row: identity + leaf membership + order."""
    id: str
    psd_indices: Tuple[int, ...]
    draw_order: int
    members: Tuple[str, ...] = ()


def validate_leaf_group(rows: Sequence[dict], layers, *, used: set, parent_indices=(),
                        leaf_path_of=None) -> List[dict]:
    """The single leaf-group validation both intake and verification run —
    byte-compatible with the historical _replay_psd_partition inline rules.

    rows: [{name, drawOrder, psd_indices, psd_paths}] in any order.
    Returns group dicts in draw order: {spec_id, psd_indices, draw_order, member_names}.
    Enforces, exactly as the historical verifier did:
      - every member of one leaf group declares identical index/path sets;
      - indices are disjoint across groups, sorted, in range, and disjoint
        from the parent's indices;
      - referenced PSD leaves exist, are not groups, are effectively visible,
        and their layer paths match the declaration.
    """
    from .psd_layer_split import _is_effectively_visible, _layer_path

    if leaf_path_of is None:
        leaf_path_of = _layer_path
    index_seen: Dict[int, tuple] = {}
    members = []
    ordered = sorted(rows, key=lambda row: row['drawOrder'])
    for row in ordered:
        indices = row['psd_indices']
        key = tuple(indices) if isinstance(indices, list) else indices
        members.append((row, key))
    groups = []
    for order_pos, (row, key) in enumerate(members):
        if key is not None:
            for index in key:
                if index in index_seen and index_seen[index] != key:
                    raise ValueError('PSD partition requires disjoint, ordered leaf indices')
                index_seen.setdefault(index, key)
        if key is None or order_pos == 0 or members[order_pos - 1][1] != key \
                or members[order_pos - 1][0]['drawOrder'] != row['drawOrder'] - 1:
            groups.append({'key': key, 'rows': []})
        groups[-1]['rows'].append(row)
    parent_set = set(parent_indices)
    used_ids = {r['name'] for r in rows}
    out = []
    for group in groups:
        rows_in_group = group['rows']
        first = rows_in_group[0]
        indices = first['psd_indices']
        paths = first.get('psd_paths')
        for row in rows_in_group:
            if row.get('psd_indices') != indices or row.get('psd_paths') != paths:
                raise ValueError('PSD leaf split members must declare identical leaf indices')
        if (not isinstance(indices, list) or not isinstance(paths, list)
                or not indices or len(indices) != len(paths)
                or any(type(i) is not int or not 0 <= i < len(layers) for i in indices)
                or indices != sorted(set(indices)) or parent_set.intersection(indices)
                or used.intersection(indices)):
            raise ValueError('PSD partition requires disjoint, ordered leaf indices')
        for index, path in zip(indices, paths):
            layer = layers[index]
            if layer.is_group() or not _is_effectively_visible(layer) or leaf_path_of(layer) != path:
                raise ValueError('PSD partition leaf path or visibility does not match')
        used.update(indices)
        member_names = [r['name'] for r in rows_in_group]
        if len(rows_in_group) == 1:
            spec_id = rows_in_group[0]['name']
        else:
            spec_id = leaf_group_spec_id(tuple(indices), member_names, used_names=used_ids)
            used_ids.add(spec_id)
        out.append({'spec_id': spec_id, 'psd_indices': tuple(indices),
                    'draw_order': rows_in_group[0]['drawOrder'], 'member_names': member_names,
                    'rows': rows_in_group})
    return out


def leaf_group_spec_id(indices_key, member_names, *, used_names) -> str:
    """Short, collision-free internal id for a leaf-split group spec — the
    identical algorithm the historical verifier used, now shared."""
    digest = hashlib.sha256(
        ('|'.join(str(i) for i in indices_key) + '#' + '|'.join(member_names)).encode()
    ).hexdigest()[:12]
    candidate = 'psd_grp_' + digest
    serial = 0
    used = set(used_names)
    while candidate in used:
        serial += 1
        candidate = 'psd_grp_' + digest + '_' + str(serial)
    return candidate


def prove_artist_order(specs, *, parent_indices=()) -> None:
    """Ascending-order proof shared by both sides: every non-parent piece must
    retain strictly ascending leaf order; multi-leaf composite parents (1.A)
    span leaf indices that legitimately interleave with painter fx leaves, so
    the proof is evaluated on the partition with the parent's span removed."""
    specs = sorted(specs, key=lambda spec: spec.draw_order)
    indices = [i for spec in specs for i in spec.psd_indices]
    unique_runs = [value for pos, value in enumerate(indices) if pos == 0 or value != indices[pos - 1]]
    if parent_indices:
        parent_set = set(parent_indices)
        order_indices = [value for value in unique_runs if value not in parent_set]
    else:
        order_indices = unique_runs
    if len(order_indices) != len(set(order_indices)) or order_indices != sorted(order_indices):
        raise ValueError('PSD partition pieces must retain the artist layer order')


def alpha_over_rgba(top, bottom):
    """The single correct premultiplied alpha-over composite for partial-alpha
    straight-alpha inputs. PIL's alpha_composite assumes opaque inputs and
    corrupts coverage wherever translucent layers stack; every ownership
    composite on either side replays THIS math. Byte-exact across all three
    historical copies (intake / verifier / merge solve)."""
    t = np.asarray(top).astype(np.float64)
    b = np.asarray(bottom).astype(np.float64)
    ta = t[..., 3:4] / 255.0
    ba = b[..., 3:4] / 255.0
    out_a = ta + ba * (1.0 - ta)
    safe = np.where(out_a > 1e-9, out_a, 1.0)
    out = np.zeros_like(t)
    out[..., :3] = (t[..., :3] * ta + b[..., :3] * ba * (1.0 - ta)) / safe
    out[..., 3:4] = out_a * 255.0
    return np.rint(out).astype(np.uint8)


def groups_digest(groups) -> str:
    """Canonical digest over validated leaf groups: the partition-structure
    fingerprint — which leaf indices group together, decomposed into which
    members, in which member order. Draw orders are deliberately excluded:
    the receipt renumbers rows densely after emission, so absolute positions
    are an emission artifact, while z-order correctness is proven separately
    by the ascending artist-order proof both sides run. Intake computes the
    digest from validated spec rows, verification recomputes it from validated
    receipt rows — agreement proves both sides partitioned the same leaf
    inputs the same way."""
    rows = []
    for group in sorted(groups, key=lambda g: g['spec_id']):
        rows.append({'spec_id': group['spec_id'],
                     'psd_indices': [int(i) for i in group['psd_indices']],
                     'members': list(group.get('member_names') or [])})
    blob = json.dumps(rows, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(blob).hexdigest()




def expand_member_rows(spec_parts) -> list:
    """Expand a spec's parts into the per-member receipt rows they emit at
    intake. Anatomy/islands parts decompose into one row per member with
    consecutive draw orders — the intake's member emission order is the spec's
    member iteration order for anatomy dicts and the declared members list
    order for islands, and both are canonicalized into identical draw orders
    by the dense renumbering. The resulting rows are exactly what the verifier
    observes after renumbering whenever spec draw orders form a contiguous
    non-negative run (the canonical authoring style); intake emits no digest
    otherwise. Shared so intake and verification expand members identically."""
    rows = []
    for entry in sorted(spec_parts, key=lambda p: p['draw_order']):
        if entry.get('anatomy') is not None:
            members = list(entry['anatomy']['members'])
        elif entry.get('islands') is not None:
            members = list(entry['islands']['members'])
        else:
            members = [entry['id']]
        base = entry['draw_order']
        for offset, member in enumerate(members):
            rows.append({'name': member, 'drawOrder': base + offset,
                         'psd_indices': list(entry['psd_indices']),
                         'psd_paths': list(entry.get('psd_paths') or [])})
    return rows


def groups_to_digest_rows(validated_groups) -> list:
    """Convert validated leaf groups into the canonical digest rows, mapping
    multi-member groups to the intake's part-id identity: single-member
    groups keep their member name; multi-member groups adopt the first
    member's name as the part id the intake split under. Shared by the intake
    digest computation and the verifier's digest recomputation so both sides
    agree on one canonical conversion."""
    rows = []
    for vg in validated_groups:
        multi = len(vg['member_names']) > 1
        spec_id = vg['member_names'][0] if multi else vg['spec_id']
        rows.append({'spec_id': spec_id, 'psd_indices': vg['psd_indices'],
                     'draw_order': vg['draw_order'],
                     'member_names': list(vg['member_names'])})
    return rows
