"""How often each recovery rule stops fitting at a node, and how many nodes join three tissues.

Backs three recovery-paper numbers: the share of slots where ``spr_tissue`` uses its one-sided
average, the share where ``harmonic`` falls back to the linear rung or to no fit, and the share
of nodes that belong to three or more tissues. Each is the median over subjects of a per-subject
fraction.

A slot is a (node, tissue) pair, and a node's tissue count is how many slots it has. ``spr_tissue``
replaces the fit with the tissue's volume-weighted average at every slot on the boundary of its
own tissue, which includes every mixed node and the outer surface; that is the rule, not a
rejection. ``harmonic`` has no boundary rule, so each of its fallbacks is a rejected fit.
Nothing here solves a placement: these are properties of the mesh and the recovery operators.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import cupy as cp
import numpy as np

from benchmarks import _fields, _measure, _run
from cunibs.fem import ensure_recovery

if TYPE_CHECKING:
    from cunibs import Subject


def _subject(subject: Subject) -> dict:
    ctx = subject.context
    tissue = ensure_recovery(ctx, "spr_tissue")
    harmonic = ensure_recovery(ctx, "harmonic")
    tags_per_node = np.bincount(cp.asnumpy(tissue.slot_node), minlength=ctx.n_nodes)
    row = {
        "nodes_three_or_more": float(np.mean(tags_per_node > 2)),
        "spr_tissue_average": float(np.mean(cp.asnumpy(tissue.status) == 1)),
        "harmonic_fallback": float(np.mean(cp.asnumpy(harmonic.status) >= 2)),
    }
    subject.free()
    return row


def run(ctx: _run.Context) -> dict:
    subjects = ctx.data.subjects[:2] if ctx.quick else ctx.data.subjects
    per_subject = {}
    for sid in subjects:
        per_subject[sid] = _subject(ctx.data.subject(sid))
        _measure.free_pools()
    return {
        "n_subjects": len(per_subject),
        "cohort": {
            k: _fields.quantiles([row[k] for row in per_subject.values()])
            for k in next(iter(per_subject.values()))
        },
    }
