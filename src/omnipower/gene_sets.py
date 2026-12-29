"""Pathways: groups of features that are tested together."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from numbers import Real
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix

from .layers import require
from .pilot import level_error


@dataclass(frozen=True, eq=False)
class GeneSets:
    """Validated sets. Build them with read_gene_sets."""

    names: tuple
    weights: Any            # sets x features: 1 / size for those in the set
    changed: tuple | None   # which sets differ; None: drawn at random
    part: float             # share of the features in a changed set that differ
    notes: tuple
    settled: bool = False   # use the pilot's variances as they are, for the ends of a range

    def members(self, ids):
        """The measured features of each set."""
        return {name: [ids[i] for i in self.weights[k].indices] for k, name in enumerate(self.names)}

    def pick(self, n_changed, rng):
        """For one simulated study: which sets differ, and which features."""
        sets = rng.choice(len(self.names), n_changed, replace=False) if self.changed is None else self.changed
        features = [np.zeros(0, int)]
        for i in sets:
            members = self.weights[i].indices
            features.append(rng.choice(members, max(1, round(self.part * len(members))), replace=False))
        return np.array(sets, int), np.concatenate(features)

    def truth(self, sets, differs):
        """Per set: does nothing in it differ, what share does, and does the user want it found.
        Sets that share changed features with a changed set truly differ too."""
        share = self.weights @ differs.astype(float)
        chosen = np.zeros(len(self.names), bool)
        chosen[sets] = True
        return share == 0, share, chosen

    def scores(self, *tables):
        """Each person's mean z-score over the features of each set; z over everyone in the study."""
        rows = np.concatenate([v.reshape(-1, v.shape[-1]) for v in tables])
        centre, spread = rows.mean(0), rows.std(0, ddof=1)
        spread[np.ptp(rows, axis=0) == 0] = np.inf
        return [(self.weights @ ((v - centre) / spread).reshape(-1, v.shape[-1]).T).T.reshape(*v.shape[:-1], -1)
                for v in tables]

    def doubt(self, layer):
        """How unsure a pilot leaves the spread of the changed sets' scores, see pilot.level_error."""
        weights = self.weights[list(self.changed)] if self.changed else self.weights
        people = (weights @ layer.residuals.T).T
        return level_error(people, np.zeros(len(people), int))


def read_gene_sets(gene_sets, changed_sets, changed_in_set, ids):
    require(isinstance(gene_sets, Mapping), "gene_sets must be a dict of {set name: list of feature IDs}")
    require(gene_sets, "gene_sets is empty")
    index, names, rows, columns, listed = {v: i for i, v in enumerate(ids)}, [], [], [], set()
    for name, members in gene_sets.items():
        require(isinstance(members, Iterable) and not isinstance(members, (str, bytes)),
                f"gene_sets[{name!r}] must be a list of feature IDs")
        members = {str(v) for v in members}
        listed |= members
        measured = sorted(index[v] for v in members if v in index)
        if measured:
            rows += [len(names)] * len(measured)
            columns += measured
            names.append(str(name))
    require(names, "none of the features in gene_sets are in the data; check that both use the same type of "
                   f"ID. The data contains {ids[0]!r}, gene_sets contains {min(listed, default='nothing')!r}")
    require(len(set(names)) == len(names), "names of gene sets must be unique")
    size = np.bincount(rows)
    weights = csr_matrix((1 / size[rows], (rows, columns)), (len(names), len(ids)))

    part = 0.5 if changed_in_set is None else changed_in_set
    require(isinstance(part, Real) and 0 < part <= 1, "changed_in_set must be above 0 and at most 1, e.g. 0.5 for half")
    changed = None
    if changed_sets is not None:
        require(isinstance(changed_sets, Iterable) and not isinstance(changed_sets, (str, bytes)),
                "changed_sets must be a list of names from gene_sets")
        where, changed = {v: i for i, v in enumerate(names)}, [str(v) for v in changed_sets]
        for v in changed:
            require(v in where or v not in {str(k) for k in gene_sets}, f"none of the features of {v!r} were measured")
            require(v in where, f"unknown gene set {v!r}")
        require(len(set(changed)) == len(changed), "changed_sets lists a set twice")
        changed = tuple(where[v] for v in changed)

    notes = () if changed == () else (
        f"assumes that {part:.0%} of the genes in a changed set change, all in the same direction",)
    if len(names) < len(gene_sets):
        notes += (f"{len(gene_sets) - len(names)} gene set(s) excluded: none of their genes are in the data",)
    found = len(set(columns)) / len(listed)
    if found < 0.5:
        notes += (f"only {found:.0%} of the genes in gene_sets are in the data",)
    return GeneSets(tuple(names), weights, changed, float(part), notes)
