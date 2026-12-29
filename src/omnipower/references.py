"""Numbers for every feature from public studies, made by validation/build_references.py."""

import csv
import gzip
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

FOLDER = Path(__file__).parent / "reference_data"


@dataclass(frozen=True)
class Reference:
    """A public study that provides the parameters of a layer, as listed by `list_references`.

    Attributes:
        layer: Class of the data type, such as `"RNASeq"`.
        name: Name to pass to `from_reference`.
        tissue: Tissue that was measured.
        people: Number of participants.
        who: Description of the participants. Averages are those of the healthy participants, if there are any,
            and the variation is that within groups.
        features: Number of genes, proteins, metabolites or microbes.
        reads: Average reads per participant, or per cell for `SingleCell`. `None` for layers without reads.
        cells: Typical number of cells per donor. Only for `SingleCell`.
        source: Link to the data.
        license: Terms of the data.

    Examples:
        >>> import omnipower as op
        >>> study = op.list_references(op.RNASeq, tissue="skin")[0]
        >>> study.name, study.people
        ('SRP035988', 174)
    """

    layer: str
    name: str
    tissue: str
    people: int
    who: str
    features: int
    reads: float | None
    cells: float | None
    source: str
    license: str


class References(tuple):
    """Prints one study per line."""

    def __repr__(self):
        rows = [(r.layer, r.name, r.tissue, f"{r.people} participants", r.who, f"{r.features:,} features",
                 "" if r.reads is None else f"{r.reads:,.0f} reads per cell" if r.cells
                 else f"{r.reads / 1e6:.3g}M reads") for r in self]
        widths = [max(map(len, column)) for column in zip(*rows)]
        return "\n".join("  ".join(v.ljust(w) for v, w in zip(row, widths)).rstrip() for row in rows)


@cache
def _index():
    with open(FOLDER / "index.csv", encoding="utf-8", newline="") as f:
        return References(Reference(**row | {"people": int(row["people"]), "features": int(row["features"])} | {
            k: float(row[k]) if row[k] else None for k in ("reads", "cells")}) for row in csv.DictReader(f))


def list_references(layer: type | str | None = None, tissue: str | None = None) -> tuple[Reference, ...]:
    """List the public studies available to `from_reference`.

    Compare all studies of the relevant tissue instead of relying on one: labs, patients and methods differ, and
    so do the resulting plans.

    Args:
        layer: Only studies for this data type, such as `op.RNASeq`. Defaults to all.
        tissue: Only studies whose tissue contains this word, such as `"blood"`. Defaults to all.

    Returns:
        One `Reference` per study, printed one per line.

    Raises:
        ValueError: If no study matches. The message lists what is available.

    Examples:
        >>> import omnipower as op
        >>> for study in op.list_references(op.RNASeq, tissue="skin"):
        ...     print(study.name, study.people, study.who)
        SRP035988 174 psoriasis patients and healthy people
        SRP165679 66 psoriasis patients and healthy people
    """
    name = getattr(layer, "__name__", layer)
    found = [r for r in _index() if name in (None, r.layer)]
    if not found:
        raise ValueError(f"no public studies are available for {name}, only for "
                         f"{', '.join(dict.fromkeys(r.layer for r in _index()))}")
    match = References(r for r in found if tissue is None or tissue.lower() in r.tissue.lower())
    if not match:
        raise ValueError(f"no public study of {tissue!r}; available: "
                         f"{', '.join(sorted({r.tissue for r in found}))}")
    return match


def load(layer, name):
    """The entry of one study, and its numbers per feature as arguments for its layer."""
    known = list_references(layer)
    ref = next((r for r in known if r.name == name), None)
    if ref is None:
        raise ValueError(f"{name!r} is not a public study for {layer.__name__}; available from "
                         f"list_references: {', '.join(r.name for r in known)}")
    with gzip.open(FOLDER / f"{ref.layer}-{ref.name}.csv.gz", "rt", encoding="utf-8", newline="") as f:
        header, *rows = csv.reader(f)
    ids, *columns = zip(*rows)
    return ref, {"features": ids} | {k: np.array(v, float) for k, v in zip(header[1:], columns)}
