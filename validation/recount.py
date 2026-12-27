"""Read one recount3 study, SRP035988 (psoriasis) or SRP042228 (childhood Crohn's). See real_pilots.py."""

import csv

import pandas as pd


def recount(folder):
    """Reads per person and gene, who is ill, who is well, and the fewest average reads worth keeping."""
    def read(name):
        return pd.read_csv(folder / f"sra.{name}.{folder.name}.MD.gz", sep="\t",
                           quoting=csv.QUOTE_NONE, low_memory=False).set_index("external_id")
    info, qc = read("sra"), read("recount_qc")
    sums = pd.read_csv(folder / f"sra.gene_sums.{folder.name}.G026.gz", sep="\t", comment="#",
                       index_col=0).T
    assert sums.index.is_unique and set(sums.index) == set(info.index)
    reads = sums.div(qc["star.average_mapped_length"].loc[sums.index], axis=0).round()
    info = info.loc[sums.index]
    reads, info = reads.groupby(info.sample_acc).sum(), info.groupby("sample_acc").first()
    what = info.sample_attributes.str.lower()
    ill = what.str.contains("psoriasis_skin") | what.str.contains("diagnosis;;cd")
    well = what.str.contains("normal_skin") | what.str.contains("diagnosis;;not ibd")
    return reads, ill, well, 10
