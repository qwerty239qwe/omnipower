"""Make the numbers behind from_reference from the raw data of public studies.

    uv run --with python-calamine --with h5py python validation/build_references.py FOLDER [NAME ...]

FOLDER  one folder per study, named as in the recipes below, with the files that they read:
        SRP...              sra.gene_sums, sra.sra and sra.recount_qc of recount3 (annotation G026), plus
                            GEUVADIS/human.gene_sums.G026.gtf.gz for the gene names
        YACHIDA_CRC_2019, FRANZOSA_IBD_2019, iHMP_IBDMDB_2019
                            genera.counts.tsv, mtb.tsv, metadata.tsv of the Borenstein lab's collection
        CHILD_OBESITY, WILSON, MGH_SOMA, IRIS_OLINK, GSE96583
                            files of the links in RECIPES
        CSF_AD              Alzheimer.xlsx of https://github.com/MannLabs/OmicLearn
        ONEK1K              OneK1K_updated_14_celltypes_980_donors.h5ad; its first 110,000 cells are used, up to
                            300 per donor and cell type. An extract is kept in <cell type>.npz. The one
                            behind the package holds other random cells of the same donors
NAME    only these studies

Each study goes through from_pilot of its layer, with groups of people kept apart. What is kept: the numbers
that the layer takes, four digits each, and nothing about any person.

For genes, the dispersion is the one that gives the variation of the logs, as the tests see it. In six studies
plans from it were within 5% of those from the whole table; with the usual dispersion they were up to 16% off.
references.py compares all of them.
"""

import csv
import gzip
import io
import re
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread
from scipy.special import polygamma

import omnipower as op
from omnipower.references import FOLDER as OUT, Reference

HEALTHY = "healthy"
data = Path(sys.argv[1])
SRA = "https://www.ncbi.nlm.nih.gov/sra/?term="
FREE = "public, cite the study"      # NCBI places no restrictions on the use of its data


def unique(names):
    """Names, with a number added to those seen before."""
    names = pd.Series([str(n).strip() for n in names])
    again = names.groupby(names).cumcount()
    return [n if k == 0 else f"{n} ({k + 1})" for n, k in zip(names, again)]


def dispersion_of(log_var):
    """Dispersion of the gamma distribution whose logs vary this much."""
    grid = np.linspace(np.log(1e-5), np.log(1e4), 20_000)
    return np.exp(np.interp(log_var, polygamma(1, np.exp(-grid)), grid))


# Genes ---------------------------------------------------------------------------------------------------

def recount(study):
    """Reads per run and gene, and the samples' titles and attributes."""
    def read(name):
        return pd.read_csv(data / study / f"sra.{name}.{study}.MD.gz", sep="\t", quoting=csv.QUOTE_NONE,
                           low_memory=False).set_index("external_id")
    sums = pd.read_csv(data / study / f"sra.gene_sums.{study}.G026.gz", sep="\t", comment="#", index_col=0).T
    info = read("sra").loc[sums.index]
    reads = sums.div(read("recount_qc")["star.average_mapped_length"].loc[sums.index], axis=0).round()
    told = info.sample_attributes.fillna("").str.split("|").map(
        lambda parts: dict(p.split(";;", 1) for p in parts if ";;" in p))
    return reads, info.sample_title.fillna(""), pd.DataFrame(list(told), index=info.index), info.sample_acc


def genes(study):
    reads, title, told, sample = recount(study)
    if study == "SRP071965":        # first sample of each teenager who stayed healthy
        who = title.str.extract(r"\((\d\d_?\d{4})")[0].str.replace("_", "")
        well = title.str.startswith("Non") & who.notna()
        group = pd.Series(HEALTHY, reads.index)[well & ~who.where(well).duplicated()]
    elif study == "SRP126583":      # first visit
        month = told.timepoint_months.str.extract(r"(-?\d+)")[0].astype(float).fillna(0)
        first = ~told.patient_id.loc[month.sort_values(kind="stable").index].duplicated()
        group = pd.Series(HEALTHY, reads.index)[first.loc[reads.index]]
    elif study == "SRP136102":      # two runs per person
        reads = reads.groupby(told.donor).sum()
        group = told.groupby("donor").phenotype.first().str.lower()
    elif study == "SRP062966":
        group = told["disease status"]
    elif study == "SRP035988":      # some samples were run twice
        reads, group = reads.groupby(sample).sum(), told["tissue type"].groupby(sample).first()
        group = group.replace("normal skin", HEALTHY)
    elif study == "SRP165679":
        group = told["skin type"][title.str.startswith("PSO") & (told["skin type"] == "lesional")
                                  | (told["skin type"] == HEALTHY)]
    elif study == "SRP197353":
        group = pd.Series("patient", reads.index)
    elif study == "SRP186450":
        group = told.disease
    else:
        group = told.diagnosis.replace("Control", HEALTHY)
    reads = reads.loc[group.index]
    depth = reads.sum(axis=1)
    named = pd.read_csv(data / "GEUVADIS/human.gene_sums.G026.gtf.gz", sep="\t", comment="#", header=None,
                        usecols=[8])[8]
    symbol = dict(zip(named.str.extract('gene_id "([^"]+)"')[0], named.str.extract('gene_name "([^"]+)"')[0]))
    # As many as 10 reads in a sample with 30 million: the same genes, however deep a study is.
    share = reads.div(depth, axis=0)
    kept = (share.mean() > 10 / 30e6) & (reads[group.eq(HEALTHY) | (group.nunique() == 1)].sum() > 0)
    reads = reads.loc[:, kept].sort_index(axis=1)
    reads.columns = unique(symbol[g] for g in reads.columns)
    layer = op.RNASeq.from_pilot(reads, groups=group.to_numpy(), depth=depth.to_numpy(),
                                 control=HEALTHY if group.nunique() > 1 else None)
    return layer, len(reads), depth.mean(), None, {"mean": layer.mean, "dispersion": dispersion_of(layer.log_var)}


# Stool ---------------------------------------------------------------------------------------------------

def stool(folder, table):
    """First sample of every person, and the group."""
    values = pd.read_csv(data / folder / table, sep="\t", index_col=0)
    info = pd.read_csv(data / folder / "metadata.tsv", sep="\t", index_col=0).set_index("Sample").loc[values.index]
    first = ~info.Subject.duplicated().to_numpy()
    return values[first], info["Study.Group"][first].replace(["Healthy", "Control", "nonIBD"], HEALTHY)


def microbes(folder):
    reads, group = stool(folder, "genera.counts.tsv")
    depth = reads.sum(axis=1)
    reads = reads.loc[:, reads.div(depth, axis=0).gt(1e-4).mean() > .5]
    reads.columns = unique(c.split("g__")[-1] for c in reads.columns)
    layer = op.Microbiome.from_pilot(reads, groups=group.to_numpy(), depth=depth.to_numpy(), control=HEALTHY)
    return layer, len(reads), depth.mean(), None, {"mean": layer.mean, "log_sd": layer.log_sd}


def levels(cls, table, group, healthy):
    """Metabolites or proteins measured in at least 70% of every group. healthy: whose share of missing counts."""
    table, group = table.where(table > 0), np.asarray(group)
    table = table.loc[:, table.notna().groupby(group).mean().min() >= .7]
    table.columns = unique(table.columns)
    layer = cls.from_pilot(table, groups=group)
    layer.missing, layer.baseline_known = table[np.asarray(healthy)].isna().mean().to_numpy(), True
    return layer, len(table), None, None, {"cv": layer.cv, "missing": layer.missing}


def metabolites(folder):
    """Identified ones only: two of the files hold thousands of signals without a name."""
    values, group = stool(folder, "mtb.tsv")
    values = values.loc[:, ~values.columns.str.endswith(("__NA", ": NA"))]
    values.columns = values.columns.str.replace(r"^(C\d{5}_|.*?Cluster_\d+: |.*?__)", "", regex=True)
    return levels(op.Metabolomics, values, group, group == HEALTHY)


# Blood and spinal fluid ----------------------------------------------------------------------------------

def excel(path, **options):
    return pd.read_excel(data / path, engine="calamine", **options)


def children():
    info = excel("CHILD_OBESITY/metadata.xlsx").set_index("sample_ID")
    values = excel("CHILD_OBESITY/data_PLASMA_NEG.xlsx").set_index("sample_ID")
    fasting = info.loc[values.index].query("OGTT == 0")
    return levels(op.Metabolomics, values.loc[fasting.index], fasting.obesity, fasting.obesity == 0)


def wilson():
    sheet = excel("WILSON/lipids.xlsx", sheet_name="Analysis_per_species", header=None)
    people = sheet.iloc[0].isin(["PW", "CW"])
    values = sheet.loc[2:, people].T.astype(float)
    columns = {name: i for i, name in enumerate(sheet.iloc[1]) if isinstance(name, str) and not people[i]}
    values.columns = sheet.loc[2:, columns["LipidMSid"]] + " " + sheet.loc[2:, columns["Adduct"]]
    group = sheet.iloc[0][people]
    return levels(op.Metabolomics, values, group, group == "CW")


def filbin():
    table = excel("MGH_SOMA/somalogic.xlsx")
    table = table[table.day == "0"].drop_duplicates("Public")
    return levels(op.Proteomics, 2 ** table.iloc[:, 3:].astype(float), np.zeros(len(table)), table.day == "0")     # log2


def iris():
    table = pd.read_csv(data / "IRIS_OLINK/IRIS_LongCOVID_olink_data.csv").query("timing_month == '3 months'")
    wide = table.pivot_table(index=["IRIS_number", "long_covid"], columns="Assay", values="NPX")
    group = wide.index.get_level_values("long_covid")
    return levels(op.Proteomics, 2 ** wide, group, group == 0)       # NPX is a log2


def bader():
    table = excel("CSF_AD/Alzheimer.xlsx")
    ill = table["_primary biochemical AD classification"]
    table, ill = table[ill.notna()], ill.dropna()
    values = table.loc[:, ~table.columns.str.startswith("_")].astype(float)
    values.columns = [next((p for p in c.split(";") if re.fullmatch(r"[OPQ]\d\w{3}\d", p)), c.split(";")[0])
                      for c in values.columns]
    # Samples of four clinics, handled differently: a study has one.
    return levels(op.Proteomics, values, ill + table["_collection site"].fillna(""), ill.str.endswith("control"))


# Single cells --------------------------------------------------------------------------------------------

def one_type(cells, donor, names):
    """Genes with at least one read in 20 cells, and donors with at least 10 cells."""
    donor = np.asarray(donor)
    who, held = np.unique(donor, return_counts=True)
    many = np.isin(donor, who[held >= 10])
    cells, donor = cells[np.flatnonzero(many)], donor[many]
    depth = np.asarray(cells.sum(1), float).ravel()
    kept = np.flatnonzero(np.asarray(cells.mean(0)).ravel() > .05)
    layer = op.SingleCell.from_pilot(cells[:, kept], donor, depth=depth, features=unique(names[kept]))
    donors = dispersion_of(np.maximum(layer.log_var - layer.extra, 1e-5))
    return layer, len(np.unique(donor)), depth.mean(), layer.cells, {
        "mean": layer.mean / layer.cells, "dispersion": donors, "cell_dispersion": layer.cell_dispersion}


def kang(kind):
    folder = data / "GSE96583"
    with tarfile.open(folder / "GSE96583_RAW.tar") as tar:
        raw = gzip.decompress(tar.extractfile("GSM2560248_2.1.mtx.gz").read())
    info = pd.read_csv(folder / "GSE96583_batch2.total.tsne.df.tsv.gz", sep="\t")
    info = info[info.stim == "ctrl"]
    names = pd.read_csv(folder / "GSE96583_batch2.genes.tsv.gz", sep="\t", header=None)[1].to_numpy()
    mine = np.flatnonzero((info.multiplets == "singlet") & (info.cell == kind))
    return one_type(sparse.csr_array(mmread(io.BytesIO(raw), spmatrix=False).T)[mine], info.ind.to_numpy()[mine], names)


def onek1k(kind, labels):
    saved = data / f"ONEK1K/{kind}.npz"
    if not saved.exists():
        import h5py
        most, block, rng = 110_000, 5000, np.random.default_rng(0)

        def text(values):
            return np.array([v.decode() if isinstance(v, bytes) else v for v in values[:]])
        with h5py.File(saved.parent / "OneK1K_updated_14_celltypes_980_donors.h5ad", "r") as f:
            who, start = f["obs/individual/codes"][:], f["X/indptr"][:]
            mine = np.isin(text(f["obs/cell_label/categories"])[f["obs/cell_label/codes"][:]], labels)
            mine &= ~np.isin(who, who[most:])       # donors with all their cells in this part
            rows = np.concatenate([rng.permutation(np.flatnonzero(mine & (who == d)))[:300]
                                   for d in np.unique(who[mine])])
            rows.sort()
            parts = []
            for lo in range(0, most, block):
                part = slice(start[lo], start[lo + block])
                y = sparse.csr_array((f["X/data"][part].astype(np.float32), f["X/indices"][part],
                                      start[lo:lo + block + 1] - start[lo]),
                                     shape=(block, f["X"].attrs["shape"][1]))
                parts.append(y[rows[(rows >= lo) & (rows < lo + block)] - lo])
            y = sparse.vstack(parts).tocsr()
            np.savez_compressed(saved, data=y.data, indices=y.indices, indptr=y.indptr, shape=y.shape,
                                donor=who[rows],
                                genes=text(f["var/GeneSymbol/categories"])[f["var/GeneSymbol/codes"][:]])
    with np.load(saved) as z:
        return one_type(sparse.csr_array((z["data"], z["indices"], z["indptr"]), shape=z["shape"]),
                        z["donor"], z["genes"])


ZENODO, DOI, CC = "https://zenodo.org/records/", "https://doi.org/", "CC BY 4.0"
STOOL = {"Yachida2019": ("YACHIDA_CRC_2019", "colorectal cancer patients and healthy people",
                         "10.1038/s41591-019-0458-7"),
         "Franzosa2019": ("FRANZOSA_IBD_2019", "bowel disease patients and healthy people",
                          "10.1038/s41564-018-0306-4"),
         "LloydPrice2019": ("iHMP_IBDMDB_2019", "bowel disease patients and people without",
                            "10.1038/s41586-019-1237-9")}
CELLS = {"B": ("B cells", ["B IN", "B Mem"]), "CD4_T": ("CD4 T cells", ["CD4 NC"]),
         "CD8_T": ("CD8 T cells", ["CD8 ET"]), "NK": ("NK cells", ["NK"]),
         "Monocytes": ("CD14+ Monocytes", ["Mono C"])}
# (layer, name, tissue, who, source, license, how to make it)
RECIPES = [("RNASeq", name, tissue, who, SRA + name, FREE, lambda name=name: genes(name)) for name, tissue, who in [
    ("SRP071965", "blood", "healthy teenagers"),
    ("SRP126583", "blood", "healthy people exposed to tuberculosis"),
    ("SRP136102", "blood", "lupus patients and healthy people"),
    ("SRP062966", "blood", "lupus patients and healthy people"),
    ("SRP035988", "skin", "psoriasis patients and healthy people"),
    ("SRP165679", "skin", "psoriasis patients and healthy people"),
    ("SRP197353", "liver", "fatty liver patients"),
    ("SRP186450", "liver", "fatty liver patients, obese and healthy people"),
    ("SRP129004", "gut (rectum)", "children with ulcerative colitis and without"),
    ("SRP155976", "gut (rectum)", "children with bowel disease and without")]]
for kind, (label, labels) in CELLS.items():
    tissue = f"blood ({label.replace('CD14+ M', 'm')})"
    RECIPES += [
        ("SingleCell", f"OneK1K-{kind}", tissue, "adults", ZENODO + "18910121", CC,
         lambda kind=kind, labels=labels: onek1k(kind, labels)),
        ("SingleCell", f"GSE96583-{kind}", tissue, "lupus patients",
         "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE96583", FREE, lambda label=label: kang(label))]
for layer, make in (("Microbiome", microbes), ("Metabolomics", metabolites)):
    RECIPES += [(layer, name, "gut (stool)", who, DOI + doi, "MIT", lambda make=make, folder=folder: make(folder))
                for name, (folder, who, doi) in STOOL.items()]
RECIPES += [
    ("Metabolomics", "GonzalezDominguez2024", "blood (plasma)", "children with obesity and without",
     ZENODO + "13983276", CC, children),
    ("Metabolomics", "RipollesCampos2026", "blood (plasma), lipids only",
     "Wilson's disease patients and healthy people", ZENODO + "18797638", CC, wilson),
    ("Proteomics", "Filbin2021", "blood (plasma)", "emergency patients, most with COVID-19",
     ZENODO + "4661441", CC, filbin),
    ("Proteomics", "Hamlin2024", "blood (plasma), immune panel", "people 3 months after COVID-19",
     ZENODO + "13363117", CC, iris),
    ("Proteomics", "Bader2020", "spinal fluid", "Alzheimer's patients and controls", DOI + "10.15252/msb.20199356",
     "Apache 2.0", bader)]

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    fields = list(Reference.__dataclass_fields__)
    index = OUT / "index.csv"
    entries = {}
    for layer, name, tissue, who, source, terms, make in RECIPES:
        if sys.argv[2:] and name not in sys.argv[2:]:
            continue
        pilot, people, reads, cells, numbers = make()
        with gzip.GzipFile(OUT / f"{layer}-{name}.csv.gz", "wb", mtime=0) as raw:       # same data, same file
            with io.TextIOWrapper(raw, encoding="utf-8", newline="") as f:
                rows = csv.writer(f)
                rows.writerow(["feature", *numbers])
                rows.writerows(zip(pilot.ids, *([f"{v:.4g}" for v in column] for column in numbers.values())))
        size = ["" if v is None else f"{v:.5g}" for v in (reads, cells)]
        entries[layer, name] = dict(zip(fields, [layer, name, tissue, people, who, pilot.n_features,
                                                 *size, source, terms]))
        print(layer, name, people, "people", pilot.n_features, "features",
              {k: f"{np.median(v):.3g}" for k, v in numbers.items()}, flush=True)
    if index.exists():
        with open(index, encoding="utf-8", newline="") as f:
            entries = {(row["layer"], row["name"]): row for row in csv.DictReader(f)} | entries
    order = [recipe[:2] for recipe in RECIPES]
    with open(index, "w", encoding="utf-8", newline="") as f:
        table = csv.DictWriter(f, fields, lineterminator="\n")
        table.writeheader()
        table.writerows(entries[k] for k in order if k in entries)
