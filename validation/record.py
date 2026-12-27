"""Keep what a validation run compared, for accuracy.py to summarise."""

import csv
from pathlib import Path

FIELDS = ("script", "cohort", "study", "scenario", "kind", "split", "n", "predicted", "found",
          "after_shrinking", "predicted_false", "found_false", "studies", "simulations")
FOLDER = Path(__file__).parent / "results"


def recorder(script, cohort, *more):
    """A function that adds one comparison to results/<script>_<cohort>....csv, replacing that file.

    kind        known: a known effect, planned as the documentation says.
                discovered: effects that the same cohort discovered; nobody knows the truth.
                misinformed: the plan was told something wrong on purpose, to show what it costs.
    split       which pilot, or which division of the cohort
    n           cases, pairs or people; the other group is as large
    studies     how many real studies "found" averages, simulations the same for "predicted"
    """
    FOLDER.mkdir(exist_ok=True)
    name = "_".join(map(str, (script, cohort, *more))).replace(" ", "-")
    file = open(FOLDER / f"{name}.csv", "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(file, FIELDS, lineterminator="\n")
    writer.writeheader()

    def record(**row):
        row = {k: round(float(v), 4) if isinstance(v, float) else v for k, v in row.items()}
        writer.writerow({"script": script, "cohort": cohort} | row)
        file.flush()
    return record
