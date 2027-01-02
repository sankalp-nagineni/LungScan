"""Rebuild the cleaned split from results/dataset_splits.json.

Same grouping rule, group removal and StratifiedGroupKFold settings as notebook 7.
Uses filenames only, so no images are needed.

    python scripts/make_clean_split.py
"""
import json
import os
import re
from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold

RESULTS = Path(__file__).resolve().parents[1] / "results"


def conservative_group(filename):
    """Guess a patient group from a filename. This does not verify identity."""
    filename = os.path.basename(filename)

    person = re.match(r"person(\d+)_", filename)
    if person:
        return f"person{int(person.group(1))}"

    # NORMAL2-IM-0115 and IM-0115 are treated as the same group.
    normal = re.match(r"(?:NORMAL2-)?IM-(\d+)-", filename)
    if normal:
        return f"normal_{int(normal.group(1))}"

    return None


def groups_in(samples):
    return {conservative_group(path) for path, _ in samples}


def make_clean_splits(splits):
    test_groups = groups_in(splits["test"])
    pool = [
        sample for sample in splits["train"] + splits["val"]
        if conservative_group(sample[0]) not in test_groups
    ]

    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train, val = next(splitter.split(
        pool,
        [label for _, label in pool],
        [conservative_group(path) for path, _ in pool]
    ))

    return {
        "train": [pool[i] for i in train],
        "val": [pool[i] for i in val],
        "test": list(splits["test"])
    }


if __name__ == "__main__":
    original = json.loads((RESULTS / "dataset_splits.json").read_text())
    clean = make_clean_splits(original)

    for name, splits in (("Original", original), ("Cleaned", clean)):
        print(name, {k: len(v) for k, v in splits.items()})
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            print(f"  {a}-{b} shared groups:",
                  len(groups_in(splits[a]) & groups_in(splits[b])))

    (RESULTS / "clean_dataset_splits.json").write_text(json.dumps(clean, indent=1))
