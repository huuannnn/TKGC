"""Read dataset metadata and chronological event files for TKGDataset."""

from pathlib import Path

import numpy as np


def get_total_number(inPath, fileName):
    """Return the counts of entities, forward relations and timestamps."""
    with (Path(inPath) / fileName).open(encoding="utf-8") as stream:
        return tuple(map(int, next(stream).split()[:3]))


def load_quadruples(inPath, fileName, fileName2=None, fileName3=None):
    """Preserve file order and repeated observations. Return sorted distinct times."""
    events = []
    times = set()
    for name in (fileName, fileName2, fileName3):
        if name is None:
            continue
        with (Path(inPath) / name).open(encoding="utf-8") as stream:
            for line in stream:
                s, r, o, t = map(int, line.split()[:4])
                events.append([s, r, o, t])
                times.add(t)
    return np.asarray(events), np.asarray(sorted(times))
