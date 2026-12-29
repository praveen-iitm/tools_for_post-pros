"""
Discover Tecplot partition files on disk and group them by iteration.

Expects filenames of the form: tecplot_blk<BLOCK>_iter<ITER>.dat
"""

import os
import re
import glob
from collections import defaultdict

ALL_VAR_NAMES = ["X", "Y", "Z", "U", "V", "W", "P", "T", "rho", "mu", "beta", "cp", "kappa"]
FNAME_RE = re.compile(r"tecplot_blk(\d+)_iter(\d+)\.dat$")


def discover_iterations(input_dir, pattern="tecplot_blk*_iter*.dat"):
    """
    Scan input_dir for block files and group them by iteration number.

    Returns: dict {iter_number (int): [(block_number, filepath), ...]},
             sorted by iteration number, with each block list sorted by
             block number.
    """
    files = glob.glob(os.path.join(input_dir, pattern))
    by_iter = defaultdict(list)

    for fp in files:
        m = FNAME_RE.search(os.path.basename(fp))
        if not m:
            print(f"Skipping file that doesn't match naming pattern: {fp}")
            continue
        blk, it = int(m.group(1)), int(m.group(2))
        by_iter[it].append((blk, fp))

    for it in by_iter:
        by_iter[it].sort(key=lambda x: x[0])

    return dict(sorted(by_iter.items()))


def select_last_per_block(by_iter, n):
    """
    Keep only the last `n` iterations of EACH block.

    Every block's own files are sorted by iteration and its last `n` are kept.
    An iteration is returned only if all blocks kept a file for it (normally
    every block has the same iterations, so this is simply the last `n`
    iterations); an iteration that ends up with a block missing would give an
    incomplete mesh, so it is dropped with a warning.

    by_iter: output of discover_iterations (after any --iters filtering).
    Returns a new dict {iter: [(block, path), ...]}, sorted by iteration.
    """
    if n is None:
        return by_iter
    if n < 1:
        raise ValueError(f"--last must be >= 1, got {n}")
    per_block = defaultdict(list)                    # block -> [(iter, path)]
    for it, blocks in by_iter.items():
        for blk, fp in blocks:
            per_block[blk].append((it, fp))
    kept = defaultdict(list)
    for blk, lst in per_block.items():
        lst.sort()
        for it, fp in lst[-n:]:
            kept[it].append((blk, fp))
    n_blocks = len(per_block)
    out = {}
    for it in sorted(kept):
        if len(kept[it]) == n_blocks:
            out[it] = sorted(kept[it], key=lambda x: x[0])
        else:
            print(f"WARNING: iteration {it} dropped: only {len(kept[it])}/{n_blocks} blocks "
                  f"are in the last {n} of their block.")
    return out
