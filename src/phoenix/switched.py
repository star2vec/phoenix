"""One definition of "the answer switched", used by every table and figure:
the unedited model's top answer is the right candidate (the target) and the
edited model's top answer is the other candidate (the decoy). Top answer is
the most probable token at the answer position (`argmax` in every result
row). Computed from the per-graph rows of a result file; no model.

This replaces the older count "T fell by 50 or more" in what is reported. T
only compares the two candidates, so it also falls when the model starts
naming some other node.
"""

from functools import lru_cache

from prompts import Prompt
from sets import load_test, test_pin


@lru_cache(maxsize=None)
def _test():
    return load_test()


@lru_cache(maxsize=None)
def candidates(gi):
    """(target token, decoy token) of test graph gi."""
    pr = Prompt.from_sample(_test()[gi], test_pin(gi, 0))
    return pr.target, pr.decoy


def switched(row, cell):
    """row: one graph's entry of a result file; cell: one of its edited cells."""
    target, decoy = candidates(row["gi"])
    return float(row["baseline"]["argmax"] == target and cell["argmax"] == decoy)
