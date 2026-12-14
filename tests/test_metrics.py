"""Small checks of the metric code (run: python -m pytest tests, or python tests/test_metrics.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd

from jet.metrics import evaluate, fair_share_caps


def test_caps_match_paper_example():
    # Gronewald et al. 2026, Section 3.2: k=100, types of 10, 30, 200, 400 -> caps 10, 30, 30, 30
    assert fair_share_caps({1: 10, 2: 30, 3: 200, 4: 400}, 100) == {1: 10, 2: 30, 3: 30, 4: 30}


def test_one_type_list_scores_its_weight_only():
    # 100 hits all of type 4 -> FSR = 0.25 with four types
    rows = [dict(posting_id=f"a{i}", score=1000 - i, label=1, marking=4, position=i) for i in range(400)]
    rows += [dict(posting_id=f"b{i}", score=-i, label=1, marking=t, position=1000 + i)
             for i, t in enumerate([1] * 10 + [2] * 30 + [3] * 200)]
    m = evaluate(pd.DataFrame(rows), ks=(100,))
    assert m["P@100"] == 1.0 and abs(m["FSR@100"] - 0.25) < 1e-9 and m["TC@100"] == 1


if __name__ == "__main__":
    test_caps_match_paper_example(); test_one_type_list_scores_its_weight_only(); print("metric checks passed")
