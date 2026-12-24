import pytest

from scripts.analysis.exact_reward_table import change_summary, format_score
from scripts.experiments.reporting import summarize_seeds


def test_change_confidence_interval_pairs_seeds_before_summarizing():
    kernel = summarize_seeds({3: 10.0, 4: 30.0, 5: 50.0, 6: 70.0, 7: 90.0})
    exact = summarize_seeds({7: 92.0, 6: 72.0, 5: 52.0, 4: 32.0, 3: 12.0})
    change = change_summary(kernel, exact)
    assert change["mean"] == 2.0
    assert change["ci95"] == [2.0, 2.0]
    assert kernel["ci95"][1] - kernel["mean"] == pytest.approx(39.264863, abs=1e-5)
    assert format_score(change, signed=True) == r"$+2.00{\scriptstyle \pm 0.00}$"
    assert format_score(change, signed=True, show_ci=False) == r"$+2.00$"
