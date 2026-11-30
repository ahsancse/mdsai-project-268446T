"""Holm-Bonferroni helpers in toyrec.eval.stats (round 6: two confirmatory adoption tests)."""
from __future__ import annotations

import pytest

from toyrec.eval.stats import holm, holm_alphas


def test_holm_two_tests():
    assert holm([0.01, 0.04]) == pytest.approx([0.02, 0.04])
    assert holm([0.04, 0.01]) == pytest.approx([0.04, 0.02])        # input order kept


def test_holm_monotone_and_capped():
    assert holm([0.03, 0.02, 0.9]) == pytest.approx([0.06, 0.06, 0.9])
    assert holm([0.6, 0.7]) == pytest.approx([1.0, 1.0])


def test_holm_alphas():
    assert holm_alphas([0.01, 0.04]) == pytest.approx([0.025, 0.05])
    assert holm_alphas([0.5]) == pytest.approx([0.05])
