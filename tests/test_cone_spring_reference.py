"""Validation against published values for the Cone Spring network.

These values come from sources independent of enaR:

- Ulanowicz (1986), Growth and Development, sample program output: total
  system throughput 42445, development capacity 93171.564, ascendency
  56725.481.
- "Evidence for the Dominance of Indirect Effects in 50 Trophically-Based
  Ecosystem Networks", arXiv:1009.1841, model table: n = 5, C = 0.32,
  TST = 30626, FCI = 0.09, I/D = 1.02.
"""
import numpy as np
import pytest

import enaflow as ena


@pytest.fixture(scope="module")
def cone():
    return ena.load_example("cone_spring")


def test_model_is_exactly_balanced(cone):
    assert cone.imbalance_percent().max() == 0.0


def test_ascendency_matches_ulanowicz_1986(cone):
    a = ena.ascendency(cone)
    assert ena.flow_analysis(cone).stats["TSTp"] == 42445
    # The 1986 program printed single-precision output.
    assert a["ASC"] == pytest.approx(56725.481, abs=0.01)


def test_1986_capacity_definition_is_reproduced(cone):
    # Ulanowicz (1986) defined development capacity from the distribution of
    # compartment throughputs, C = -T sum(Q_i log2 Q_i). Later work, and enaR,
    # define it from the distribution of individual flows, which is what
    # enaflow.ascendency returns as CAP. The 1986 figure is reproduced here
    # from the model data to confirm that the flows match the published network.
    X = cone.extended()
    total = X.sum()
    q = X.sum(axis=1)
    q = q[q > 0] / total
    assert -total * np.sum(q * np.log2(q)) == pytest.approx(93171.564, abs=0.01)
    assert ena.ascendency(cone)["CAP"] > 93171.564


def test_flow_statistics_match_arxiv_1009_1841(cone):
    s = ena.flow_analysis(cone).stats
    assert s["TST"] == 30626
    assert round(s["FCI"], 2) == 0.09
    assert round(s["ID.F"], 2) == 1.02
    st = ena.structure_analysis(cone)
    assert st["n"] == 5
    assert round(st["C"], 2) == 0.32
