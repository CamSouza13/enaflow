"""Regression against enaR output for the Oyster Reef model.

Reference values are the printed outputs of the enaR articles
"flow_simple" and "structure_simple" (https://seelab.github.io/enaR/articles/),
retrieved 2026-11-29. Tolerances reflect the 7 significant digits printed there.
"""
import numpy as np
import pytest

import enaflow as ena

REL = 2e-6

N_REF = np.array(
    [
        [1, 0.1970605, 0.2044972, 0.06052568, 0.01653243, 0.5368966],
        [0, 1.1018630, 0.2532824, 0.19036255, 0.01305235, 0.2775284],
        [0, 0.2862988, 1.2971032, 0.16586629, 0.01137274, 0.7800287],
        [0, 0.4039454, 0.4191895, 1.12406883, 0.07707261, 1.1005597],
        [0, 0.2424763, 0.2516269, 0.07447480, 1.00510642, 0.6606330],
        [0, 0.5096313, 0.5288639, 0.15652949, 0.01073256, 1.3885039],
    ]
)

FLOW_REF = {
    "Boundary": 41.47, "TST": 83.5833, "TSTp": 125.0533, "APL": 2.015512,
    "FCI": 0.1101686, "BFI": 0.4961517, "DFI": 0.1950689, "IFI": 0.3087794,
    "ID.F": 1.582925, "ID.F.I": 1.716607, "ID.F.O": 1.534181,
    "HMG.I": 2.051826, "HMG.O": 1.891638, "AMP.I": 3, "AMP.O": 1,
    "mode0.F": 41.47, "mode1.F": 32.90504, "mode2.F": 9.208256,
    "mode3.F": 32.90504, "mode4.F": 41.47,
}

ASC_REF = {
    "H": 3.018275, "AMI": 1.330211, "Hr": 1.688063, "CAP": 377.4452,
    "ASC": 166.3473, "OH": 211.0979, "ASC.CAP": 0.4407191, "OH.CAP": 0.5592809,
    "robustness": 0.3611021, "ELD": 1.79506, "TD": 2.514395,
    "A.input": 66.03696, "A.internal": 72.62476, "A.export": 0,
    "A.respiration": 27.68558, "OH.input": 0, "OH.internal": 103.2914,
    "OH.export": 0, "OH.respiration": 107.8065, "CAP.input": 66.03696,
    "CAP.internal": 175.9162, "CAP.export": 0, "CAP.respiration": 135.492,
}

STRUCT_REF = {
    "n": 6, "L": 12, "C": 0.3333333, "LD": 2, "lam1A": 2.147899, "mlam1A": 1,
    "rho": 2.147899, "d": 0.147899, "no.scc": 2, "no.scc.big": 1, "pscc": 0.8333333,
}


@pytest.fixture(scope="module")
def oyster():
    return ena.load_example("oyster_reef")


def test_model_is_balanced(oyster):
    assert oyster.is_balanced()


def test_integral_matrix_matches_enar(oyster):
    res = ena.flow_analysis(oyster)
    np.testing.assert_allclose(res.N, N_REF, rtol=REL, atol=5e-8)


@pytest.mark.parametrize("key", sorted(FLOW_REF))
def test_flow_statistics_match_enar(oyster, key):
    got = ena.flow_analysis(oyster).stats[key]
    assert got == pytest.approx(FLOW_REF[key], rel=REL, abs=5e-7)


@pytest.mark.parametrize("key", sorted(ASC_REF))
def test_ascendency_matches_enar(oyster, key):
    got = ena.ascendency(oyster)[key]
    assert got == pytest.approx(ASC_REF[key], rel=REL, abs=5e-6)


@pytest.mark.parametrize("key", sorted(STRUCT_REF))
def test_structure_matches_enar(oyster, key):
    got = ena.structure_analysis(oyster)[key]
    assert got == pytest.approx(STRUCT_REF[key], rel=REL, abs=5e-7)


def test_cycling_matches_original_publication(oyster):
    # Dame and Patten (1981) report in their abstract that approximately
    # 11 percent of the energy moving through the reef is cycled.
    assert ena.flow_analysis(oyster).stats["FCI"] == pytest.approx(0.11, abs=0.005)
