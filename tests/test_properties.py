"""Internal consistency checks that hold for any steady-state model."""
import numpy as np
import pytest

import enaflow as ena


def random_balanced_model(seed: int, n: int = 7) -> ena.Model:
    rng = np.random.default_rng(seed)
    F = rng.uniform(0, 10, (n, n)) * (rng.uniform(size=(n, n)) < 0.4)
    np.fill_diagonal(F, 0.0)
    z = rng.uniform(1, 20, n)
    # Choose outputs so that each compartment balances; raise inputs where needed.
    need = F.sum(axis=1) - F.sum(axis=0)
    z = np.maximum(z, need + 1.0)
    y = z + F.sum(axis=0) - F.sum(axis=1)
    return ena.Model([f"c{i}" for i in range(n)], F, input=z, respiration=y)


@pytest.mark.parametrize("seed", range(10))
def test_throughflow_identities(seed):
    m = random_balanced_model(seed)
    res = ena.flow_analysis(m)
    np.testing.assert_allclose(m.throughflow_in, m.throughflow_out, rtol=1e-12)
    # T = z N (output oriented) and T = NP y (input oriented)
    np.testing.assert_allclose(m.input @ res.N, res.T, rtol=1e-10)
    np.testing.assert_allclose(res.NP @ m.output, res.T, rtol=1e-10)


@pytest.mark.parametrize("seed", range(10))
def test_flow_partitions(seed):
    m = random_balanced_model(seed)
    s = ena.flow_analysis(m).stats
    assert s["BFI"] + s["DFI"] + s["IFI"] == pytest.approx(1.0, rel=1e-10)
    assert s["mode0.F"] + s["mode1.F"] + s["mode2.F"] == pytest.approx(s["TST"], rel=1e-10)
    assert s["mode2.F"] / s["TST"] == pytest.approx(s["FCI"], rel=1e-10)
    assert 0.0 <= s["FCI"] < 1.0


@pytest.mark.parametrize("seed", range(10))
def test_ascendency_identities(seed):
    m = random_balanced_model(seed)
    a = ena.ascendency(m)
    assert a["ASC"] + a["OH"] == pytest.approx(a["CAP"], rel=1e-10)
    assert 0.0 <= a["ASC.CAP"] <= 1.0
    for part in ("A", "OH", "CAP"):
        total = sum(a[f"{part}.{k}"] for k in ("input", "internal", "export", "respiration"))
        key = {"A": "ASC", "OH": "OH", "CAP": "CAP"}[part]
        assert total == pytest.approx(a[key], rel=1e-10)


def test_straight_chain_has_no_cycling():
    m = ena.Model(["a", "b", "c"], [[0, 5, 0], [0, 0, 3], [0, 0, 0]],
                  input=[5, 0, 0], respiration=[0, 2, 3])
    s = ena.flow_analysis(m).stats
    assert s["FCI"] == pytest.approx(0.0, abs=1e-12)
    assert ena.structure_analysis(m)["no.scc.big"] == 0


def test_unbalanced_model_is_rejected():
    m = ena.Model(["a", "b"], [[0, 5], [0, 0]], input=[10, 0], respiration=[0, 5])
    with pytest.raises(ena.UnbalancedModelError):
        ena.flow_analysis(m)


def test_json_round_trip(tmp_path):
    m = ena.load_example()
    p = tmp_path / "m.json"
    m.to_json(p)
    m2 = ena.Model.from_json(p)
    np.testing.assert_array_equal(m.flow, m2.flow)
    assert m2.names == m.names


def test_residence_time():
    m = ena.load_example()
    np.testing.assert_allclose(ena.residence_time(m) * ena.turnover_rate(m), 1.0)


def test_input_validation():
    with pytest.raises(ValueError):
        ena.Model(["a", "a"], [[0, 1], [0, 0]])
    with pytest.raises(ValueError):
        ena.Model(["a", "b"], [[0, -1], [0, 0]])
