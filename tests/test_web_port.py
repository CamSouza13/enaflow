"""Cross-check the JavaScript port against the Python implementation."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import enaflow as ena
from test_properties import random_balanced_model

WEB = Path(__file__).resolve().parent.parent / "web"
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")

SCRIPT = """
const E = require(process.argv[1]); const m = JSON.parse(process.argv[2]);
const f = E.flowAnalysis(m);
console.log(JSON.stringify({stats: f.stats, N: f.N, NP: f.NP, G: f.G, T: f.T, asc: E.ascendency(m), str: E.structure(m),
  rt: m.storage ? E.residenceTime(m) : null}));
"""


def run_js(model: ena.Model) -> dict:
    out = subprocess.run(["node", "-e", SCRIPT, str(WEB / "enaflow.js"), json.dumps(model.to_dict())],
                         capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(out.stderr)
    return json.loads(out.stdout)


def models():
    yield "oyster", ena.load_example()
    for seed in range(25):
        yield f"random{seed}", random_balanced_model(seed)


@pytest.mark.parametrize("name, model", list(models()), ids=[n for n, _ in models()])
def test_port_matches_python(name, model):
    js = run_js(model)
    py = ena.flow_analysis(model)
    np.testing.assert_allclose(js["N"], py.N, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(js["NP"], py.NP, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(js["G"], py.G, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(js["T"], py.T, rtol=1e-12)
    for key, value in py.stats.items():
        assert js["stats"][key] == pytest.approx(value, rel=1e-9, abs=1e-12), key
    for key, value in ena.ascendency(model).items():
        assert js["asc"][key] == pytest.approx(value, rel=1e-9, abs=1e-9), key
    py_struct = ena.structure_analysis(model)
    for key, value in js["str"].items():
        assert value == pytest.approx(py_struct[key], rel=1e-7, abs=1e-9), key


def test_residence_time_matches_python():
    model = ena.load_example()
    np.testing.assert_allclose(run_js(model)["rt"], ena.residence_time(model), rtol=1e-12)


def test_unbalanced_model_is_rejected():
    bad = ena.Model(["a", "b"], [[0, 5], [0, 0]], input=[10, 0], respiration=[0, 5])
    with pytest.raises(RuntimeError, match="steady state"):
        run_js(bad)
