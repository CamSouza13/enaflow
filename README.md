# enaflow

Flow-based Ecological Network Analysis (ENA) in Python.

`enaflow` analyzes steady-state compartment models of energy or matter flow. It computes throughflow (input-output) analysis, Ulanowicz's information indices, and structural statistics. The conventions follow the R package enaR (Borrett and Lau 2014), so results can be compared directly.

Status: version 0.1.0. Not yet published to PyPI. No distribution named `enaflow` existed on PyPI on 2026-11-29.

## Install

```
pip install -e ".[test]"
pytest
```

Requires Python 3.10 or later, NumPy, and SciPy.

## Use

```python
import enaflow as ena

model = ena.load_example("oyster_reef")      # Dame and Patten (1981)
flow = ena.flow_analysis(model)

flow.stats["FCI"]     # Finn cycling index
flow.stats["APL"]     # average path length
flow.N                # integral flow intensities

ena.ascendency(model)["ASC.CAP"]             # ascendency / capacity
ena.structure_analysis(model)["lam1A"]       # pathway proliferation rate
ena.residence_time(model)                    # storage / throughflow
```

Build a model from arrays. `flow[i][j]` is the flow from compartment `i` to compartment `j`.

```python
model = ena.Model(
    names=["plants", "detritus"],
    flow=[[0, 8], [0, 0]],
    input=[10, 0],
    respiration=[2, 8],
)
model.is_balanced()
```

A model can also be built from a list of transfers, and drawn:

```python
model = ena.from_transfers([("external", "soil", 80), ("soil", "crop", 120), ...],
                           respiration_sinks=["atmosphere"])
print(ena.to_dot(model))      # Graphviz text
```

`examples/farm_nutrient_loop.py` analyzes nitrogen flows on a synthetic mixed farm this way.

Analyses that assume steady state raise `UnbalancedModelError` when any compartment's inflow and outflow differ by 5 percent or more. Pass `balance_tol_percent=None` to skip the check.

## What is implemented

| Function | Output |
|---|---|
| `flow_analysis` | `T`, `G`, `GP`, `N`, `NP`; Boundary, TST, TSTp, APL, FCI, BFI, DFI, IFI, ID.F, ID.F.I, ID.F.O, HMG.I, HMG.O, AMP.I, AMP.O, mode0.F to mode4.F |
| `ascendency` | H, AMI, Hr, CAP, ASC, OH, ASC.CAP, OH.CAP, robustness, ELD, TD, and the input, internal, export, and respiration parts of ASC, OH, and CAP |
| `structure_analysis` | n, L, C, LD, lam1A, mlam1A, rho, d, no.scc, no.scc.big, pscc |
| `residence_time`, `turnover_rate` | per-compartment stock metrics |

## Validation

`tests/test_oyster_reference.py` compares 90 values for the Oyster Reef model against the output printed in the enaR articles "flow_simple" and "structure_simple" (https://seelab.github.io/enaR/articles/, retrieved 2026-11-29). This covers the full N matrix, all 20 flow statistics, all 23 ascendency values, and 11 structural statistics. All agree to the 7 significant digits printed there.

The computed Finn cycling index, 0.110, also matches the original publication. Dame and Patten (1981) report that approximately 11 percent of the energy moving through the reef is cycled.

`tests/test_properties.py` checks identities that hold for any steady-state model on randomly generated networks.

A second model, Cone Spring (Tilly 1968), is validated against sources independent of enaR in `tests/test_cone_spring_reference.py`. Total system throughput (42,445) and ascendency (56,725.48) match the program output printed in Ulanowicz (1986). TST (30,626), FCI (0.09), the indirect-to-direct ratio (1.02), and connectance (0.32) match the model table of "Evidence for the Dominance of Indirect Effects in 50 Trophically-Based Ecosystem Networks" (arXiv:1009.1841).

Development capacity needs care when comparing with older literature. Ulanowicz (1986) computed it from compartment throughputs and reported 93,171.56 for Cone Spring. enaR and `enaflow` compute it from individual flows, which gives 135,864.73 for the same network. The test reproduces the 1986 figure from the model data to confirm the flows.

Validation covers two empirical models. The other models distributed with enaR have not been compared, because R could not be installed in the build environment.

## Web app

`web/index.html` runs the analysis in a browser with no installation. Paste a flow matrix and boundary vectors, or load the Oyster Reef example. The page uses `web/enaflow.js`, a JavaScript port of the flow, ascendency, and structure functions. No data leaves the page.

`tests/test_web_port.py` runs the port under Node and compares it with the Python implementation on the Oyster Reef model and 25 random balanced networks. The port omits `mlam1A` and `rho`.

## Not implemented

Storage analysis, utility analysis, control analysis, environ analysis, mixed trophic impacts, model balancing algorithms, uncertainty analysis, and readers for the SCOR, WAND, and EwE file formats. The structural statistics `ppr` and `R` from enaR are also omitted.

## License and provenance

GPL-3.0-or-later. The implementation follows the conventions of enaR, which is GPL-3, and bundles the Oyster Reef model values from the enaR dataset.

## References

- Borrett, S. R., and M. K. Lau. 2014. enaR: An R package for Ecosystem Network Analysis. Methods in Ecology and Evolution 5:1206-1213.
- Dame, R. F., and B. C. Patten. 1981. Analysis of energy flows in an intertidal oyster reef. Marine Ecology Progress Series 5:115-124.
- Evidence for the Dominance of Indirect Effects in 50 Trophically-Based Ecosystem Networks. arXiv:1009.1841.
- Finn, J. T. 1976. Measures of ecosystem structure and function derived from analysis of flows. Journal of Theoretical Biology 56:363-380.
- Tilly, L. J. 1968. The structure and dynamics of Cone Spring. Ecological Monographs 38:169-197.
- Ulanowicz, R. E. 1986. Growth and Development: Ecosystems Phenomenology. Springer.
