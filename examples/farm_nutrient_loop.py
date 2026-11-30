"""Nitrogen flows on a mixed farm, drawn as a network and analyzed.

All values are synthetic, in kg of nitrogen per year, chosen so that every
compartment balances. They describe no real farm.
"""
import enaflow as ena

TRANSFERS = [
    ("external", "soil", 80.0),        # fertilizer
    ("external", "livestock", 40.0),   # purchased feed
    ("soil", "crop", 120.0),           # uptake
    ("crop", "livestock", 60.0),       # home-grown feed
    ("crop", "soil", 20.0),            # residues
    ("livestock", "manure store", 70.0),
    ("manure store", "soil", 60.0),    # manure spread
    ("crop", "external", 40.0),        # crops sold
    ("livestock", "external", 30.0),   # animal products sold
    ("manure store", "atmosphere", 10.0),  # storage losses
    ("soil", "atmosphere", 40.0),      # leaching and gas losses
]

model = ena.from_transfers(TRANSFERS, respiration_sinks=["atmosphere"])
assert model.imbalance_percent().max() == 0
stats = ena.flow_analysis(model).stats
print(f"boundary input            {stats['Boundary']:.0f} kg N/yr")
print(f"total system throughflow  {stats['TST']:.0f} kg N/yr")
print(f"Finn cycling index        {stats['FCI']:.3f}")
print(f"average path length       {stats['APL']:.2f}")
sold = model.export.sum()
print(f"nitrogen use efficiency   {sold / stats['Boundary']:.2f} (nitrogen sold / nitrogen brought in)")
print()
print(ena.to_dot(model))
