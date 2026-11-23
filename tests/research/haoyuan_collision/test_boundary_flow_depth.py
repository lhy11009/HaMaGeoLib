"""Configure the shallow new-sediment boundary layer in meters."""
from copy import deepcopy

import pytest

from hamageolib.research.haoyuan_collision0.config import FastScapeRule


def parameters():
    return {
        "Mesh deformation": {"Free surface": {}, "Diffusion": {}},
        "Compositional fields": {"Names of fields": "sediment, MORB, crust_upper", "Number of fields": "3"},
        "Material model": {"Visco Plastic": {"Cohesions": "sediment: 1e6, MORB: 2e6, crust_upper: 3e6"}},
    }


@pytest.mark.parametrize("depth, expected", [(None, "10e3"), (10e3, "10e3"),
                                            (20e3, "20e3"), (20.5e3, "20.5e3")])
def test_boundary_flow_depth(depth, expected):
    config = {"include_fastscape": True, "include_boundary_flow": True,
              "add_erosion_sediment": True}
    if depth is not None:
        config["boundary_flow_depth"] = depth
    rule = FastScapeRule()
    rule.add_default(config)
    assert config["boundary_flow_depth"] == (10e3 if depth is None else depth)
    prm = parameters()
    rule.apply(config, prm, {}, {"total_refinement": 8, "domain_depth": 2000e3})
    boundary = prm["Boundary composition model"]
    assert boundary["Allow fixed composition on outflow boundaries"] == "true"
    assert boundary["Fixed composition boundary indicators"] == "top, bottom"
    assert boundary["List of model names"] == "function"
    assert boundary["Function"]["Function constants"] == f"Ymax = 2000e3, bd = {expected}"
    assert boundary["Function"]["Function expression"] == "0.0;0.0;0.0;((y > Ymax - bd)? 1.0: 0.0);"


@pytest.mark.parametrize("depth", [0., -1., float("nan"), float("inf"), 2001e3])
def test_invalid_boundary_flow_depth(depth):
    config = {"include_fastscape": True, "include_boundary_flow": True,
              "add_erosion_sediment": True, "boundary_flow_depth": depth}
    rule = FastScapeRule()
    rule.add_default(config)
    prm = parameters()
    original = deepcopy(prm)
    with pytest.raises(ValueError, match="boundary_flow_depth"):
        rule.apply(config, prm, {}, {"total_refinement": 8, "domain_depth": 2000e3})
    assert prm == original
