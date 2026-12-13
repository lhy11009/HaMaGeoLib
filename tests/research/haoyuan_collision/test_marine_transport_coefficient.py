"""Shared marine transport coefficient and case-name coverage."""
import pytest

from hamageolib.research.haoyuan_collision0.config import CaseNameFromVariables, FastScapeRule


def apply_marine(**options):
    config = {"include_fastscape": True, "include_marine_component": True,
              "sand_transport_coefficient": 12.0, "silt_transport_coefficient": 45.0,
              **options}
    rule = FastScapeRule()
    rule.add_default(config)
    prm = {"Mesh deformation": {"Free surface": {}, "Diffusion": {}}}
    rule.apply(config, prm, {}, {"total_refinement": 8})
    return prm["Mesh deformation"]["Fastscape"]["Marine parameters"]


@pytest.mark.parametrize("value", [0.0, 30.0])
def test_shared_coefficient_overrides_both(value):
    marine = apply_marine(marine_transport_coefficient=value)
    assert float(marine["Sand transport coefficient"]) == value
    assert float(marine["Silt transport coefficient"]) == value


def test_unset_coefficient_preserves_separate_values():
    marine = apply_marine()
    assert marine["Sand transport coefficient"] == "12.0"
    assert marine["Silt transport coefficient"] == "45.0"
    assert FastScapeRule.defaults["marine_transport_coefficient"] is None


@pytest.mark.parametrize("value", [-1., float("nan"), float("inf")])
def test_invalid_shared_coefficient(value):
    with pytest.raises(ValueError, match="marine_transport_coefficient"):
        apply_marine(marine_transport_coefficient=value)


@pytest.mark.parametrize("value,enabled,keys,expected", [
    (30., True, ["marine_transport_coefficient"], "C_MTC3.00e+01"),
    (0., True, ["marine_transport_coefficient"], "C_MTC0.00e+00"),
    (None, True, ["marine_transport_coefficient"], "C"),
    (30., False, ["marine_transport_coefficient"], "C"),
    (30., True, [], "C"),
])
def test_shared_coefficient_name(value, enabled, keys, expected):
    variables = {"weak_layer_rheology_scheme": "low friction", "customize_corner": False,
                 "customize_corner_viscosity": 0., "include_fastscape": True,
                 "include_marine_component": enabled, "marine_transport_coefficient": value,
                 "include_initial_topography": False, "include_initial_topograph_filepath": "",
                 "include_initial_isostacy": False}
    assert CaseNameFromVariables(variables, prefix="C", use_all=False, use_keys=keys) == expected
