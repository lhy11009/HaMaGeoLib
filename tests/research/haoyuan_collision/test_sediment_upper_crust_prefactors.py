"""Explicit sediment creep-prefactor copying is independent of crust scaling."""
from copy import deepcopy

import pytest

from hamageolib.research.haoyuan_collision0.config import CaseNameFromVariables, TwoStageNameFromVariables
from hamageolib.utils.aspect.io import parse_composition_entry

OPTION = "sediments_use_upper_crust_prefactors"
STAGE_OPTION = "second_stage_sediments_use_upper_crust_prefactors"
ENTRIES = ["Prefactors for dislocation creep", "Prefactors for diffusion creep"]


@pytest.mark.parametrize("enabled", [None, False, True])
@pytest.mark.parametrize("sediment1", [False, True])
@pytest.mark.parametrize("scalar", [False, True])
def test_first_stage_prefactor_copy(enabled, sediment1, scalar):
    from hamageolib.research.haoyuan_collision0.config import SedimentCreepPrefactorsRule
    vp = {
        ENTRIES[0]: "crust_upper: 10|10|1e-50, sediment: 3|4|5, background: 8|9",
        ENTRIES[1]: "crust_upper: 20|20|9, sediment: 1e-50|1e-50|5, background: 6|7",
        "Cohesions": "sediment: 1e6", "Activation energies for dislocation creep": "223e3",
    }
    if sediment1:
        for entry in ENTRIES:
            vp[entry] += ", sediment1: 2|2|8"
    if scalar:
        vp[ENTRIES[0]] = vp[ENTRIES[0]].replace("crust_upper: 10|10|1e-50", "crust_upper: 10")
        vp[ENTRIES[1]] = vp[ENTRIES[1]].replace("crust_upper: 20|20|9", "crust_upper: 20")
        for entry in ENTRIES:
            vp[entry] = vp[entry].replace("sediment1: 2|2|8", "sediment1: 2")
    original = deepcopy(vp)
    prm = {"Material model": {"Visco Plastic": vp, "Multicomponent compressible": {"Reference densities": "2700"}}}
    config = {} if enabled is None else {OPTION: enabled}
    rule = SedimentCreepPrefactorsRule()
    rule.add_default(config)
    assert config[OPTION] is bool(enabled)
    rule.apply(config, prm, {}, {})
    if not enabled:
        assert vp == original
    for entry in ENTRIES:
        before, after = parse_composition_entry(original[entry]), parse_composition_entry(vp[entry])
        source = before["crust_upper"]
        source = source[0] if isinstance(source, list) else source
        for name, value in before.items():
            if enabled and name in ("sediment", "sediment1"):
                if isinstance(value, list):
                    assert after[name] == [source, *value[1:]]
                else:
                    assert after[name] == source
            else:
                assert after[name] == value
    assert vp["Cohesions"] == original["Cohesions"]
    assert vp["Activation energies for dislocation creep"] == original["Activation energies for dislocation creep"]
    assert prm["Material model"]["Multicomponent compressible"] == {"Reference densities": "2700"}


def test_prefactor_options_have_separate_case_tags():
    variables = {OPTION: True, "weak_layer_rheology_scheme": "low friction",
                 "customize_corner": False, "customize_corner_viscosity": 0.,
                 "include_fastscape": False, "include_initial_topography": False,
                 "include_initial_topograph_filepath": "", "include_initial_isostacy": False}
    assert CaseNameFromVariables(variables, prefix="C", use_all=False, use_keys=[OPTION]) == "C_SedUCA"
    assert CaseNameFromVariables(variables, prefix="C", use_all=False, use_keys=[]) == "C"
    assert TwoStageNameFromVariables({STAGE_OPTION: True}) == "SedUCA"
    assert TwoStageNameFromVariables({STAGE_OPTION: False}) == ""
    assert TwoStageNameFromVariables({STAGE_OPTION: True}, use_all=False, use_keys=[]) == ""


def test_invalid_copy_request_does_not_modify_material():
    from hamageolib.research.haoyuan_collision0.config import SedimentCreepPrefactorsRule
    prm = {"Material model": {"Visco Plastic": {ENTRIES[0]: "sediment: 1", ENTRIES[1]: "sediment: 2"}}}
    before = deepcopy(prm)
    with pytest.raises(ValueError, match="crust_upper"):
        SedimentCreepPrefactorsRule().apply({OPTION: True}, prm, {}, {})
    assert prm == before


def test_first_stage_copy_runs_after_erosion_sediment_creation():
    from hamageolib.research.haoyuan_collision0.config import FastScapeRule, SedimentCreepPrefactorsRule
    from hamageolib.utils.aspect.config_engine import Rule, RuleEngine

    class GeometryContext(Rule):
        def apply(self, config, prm_dict, wb_dict, context):
            context["total_refinement"] = 8

    prm = {
        "Mesh deformation": {"Free surface": {}, "Diffusion": {}},
        "Compositional fields": {"Names of fields": "sediment, crust_upper", "Number of fields": "2"},
        "Material model": {"Visco Plastic": {
            ENTRIES[0]: "sediment: 1|2|3, crust_upper: 10|1e-50",
            ENTRIES[1]: "sediment: 4|5|6, crust_upper: 20|7",
        }},
    }
    config = {OPTION: True, "include_fastscape": True, "add_erosion_sediment": True}
    engine = RuleEngine([GeometryContext(), FastScapeRule(), SedimentCreepPrefactorsRule()])
    engine.apply_all(config, prm, {})
    vp = prm["Material model"]["Visco Plastic"]
    for entry, expected in zip(ENTRIES, [[10., 2., 3.], [20., 5., 6.]]):
        values = parse_composition_entry(vp[entry])
        assert values["sediment"] == values["sediment1"] == expected
