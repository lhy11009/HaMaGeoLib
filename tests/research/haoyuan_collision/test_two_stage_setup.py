"""Exercise two-stage configuration using a portable snapshot of a real case."""

import copy
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from hamageolib.research.haoyuan_collision0.config import CaseNameFromVariables, TwoStageRule
from hamageolib.utils.aspect.config_engine import RuleEngine
from hamageolib.utils.aspect.io import parse_parameters_to_dict, save_parameters_from_dict
from hamageolib.utils.aspect.io import parse_composition_entry


FIXTURE = Path(__file__).resolve().parents[2] / "fixtures/research/haoyuan_collision/test_two_stage_setup"
ADDITIONAL_UC = "second_stage_additional_upper_crust_scaling_factor"
ADDITIONAL_LC = "second_stage_additional_lower_crust_scaling_factor"
SEDIMENT_PREFACTORS = "second_stage_sediments_use_upper_crust_prefactors"


@pytest.fixture
def two_stage_case(tmp_path):
    # CASE_OPTIONS creates plotting directories; keep the committed fixture pristine.
    case_dir = tmp_path / "base_case"
    shutil.copytree(FIXTURE / "base_case", case_dir)
    config = json.loads((FIXTURE / "current.json").read_text())
    config["two_stage_base_case"] = str(case_dir)
    with (case_dir / "case.prm").open() as stream:
        prm = parse_parameters_to_dict(stream, format_entry=True)
    wb = json.loads((case_dir / "case.wb").read_text())
    context = {"domain_depth": float(prm["Geometry model"]["Box"]["Y extent"])}
    rule = TwoStageRule()
    rule.add_default(config)
    return rule, config, prm, wb, context, case_dir


@pytest.mark.parametrize("factor", [1., 0.1])
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("direct_time", [False, True])
def test_second_stage_sediment_prefactors_are_opt_in(two_stage_case, factor, enabled, direct_time):
    rule, config, prm, wb, context, case_dir = two_stage_case
    assert config[SEDIMENT_PREFACTORS] is False
    config.update({SEDIMENT_PREFACTORS: enabled, ADDITIONAL_UC: factor})
    if direct_time:
        config.update(second_stage_start_time=14e6, second_stage_earliest_time=None,
                      second_stage_sp_velocity=0.03)
    entries = ["Prefactors for dislocation creep", "Prefactors for diffusion creep"]
    vp = prm["Material model"]["Visco Plastic"]
    vp[entries[1]] = vp[entries[1]].replace("crust_upper: 1e-50|5.2637e-18", "crust_upper: 2e-21|5.2637e-18")
    before = {key: parse_composition_entry(vp[key]) for key in entries}
    base_bytes = (case_dir / "case.prm").read_bytes()
    rule.apply(config, prm, wb, context)
    for key in entries:
        values = parse_composition_entry(vp[key])
        for name in ("sediment", "sediment1"):
            assert values[name][0] == (values["crust_upper"][0] if enabled else before[key][name][0])
            assert values[name][1:] == before[key][name][1:]
    assert (case_dir / "case.prm").read_bytes() == base_bytes


@pytest.mark.parametrize("factor", [1., 0.1, 10.])
@pytest.mark.parametrize("scalar", [False, True])
@pytest.mark.parametrize("direct_time", [False, True])
@pytest.mark.parametrize("crust, option", [("crust_upper", ADDITIONAL_UC), ("crust_lower", ADDITIONAL_LC)])
def test_second_stage_additional_crust_scaling(two_stage_case, factor, scalar, direct_time, crust, option):
    rule, config, prm, wb, context, case_dir = two_stage_case
    assert config[option] == 1.
    config[option] = factor
    if direct_time:
        config.update(second_stage_start_time=14e6, second_stage_earliest_time=None,
                      second_stage_sp_velocity=0.03)
    vp = prm["Material model"]["Visco Plastic"]
    entry = "Prefactors for dislocation creep"
    if scalar:
        value = "8.57e-28" if crust == "crust_upper" else "7.13e-18"
        vp[entry] = vp[entry].replace(f"{crust}: {value}|1e-50", f"{crust}: {value}")
    original_vp = copy.deepcopy(vp)
    original_mc = copy.deepcopy(prm["Material model"]["Multicomponent compressible"])
    base_bytes = (case_dir / "case.prm").read_bytes()
    rule.apply(config, prm, wb, context)
    before = parse_composition_entry(original_vp[entry])
    after = parse_composition_entry(vp[entry])
    for name, values in before.items():
        if name == crust:
            if scalar:
                assert after[name] == pytest.approx(values / factor, rel=1e-5, abs=0.)
            else:
                assert after[name][0] == pytest.approx(values[0] / factor, rel=1e-5, abs=0.)
                assert after[name][1:] == values[1:]
        else:
            assert after[name] == values
    for key in original_vp:
        if key != entry:
            assert vp[key] == original_vp[key]
    if factor == 1.:
        assert vp == original_vp
    assert prm["Material model"]["Multicomponent compressible"] == original_mc
    assert (case_dir / "case.prm").read_bytes() == base_bytes


@pytest.mark.parametrize("crust, option, initial", [("crust_upper", ADDITIONAL_UC, "8.57e-28"),
                                                 ("crust_lower", ADDITIONAL_LC, "7.13e-18")])
def test_additional_scaling_preserves_deeper_phase_laws(two_stage_case, crust, option, initial):
    rule, config, prm, wb, context, _ = two_stage_case
    config[option] = 0.1
    entry = "Prefactors for dislocation creep"
    vp = prm["Material model"]["Visco Plastic"]
    vp[entry] = vp[entry].replace(f"{crust}: {initial}|1e-50",
                                 f"{crust}: {initial}|{initial}|1e-50|3e-20")
    rule.apply(config, prm, wb, context)
    values = parse_composition_entry(vp[entry])[crust]
    assert values[:2] == pytest.approx([float(initial) / 0.1] * 2, rel=1e-5, abs=0.)
    assert values[2:] == [1e-50, 3e-20]


@pytest.mark.parametrize("factor", [0., -1., float("nan"), float("inf")])
@pytest.mark.parametrize("option", [ADDITIONAL_UC, ADDITIONAL_LC])
def test_invalid_second_stage_crust_scaling(two_stage_case, factor, option):
    rule, config, prm, wb, context, _ = two_stage_case
    config[option] = factor
    original = copy.deepcopy(prm)
    with pytest.raises(ValueError, match=option):
        rule.apply(config, prm, wb, context)
    assert prm == original


@pytest.mark.parametrize("factor, suffix", [(None, ""), (1., ""), (0.1, "_UCa1.00e-01"), (10., "_UCa1.00e+01")])
@pytest.mark.parametrize("option", [ADDITIONAL_UC, ADDITIONAL_LC])
def test_additional_crust_stage_tag(factor, suffix, option):
    from hamageolib.research.haoyuan_collision0.config import TwoStageNameFromVariables
    variables = {"second_stage_start_time": 20e6}
    if factor is not None:
        variables[option] = factor
    if option == ADDITIONAL_LC:
        suffix = suffix.replace("UCa", "LCa")
    assert TwoStageNameFromVariables(variables) == "St20.0Ma" + suffix
    assert TwoStageNameFromVariables(variables, use_all=False, use_keys=["second_stage_start_time"]) == "St20.0Ma"


def test_upper_and_lower_crust_scale_independently(two_stage_case):
    from hamageolib.research.haoyuan_collision0.config import TwoStageNameFromVariables
    rule, config, prm, wb, context, _ = two_stage_case
    config.update({ADDITIONAL_UC: 0.1, ADDITIONAL_LC: 10.})
    rule.apply(config, prm, wb, context)
    values = parse_composition_entry(prm["Material model"]["Visco Plastic"]["Prefactors for dislocation creep"])
    assert values["crust_upper"][0] == pytest.approx(8.57e-27, rel=1e-5, abs=0.)
    assert values["crust_lower"][0] == pytest.approx(7.13e-19, rel=1e-5, abs=0.)
    tag = TwoStageNameFromVariables(config, use_all=False, use_keys=[ADDITIONAL_UC, ADDITIONAL_LC])
    assert tag == "UCa1.00e-01_LCa1.00e+01"


@pytest.mark.parametrize("prescribe_y", [True, False])
@pytest.mark.parametrize("checkpointing_present", [True, False])
def test_two_stage_setup_from_case(two_stage_case, tmp_path, prescribe_y, checkpointing_present):
    rule, config, prm, wb, context, case_dir = two_stage_case
    config["second_stage_prescribe_y_motion"] = prescribe_y
    if not checkpointing_present:
        prm.pop("Checkpointing", None)
    original_wb = copy.deepcopy(wb)
    original_prm = copy.deepcopy(prm)

    rule.apply(config, prm, wb, context)

    prescribed = prm["Prescribed solution"]
    assert prescribed["List of model names"] == (
        original_prm["Prescribed solution"]["List of model names"] + ", velocity function"
    )
    expected = json.loads((FIXTURE / "expected_velocity.json").read_text())
    if not prescribe_y:
        indicator = expected["Indicator function"]
        indicator["Function expression"] = indicator["Function expression"].split(";")[0] + "; 0"
    assert prescribed["Velocity function"] == expected
    assert prm["Output directory"] == "output_1"
    expected_checkpointing = original_prm.get("Checkpointing", {}).copy()
    expected_checkpointing["Resume time"] = "16207888.72701"
    assert prm["Checkpointing"] == expected_checkpointing
    assert wb == original_wb
    unchanged = copy.deepcopy(prm)
    unchanged["Prescribed solution"] = original_prm["Prescribed solution"]
    unchanged["Output directory"] = original_prm["Output directory"]
    if checkpointing_present:
        unchanged["Checkpointing"] = original_prm["Checkpointing"]
    else:
        unchanged.pop("Checkpointing")
    assert unchanged == original_prm

    # Independent check of the selected real summary row and first-match behavior.
    summary = pd.read_csv(case_dir / "summary.csv")
    convergence = summary["sp_velocity"] - summary["ov_velocity"]
    matches = summary.loc[(summary["Time"] > 14e6) & ((convergence - 0.04).abs() < 0.001)]
    assert len(matches) > 1
    selected = matches.iloc[0]
    assert selected["Vtu step"] == 162
    assert selected["Time"] == pytest.approx(16207888.72701)
    assert float(prm["Checkpointing"]["Resume time"]) == selected["Time"]
    assert float(prm["Checkpointing"]["Resume time"]) > config["second_stage_earliest_time"]
    assert selected["sp_velocity"] == pytest.approx(0.0383175835013389)
    assert selected["ov_velocity"] == pytest.approx(-0.0022147244308143)
    assert selected["trench_center_50"] == pytest.approx(2964843.75)

    # Verify the generated ASPECT parameter file retains both function components.
    output = tmp_path / "second_stage.prm"
    with output.open("w") as stream:
        save_parameters_from_dict(stream, prm)
    with output.open() as stream:
        reloaded = parse_parameters_to_dict(stream, format_entry=True)
    assert reloaded["Prescribed solution"]["Velocity function"] == expected
    assert reloaded["Output directory"] == "output_1"
    assert reloaded["Checkpointing"] == expected_checkpointing


@pytest.mark.parametrize("overrides", [
    {"second_stage_convergence": 1.0},
    {"second_stage_earliest_time": 1e12},
])
def test_two_stage_setup_no_match(two_stage_case, overrides):
    rule, config, prm, wb, context, _ = two_stage_case
    config.update(overrides)
    before = copy.deepcopy(prm)
    with pytest.raises(ValueError, match="No matching value found"):
        rule.apply(config, prm, wb, context)
    assert prm == before


@pytest.mark.parametrize("sediment1_factor", [None, 0.02])
def test_two_stage_setup_disabled(sediment1_factor):
    rule = TwoStageRule()
    config = {}
    rule.add_default(config)
    config["second_stage_sediment1_friction_factor"] = sediment1_factor
    # No files or model dictionaries are needed when the base-case path is empty.
    prm, wb = {}, {}
    rule.apply(config, prm, wb, {})
    assert prm == {}
    assert wb == {}


@pytest.mark.parametrize("requested", [0.0, 14012345.6789])
@pytest.mark.parametrize("sp_velocity", [0.0, 0.0312345])
def test_two_stage_direct_time(two_stage_case, tmp_path, requested, sp_velocity):
    rule, config, prm, wb, context, case_dir = two_stage_case
    config.update(second_stage_start_time=requested, second_stage_earliest_time=None,
                  second_stage_sp_velocity=sp_velocity, second_stage_convergence=0.0478912)
    # Missing observed velocities must not prevent direct assignment.
    summary = pd.read_csv(case_dir / "summary.csv")
    summary.drop(columns=["sp_velocity", "ov_velocity"]).to_csv(case_dir / "summary.csv", index=False)
    # The rule engine calls add_default again; explicit None must survive it.
    RuleEngine([rule]).add_default(config)
    assert config["second_stage_earliest_time"] is None
    rule.apply(config, prm, wb, context)
    assert float(prm["Checkpointing"]["Resume time"]) == requested
    assert prm["Output directory"] == "output_1"
    velocity = prm["Prescribed solution"]["Velocity function"]
    def constants(section):
        return {key.strip(): float(value) for key, value in
                (entry.split("=") for entry in section["Function constants"].split(","))}
    indicator = constants(velocity["Indicator function"])
    assigned = constants(velocity["Function"])
    assert indicator["t0"] == requested
    assert assigned["vx"] == pytest.approx(sp_velocity)
    assert assigned["vx_ov"] == pytest.approx(sp_velocity - 0.0478912)
    assert assigned["vx"] - assigned["vx_ov"] == pytest.approx(0.0478912)
    nearest = summary.iloc[(summary["Time"] - requested).abs().argmin()]
    assert indicator["x2"] == pytest.approx(
        nearest["trench_center_50"] - config["second_stage_far_field_distance"], rel=0.005)
    assert assigned["x2"] == indicator["x2"]
    assert indicator["x2"] - indicator["x1"] == pytest.approx(
        config["second_stage_far_field_range"], rel=0.05)
    output = tmp_path / "direct.prm"
    with output.open("w") as stream:
        save_parameters_from_dict(stream, prm)
    with output.open() as stream:
        assert parse_parameters_to_dict(stream, format_entry=True) == prm


@pytest.mark.parametrize("start, earliest", [(14e6, 5e6), (None, None)])
def test_two_stage_time_options_are_exclusive(two_stage_case, start, earliest):
    rule, config, prm, wb, context, _ = two_stage_case
    config.update(second_stage_start_time=start, second_stage_earliest_time=earliest,
                  second_stage_sp_velocity=0.03)
    rule.add_default(config)
    before = copy.deepcopy(prm)
    with pytest.raises(ValueError, match="exactly one.*second_stage_start_time.*second_stage_earliest_time"):
        rule.apply(config, prm, wb, context)
    assert prm == before


def test_two_stage_direct_time_requires_sp_velocity(two_stage_case):
    rule, config, prm, wb, context, _ = two_stage_case
    config.update(second_stage_start_time=14e6, second_stage_earliest_time=None,
                  second_stage_sp_velocity=None)
    rule.add_default(config)
    with pytest.raises(ValueError, match="second_stage_sp_velocity"):
        rule.apply(config, prm, wb, context)


def test_two_stage_defaults_preserve_search_mode():
    config = {}
    TwoStageRule().add_default(config)
    assert config["second_stage_start_time"] is None
    assert config["second_stage_sp_velocity"] is None
    assert config["second_stage_earliest_time"] == 5e6


@pytest.mark.parametrize("direct, suffix", [(True, "St1.40e+07"), (False, "Et1.40e+07")])
def test_two_stage_case_name_time_modes(direct, suffix):
    variables = {
        "weak_layer_rheology_scheme": "low friction",
        "customize_corner": False, "customize_corner_viscosity": 0.0,
        "include_fastscape": False, "include_initial_topography": False,
        "include_initial_topograph_filepath": "", "include_initial_isostacy": False,
        "two_stage_base_case": "base_case",
        "second_stage_earliest_time": None if direct else 14e6,
        "second_stage_start_time": 14e6 if direct else None,
    }
    assert CaseNameFromVariables(
        variables, prefix="C", use_all=False,
        use_keys=["two_stage_base_case", "second_stage_earliest_time", "second_stage_start_time"],
    ) == "C_Two" + suffix


@pytest.mark.parametrize("variables, expected", [
    ({"second_stage_start_time": 2e6, "second_stage_convergence": 0.04,
      "second_stage_sp_velocity": 0.02}, "St2.0Ma_Cv4.00e-02_Sp2.00e-02"),
    ({"second_stage_start_time": 0.0, "second_stage_convergence": 0.04,
      "second_stage_sp_velocity": 0.0}, "St0.0Ma_Cv4.00e-02_Sp0.00e+00"),
    ({"second_stage_start_time": None, "second_stage_convergence": 0.04,
      "second_stage_sp_velocity": None}, "Cv4.00e-02"),
])
def test_two_stage_name_patterns(variables, expected):
    from hamageolib.research.haoyuan_collision0.config import TwoStageNameFromVariables
    assert TwoStageNameFromVariables(variables) == expected
    assert TwoStageNameFromVariables(variables, prefix="stage") == "stage_" + expected


def test_two_stage_name_selected_keys():
    from hamageolib.research.haoyuan_collision0.config import TwoStageNameFromVariables
    assert TwoStageNameFromVariables(
        {"second_stage_start_time": 2e6, "second_stage_convergence": 0.04},
        use_all=False, use_keys=["second_stage_start_time"],
    ) == "St2.0Ma"


def test_two_stage_notebook_named_outputs(tmp_path):
    import ast

    notebook = Path(__file__).resolve().parents[3] / "notebooks/research/haoyuan_collision/Collision_case_creation.ipynb"
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    source = "".join(next(c for c in cells if c.get("id") == "two-stage-creation")["source"])
    base = tmp_path / "base_case"
    shutil.copytree(FIXTURE / "base_case", base)
    # The copy script is planned without any checkpoint files on this machine.
    (base / "output/log.txt").write_text(
        "-- . version 3.2.0-pre\n"
        "*** Timestep 49:  t=900000 years, dt=10000 years\n"
        "*** Snapshot output/restart/00001/ created!\n"
        "*** Timestep 50:  t=1000000 years, dt=10000 years\n"
        "*** Timestep 99:  t=1900000 years, dt=10000 years\n"
        "*** Snapshot output/restart/00002/ created!\n"
        "*** Timestep 100:  t=2000000 years, dt=10000 years\n"
    )
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id == "is_create_two_stage_case":
                node.value = ast.Constant(True)
            elif node.targets[0].id == "two_stage_base_case":
                node.value = ast.Call(func=ast.Name(id="Path", ctx=ast.Load()),
                                      args=[ast.Constant(str(base))], keywords=[])
            elif node.targets[0].id == "two_stage_config":
                notebook_config = {ast.literal_eval(key): value
                                   for key, value in zip(node.value.keys, node.value.values)}
                unknown = set(notebook_config) - set(TwoStageRule.requires)
                assert not unknown, f"Unrecognized notebook options: {sorted(unknown)}"
                notebook_cheap_steps = ast.literal_eval(
                    notebook_config["second_stage_cheap_stokes_steps"])
                node.value = ast.parse(repr({
                    "two_stage_base_case": str(base), "second_stage_start_time": 2e6,
                    "second_stage_earliest_time": None, "second_stage_convergence": 0.04,
                    "second_stage_sp_velocity": 0.02,
                    "second_stage_cheap_stokes_steps": notebook_cheap_steps,
                }), mode="eval").body
    ast.fix_missing_locations(tree)
    namespace = {}
    exec(compile(tree, str(notebook), "exec"), namespace)
    name = "St2.0Ma_Cv4.00e-02_Sp2.00e-02"
    if "second_stage_far_field_range" in namespace["two_stage_use_keys_for_name"]:
        name += "_FFR5.00e+05"  # default range in the test's replacement config
    with (base / f"case_two_stage_{name}.prm").open() as stream:
        prm = parse_parameters_to_dict(stream, format_entry=True)
    assert prm["Output directory"] == f"output_{name}"
    if notebook_cheap_steps is not None:
        assert prm["Solver parameters"]["Stokes solver parameters"][
            "Number of cheap Stokes solver steps"] == str(notebook_cheap_steps)
    script = base / f"copy_restart_{name}.sh"
    assert script.is_file()
    assert f"output_{name}/restart" in script.read_text()
    assert "output/restart/00002" in script.read_text()
    assert not (base / "output/restart").exists()


@pytest.mark.parametrize("factor", [None, 0.0, 0.02, 1.0])
@pytest.mark.parametrize("direct_time", [False, True])
def test_second_stage_sediment1_plasticity(two_stage_case, factor, direct_time):
    import numpy as np
    rule, config, prm, wb, context, case_dir = two_stage_case
    assert config["second_stage_sediment1_friction_factor"] is None
    config["second_stage_sediment1_friction_factor"] = factor
    if direct_time:
        config.update(second_stage_start_time=14e6, second_stage_earliest_time=None,
                      second_stage_sp_velocity=0.03)
    material = prm["Material model"]["Visco Plastic"]
    before = copy.deepcopy(material)
    base_bytes = (case_dir / "case.prm").read_bytes()
    rule.apply(config, prm, wb, context)
    if factor is None:
        assert material == before
        return
    for entry in ("Angles of internal friction", "Cohesions"):
        original = parse_composition_entry(before[entry])
        expected = copy.deepcopy(original)
        background = original["background"][0]
        expected["sediment1"][0] = (
            np.degrees(np.arctan(factor * np.tan(np.radians(background))))
            if entry == "Angles of internal friction"
            else min(factor * background, original["crust_upper"][0])
        )
        after = parse_composition_entry(material[entry])
        for name in original:
            assert after[name] == pytest.approx(expected[name], rel=1e-4)
    for entry in before:
        if entry not in ("Angles of internal friction", "Cohesions"):
            assert material[entry] == before[entry]
    assert (case_dir / "case.prm").read_bytes() == base_bytes


@pytest.mark.parametrize("factor", [-1, float("nan"), float("inf"), "0.02", True])
def test_second_stage_sediment1_invalid_factor(two_stage_case, factor):
    rule, config, prm, wb, context, _ = two_stage_case
    config["second_stage_sediment1_friction_factor"] = factor
    before = copy.deepcopy(prm)
    with pytest.raises(ValueError, match="second_stage_sediment1_friction_factor"):
        rule.apply(config, prm, wb, context)
    assert prm == before


@pytest.mark.parametrize("missing", ["sediment1", "crust_upper"])
def test_second_stage_sediment1_requires_composition(two_stage_case, missing):
    rule, config, prm, wb, context, _ = two_stage_case
    config["second_stage_sediment1_friction_factor"] = 0.02
    material = prm["Material model"]["Visco Plastic"]
    material["Prefactors for dislocation creep"] = material[
        "Prefactors for dislocation creep"].replace(f"{missing}:", "other:")
    before = copy.deepcopy(prm)
    with pytest.raises(ValueError, match=missing):
        rule.apply(config, prm, wb, context)
    assert prm == before


def test_second_stage_sediment1_name():
    from hamageolib.research.haoyuan_collision0.config import TwoStageNameFromVariables
    variables = {"second_stage_start_time": 2e6, "second_stage_sediment1_friction_factor": 0.02}
    assert TwoStageNameFromVariables(variables) == "St2.0Ma_Sed1F2.00e-02"
    assert TwoStageNameFromVariables(variables, use_all=False,
                                    use_keys=["second_stage_start_time"]) == "St2.0Ma"


@pytest.mark.parametrize("factor", [0.1, 0.5, 2.0])
def test_second_stage_sediment1_cohesion_capped_at_upper_crust(two_stage_case, factor):
    rule, config, prm, wb, context, _ = two_stage_case
    config["second_stage_sediment1_friction_factor"] = factor
    material = prm["Material model"]["Visco Plastic"]
    from hamageolib.utils.aspect.io import format_composition_entry
    cohesion = parse_composition_entry(material["Cohesions"])
    cohesion["crust_upper"][0] = 7.123456e6
    material["Cohesions"] = format_composition_entry(cohesion)
    before = copy.deepcopy(cohesion)
    rule.apply(config, prm, wb, context)
    after = parse_composition_entry(material["Cohesions"])
    assert after["sediment1"][0] == pytest.approx(min(
        factor * before["background"][0], before["crust_upper"][0]))
    assert after["sediment1"][0] <= after["crust_upper"][0]
    assert after["sediment1"][1:] == before["sediment1"][1:]
    assert after["sediment"] == before["sediment"]


CHEAP_STOKES = "second_stage_cheap_stokes_steps"


@pytest.mark.parametrize("steps", [None, 0, 60, 300, 1000])
@pytest.mark.parametrize("direct_time", [False, True])
def test_second_stage_cheap_stokes_steps(two_stage_case, tmp_path, steps, direct_time):
    rule, config, prm, wb, context, case_dir = two_stage_case
    assert config[CHEAP_STOKES] is None
    config[CHEAP_STOKES] = steps
    if direct_time:
        config.update(second_stage_start_time=14e6, second_stage_earliest_time=None,
                      second_stage_sp_velocity=0.03)
    original_solver = copy.deepcopy(prm["Solver parameters"])
    original_material = copy.deepcopy(prm["Material model"])
    base_bytes = (case_dir / "case.prm").read_bytes()
    rule.apply(config, prm, wb, context)
    expected = copy.deepcopy(original_solver)
    if steps is not None:
        expected["Stokes solver parameters"]["Number of cheap Stokes solver steps"] = str(steps)
    assert prm["Solver parameters"] == expected
    assert prm["Material model"] == original_material
    assert (case_dir / "case.prm").read_bytes() == base_bytes
    path = tmp_path / "cheap_stokes.prm"
    with path.open("w") as stream:
        save_parameters_from_dict(stream, prm)
    with path.open() as stream:
        assert parse_parameters_to_dict(stream, format_entry=True)["Solver parameters"] == expected


@pytest.mark.parametrize("steps", [-1, 1.5, 60.0, True, "300", float("nan"), float("inf")])
def test_second_stage_cheap_stokes_steps_invalid(two_stage_case, steps):
    rule, config, prm, wb, context, _ = two_stage_case
    config[CHEAP_STOKES] = steps
    before = copy.deepcopy(prm)
    with pytest.raises(ValueError, match=CHEAP_STOKES):
        rule.apply(config, prm, wb, context)
    assert prm == before


def test_second_stage_cheap_stokes_steps_disabled():
    config = {CHEAP_STOKES: 300}
    rule = TwoStageRule()
    rule.add_default(config)
    prm = {}
    rule.apply(config, prm, {}, {})
    assert prm == {}


FASTSCAPE_FACTOR = "second_stage_fastscape_rate_factor"


@pytest.mark.parametrize("factor", [None, 0.0, 0.1, 1.0, 2.0])
@pytest.mark.parametrize("function_rate", [None, "delayed", "generic"])
@pytest.mark.parametrize("direct_time", [False, True])
def test_second_stage_fastscape_rates(two_stage_case, tmp_path, factor, function_rate, direct_time):
    rule, config, prm, wb, context, case_dir = two_stage_case
    assert config[FASTSCAPE_FACTOR] is None
    config[FASTSCAPE_FACTOR] = factor
    if direct_time:
        config.update(second_stage_start_time=14e6, second_stage_earliest_time=None,
                      second_stage_sp_velocity=0.03)
    fastscape = prm["Mesh deformation"]["Fastscape"]
    erosion = fastscape["Erosional parameters"]
    if function_rate is None:
        erosion["Use kf distribution function"] = "false"
        erosion["Bedrock river incision rate"] = "3e-7"
    elif function_rate == "generic":
        erosion["kf distribution function"]["Function expression"] = "IR0 + x"
    before = copy.deepcopy(prm)
    base_bytes = (case_dir / "case.prm").read_bytes()
    rule.apply(config, prm, wb, context)
    erosion = fastscape["Erosional parameters"]
    if factor is None or factor == 1:
        assert fastscape == before["Mesh deformation"]["Fastscape"]
    else:
        original = before["Mesh deformation"]["Fastscape"]["Erosional parameters"]
        assert float(erosion["Bedrock diffusivity"]) == pytest.approx(
            factor * float(original["Bedrock diffusivity"]))
        if function_rate is not None:
            function = erosion["kf distribution function"]
            original_function = original["kf distribution function"]
            if function_rate == "delayed":
                assert function["Function expression"] == original_function["Function expression"]
                t0, ir0 = function["Function constants"].split(",")
                assert t0 == "t0=1.00e+06"
                assert ir0.strip().startswith("IR0=")
                assert float(ir0.split("=")[1]) == pytest.approx(factor * 3e-7)
            else:
                assert function["Function expression"] == (
                    f"({original_function['Function expression']}) * {factor}")
                assert function["Function constants"] == original_function["Function constants"]
            assert function["Variable names"] == original_function["Variable names"]
        else:
            assert float(erosion["Bedrock river incision rate"]) == pytest.approx(factor * 3e-7)
            assert erosion["kf distribution function"] == original["kf distribution function"]
        assert fastscape["Marine parameters"] == before["Mesh deformation"]["Fastscape"]["Marine parameters"]
        for entry in original:
            if entry not in ("Bedrock diffusivity", "Bedrock river incision rate", "kf distribution function"):
                assert erosion[entry] == original[entry]
    assert prm["Material model"] == before["Material model"]
    assert (case_dir / "case.prm").read_bytes() == base_bytes
    path = tmp_path / "scaled_fastscape.prm"
    with path.open("w") as stream:
        save_parameters_from_dict(stream, prm)
    with path.open() as stream:
        assert parse_parameters_to_dict(stream, format_entry=True)["Mesh deformation"] == prm["Mesh deformation"]


@pytest.mark.parametrize("factor", [-1, float("nan"), float("inf"), True, "0.1"])
def test_second_stage_fastscape_invalid_factor(two_stage_case, factor):
    rule, config, prm, wb, context, _ = two_stage_case
    config[FASTSCAPE_FACTOR] = factor
    before = copy.deepcopy(prm)
    with pytest.raises(ValueError, match=FASTSCAPE_FACTOR):
        rule.apply(config, prm, wb, context)
    assert prm == before


def test_second_stage_fastscape_requires_fastscape(two_stage_case):
    rule, config, prm, wb, context, _ = two_stage_case
    config[FASTSCAPE_FACTOR] = 0.1
    prm["Mesh deformation"].pop("Fastscape")
    before = copy.deepcopy(prm)
    with pytest.raises(ValueError, match="Fastscape"):
        rule.apply(config, prm, wb, context)
    assert prm == before


def test_second_stage_fastscape_scaling_disabled():
    rule = TwoStageRule()
    config = {FASTSCAPE_FACTOR: 0.1}
    rule.add_default(config)
    prm = {}
    rule.apply(config, prm, {}, {})
    assert prm == {}


def test_second_stage_fastscape_name():
    from hamageolib.research.haoyuan_collision0.config import TwoStageNameFromVariables
    assert TwoStageNameFromVariables({FASTSCAPE_FACTOR: 0.1}) == "FSr1.00e-01"
    assert TwoStageNameFromVariables({FASTSCAPE_FACTOR: None}) == ""
    assert TwoStageNameFromVariables({FASTSCAPE_FACTOR: 0.1}, use_all=False) == ""


def test_second_stage_updates_inherited_initial_model_selectors(two_stage_case):
    rule, config, prm, wb, context, case_dir = two_stage_case
    for name in ['Initial temperature model', 'Initial composition model']:
        prm[name].pop('List of model names', None)
        prm[name]['Model name'] = 'world builder'
    rule.apply(config, prm, wb, context)
    for name in ['Initial temperature model', 'Initial composition model']:
        assert 'Model name' not in prm[name]
        assert prm[name]['List of model names'] == 'world builder'


@pytest.mark.parametrize("value,keys,expected", [
    (100e3, ["second_stage_far_field_range"], "FFR1.00e+05"),
    (500e3, ["second_stage_far_field_range"], "FFR5.00e+05"),
    (None, ["second_stage_far_field_range"], ""),
    (100e3, [], ""),
])
def test_two_stage_far_field_range_name(value, keys, expected):
    from hamageolib.research.haoyuan_collision0.config import TwoStageNameFromVariables
    variables = {"second_stage_far_field_range": value}
    assert TwoStageNameFromVariables(variables, use_all=False, use_keys=keys) == expected
    if value is not None:
        assert TwoStageNameFromVariables(variables) == f"FFR{value:.2e}"
