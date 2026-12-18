"""Configure where surface uplift and advection are handled."""
import pytest

from hamageolib.research.haoyuan_collision0.config import FastScapeRule


@pytest.mark.parametrize("value", [None, True, False])
def test_fastscape_uplift_and_advection(value):
    config = {"include_fastscape": True}
    if value is not None:
        config["uplift_and_advect_with_fastscape"] = value
    rule = FastScapeRule()
    rule.add_default(config)
    assert config["uplift_and_advect_with_fastscape"] is (True if value is None else value)
    prm = {"Mesh deformation": {"Free surface": {}, "Diffusion": {}}}
    rule.apply(config, prm, {}, {"total_refinement": 8})
    fastscape = prm["Mesh deformation"]["Fastscape"]
    # ASPECT defaults this parameter to true if omitted.
    assert fastscape.get("Uplift and advect with fastscape", "true") == (
        "false" if value is False else "true")


def test_advection_option_does_not_enable_fastscape():
    config = {"uplift_and_advect_with_fastscape": False}
    rule = FastScapeRule()
    rule.add_default(config)
    prm = {"Mesh deformation": {"Diffusion": {}}}
    rule.apply(config, prm, {}, {})
    assert "Fastscape" not in prm.get("Mesh deformation", {})
