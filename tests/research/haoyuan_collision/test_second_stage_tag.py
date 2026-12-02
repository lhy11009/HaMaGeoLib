"""Keep post-processing inputs and outputs separate for each second-stage tag."""

import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from hamageolib.research.haoyuan_collision0 import post_process


TAG = "St2.0Ma_Cv4.00e-02_Sp2.00e-02"
FIXTURE = Path(__file__).parents[2] / "fixtures/research/haoyuan_collision/test_two_stage_setup/base_case"


def test_tagged_script_sources_follow_snapshot_stage(tmp_path):
    from hamageolib.research.haoyuan_collision0.case_options import CASE_OPTIONS_TWOD

    options = CASE_OPTIONS_TWOD.__new__(CASE_OPTIONS_TWOD)
    options.case_dir = str(tmp_path / "case")
    options.pp_dir = str(tmp_path / "postprocess")
    options.second_stage_tag = TAG
    options.pyvista_dir = str(Path(options.pp_dir) / f"pyvista_outputs_{TAG}")
    options.options = {"IMAGE_DIRECTORY": f"img_{TAG}"}
    options.summary_df = pd.DataFrame({
        "Vtu snapshot": [190, 200, 201], "Time step number": [2739, 2847, 2859],
    })
    options.visualization_df = pd.DataFrame({
        "Vtu step": [190, 200, 201], "Time step number": [2739, 2847, 2859],
        "Visualization file name": [
            "output/solution/solution-00190", "output/solution/solution-00200",
            f"output_{TAG}/solution/solution-00201",
        ],
    })
    # Switch back to an inherited snapshot after a second-stage snapshot too.
    for snapshot in [190, 200, 201, 190]:
        options.options["PYVISTA_DIRECTORY"] = options.pyvista_dir  # Interpret resets this.
        options.retrieve_visualization_file(snapshot)
        expected = Path(options.pp_dir) / (f"pyvista_outputs_{TAG}" if snapshot == 201 else "pyvista_outputs")
        options.read_contents(str(Path(__file__).parents[3] / "scripts/paraview_scripts/Collision0/collision0.py"))
        options.substitute()
        assert f'os.path.join("{expected}", "%05d/final_%05d.vtu"' in options.contents
        assert f'os.path.join("{expected}", "%05d/suture_%05d.vtp"' in options.contents
        assert f'os.path.join("{expected}", "%05d/pin_lines_%05d.vtp"' in options.contents
        assert options.options["IMAGE_DIRECTORY"] == f"img_{TAG}"


@pytest.mark.parametrize("tag", [None, TAG])
@pytest.mark.parametrize("profile_format", ["aspect", "pyvista_nested", "pyvista_flat"])
@pytest.mark.parametrize("plot_time, matched_time, inherited", [
    (1.995e6, 1.99e6, True), (1.995e6, 2e6, False),
    (2.001e6, 2.001e6, True), (3e6, 3e6, False),
])
def test_topography_routes_by_matched_stage(
    tmp_path, tag, plot_time, matched_time, inherited, profile_format
):
    from hamageolib.research.haoyuan_collision0.case_options import CASE_OPTIONS_TWOD

    summary = pd.DataFrame({"Vtu step": [0], "Vtu snapshot": [7], "Time": [matched_time], "Time step number": [42]})
    selected_output = tmp_path / (f"output_{tag}" if tag else "output")
    source_output = "output" if tag is None or inherited else f"output_{tag}"
    options = CASE_OPTIONS_TWOD.__new__(CASE_OPTIONS_TWOD)
    options.second_stage_tag = tag
    options.case_dir = str(tmp_path)
    options.pp_dir = str(tmp_path)
    options.pyvista_dir = str(tmp_path / ("pyvista_outputs" if tag is None else f"pyvista_outputs_{tag}"))
    options.output_dir = str(selected_output)
    options.idict = {"Checkpointing": {"Resume time": "2e6"}}
    options.summary_df = summary
    options.options = {}
    options.visualization_df = pd.DataFrame({
        "Vtu step": [7], "Time step number": [42],
        "Visualization file name": [f"{source_output}/solution/solution-00007"],
    })
    options.resample_visualization_df = lambda interval: summary
    # Distinct data in both locations detects accidental reads from either stage.
    for suffix, elevation in [("", 10.), (f"_{TAG}", 20.)]:
        if profile_format == "aspect":
            profile = tmp_path / f"output{suffix}" / "topography/topography.00042"
        else:
            directory = tmp_path / f"pyvista_outputs{suffix}"
            if profile_format == "pyvista_nested":
                directory /= "00007"
            profile = directory / "topography_00007.txt"
        profile.parent.mkdir(parents=True)
        np.savetxt(profile, [[0, 0, elevation], [1, 0, elevation]])
    x, topo = post_process.read_topography_data(str(tmp_path), options, plot_time)
    expected = 10. if tag is None or inherited else 20.
    np.testing.assert_array_equal(x, [0, 1])
    np.testing.assert_array_equal(topo, [expected, expected])


@pytest.mark.parametrize("tag", [None, TAG])
@pytest.mark.parametrize("one_step", [None, 0, 1])
def test_processing_reuses_first_stage_summary(tmp_path, monkeypatch, tag, one_step):
    from hamageolib.research.haoyuan_collision0.case_options import CASE_OPTIONS_TWOD

    options = CASE_OPTIONS_TWOD.__new__(CASE_OPTIONS_TWOD)
    options.second_stage_tag = tag
    options.idict = {"Checkpointing": {"Resume time": "2e6"}}
    options.pp_dir = str(tmp_path)
    options.summary_file = str(tmp_path / f"summary_{tag}.csv")
    options.summary_df = pd.DataFrame({
        "Vtu step": [0, 1, 2], "Time": [1e6, 2e6, 3e6],
        "slab_depth": [np.nan] * 3,
    })
    original = options.summary_df.copy()
    original["slab_depth"] = [10., 20., 30.]
    original["extra_diagnostic"] = [4., 5., 6.]
    original.to_csv(tmp_path / "summary.csv", index=False)
    source_bytes = (tmp_path / "summary.csv").read_bytes()
    options.get_pvtu_step = lambda step: step
    processed = []

    def process(case, step, opts, **kwargs):
        processed.append(step)
        return {"slab_depth": 99.}

    monkeypatch.setattr(post_process, "ProcessVtuFileTwoDStep", process)
    post_process.process_all_vtu_steps(str(tmp_path), options, one_vtu_step=one_step)
    selected = [0, 1, 2] if one_step is None else [one_step]
    assert processed == ([s for s in selected if s != 0] if tag else selected)
    if 0 in selected:
        assert options.summary_df.loc[0, "slab_depth"] == (10. if tag else 99.)
        if tag:
            assert options.summary_df.loc[0, "extra_diagnostic"] == 4.
    else:
        assert np.isnan(options.summary_df.loc[0, "slab_depth"])
    if one_step is None:
        assert options.summary_df.loc[1:, "slab_depth"].tolist() == [99., 99.]
    assert (tmp_path / "summary.csv").read_bytes() == source_bytes


@pytest.mark.parametrize("tag", [None, TAG])
def test_stage_case_options_and_summary(tmp_path, tag):
    case = tmp_path / "case"
    shutil.copytree(FIXTURE, case)
    suffix = "" if tag is None else f"_{tag}"
    output = case / f"output{suffix}"
    if tag is not None:
        shutil.copytree(case / "output", output)
        stats = output / "statistics"
        stats.write_text(stats.read_text().replace("output/", f"output_{tag}/"))
        shutil.copyfile(case / "case.prm", case / f"case_two_stage_{tag}.prm")
        tagged_prm = case / f"case_two_stage_{tag}.prm"
        tagged_prm.write_text(tagged_prm.read_text().replace(
            "set Output directory = output\n", f"set Output directory = output_{tag}\n"
        ))
        tagged_summary = pd.read_csv(case / "summary.csv")
        tagged_summary["sp_velocity"] = 123.0
        tagged_summary.to_csv(case / f"summary_{tag}.csv", index=False)
        original_summary = tagged_summary.copy()
        original_summary["Time"] += 1e10
        original_summary.to_csv(case / "summary.csv", index=False)
    options = post_process.prepare_case_option_2d(case, second_stage_tag=tag)
    assert options.output_dir == str(output)
    assert options.idict["Output directory"] == f"output{suffix}"
    assert options.img_dir == str(case / f"img{suffix}")
    assert options.pyvista_dir == str(case / f"pyvista_outputs{suffix}")
    assert options.summary_file == str(case / f"summary{suffix}.csv")
    assert options.paraview_dir == str(case / f"paraview_scripts{suffix}")
    assert Path(options.paraview_dir).is_dir()
    if tag is not None:
        assert (options.summary_df["sp_velocity"] == 123.0).all()
        # Interpret also loads a summary; it must not import the original stage.
        assert options.options["GRAPHICAL_TIMES"] == options.summary_df["Time"].tolist()
    (output / "topography").mkdir()
    np.savetxt(output / "topography/topography.00000", [[0, 0, 12], [1, 0, 14]])
    x, topo = post_process.read_topography_data(str(case), options, 0.)
    np.testing.assert_array_equal(topo, [12, 14])


@pytest.mark.parametrize("animation", [False, True])
def test_tagged_paraview_scripts(tmp_path, animation):
    saved = []
    options = SimpleNamespace(
        paraview_dir=str(tmp_path / f"paraview_scripts_{TAG}"), options={},
        get_pvtu_step=lambda step: step, read_contents=lambda *a: None,
        substitute=lambda: None, save=lambda path: saved.append(Path(path)) or path,
    )
    post_process.GenerateParaviewScript(
        str(tmp_path), options, ["collision0.py"], animation=animation, steps=[2]
    )
    expected = Path(options.paraview_dir)
    if animation:
        expected /= "00002"
    assert saved == [expected / "collision0.py"]


def test_notebook_stage_selection_has_no_legacy_flag():
    import json
    notebook = Path(__file__).parents[3] / "notebooks/research/haoyuan_collision/Collision.ipynb"
    sources = "\n".join("".join(c.get("source", [])) for c in json.loads(notebook.read_text(encoding="utf-8"))["cells"])
    assert "second_stage_tag = None" in sources
    assert TAG in sources
    for old in ("is_process_second_stage", "second_stage_outputs", "output_re", "img_1", "summary_1.csv", "pyvista_outputs_1"):
        assert old not in sources


@pytest.mark.parametrize("plot_name", ["plot_topography_trench_centered", "plot_topography_orogen"])
def test_tagged_suture_plot_reads_selected_stage(tmp_path, monkeypatch, plot_name):
    import pyvista as pv
    from matplotlib.figure import Figure
    from matplotlib import pyplot as plt

    summary = pd.DataFrame({
        "Time": [0.], "Vtu step": [0], "trench_center_50": [1000.],
        "suture_shallow_x": [1500.],
        "lower_plate_deformation": [0.], "upper_plate_deformation": [0.],
    })
    summary.attrs["Time between graphical output"] = 1e5
    directory = tmp_path / f"pyvista_outputs_{TAG}"
    (directory / "00000").mkdir(parents=True)
    pv.PolyData(np.array([[1500., 2000., 0.], [1600., 1000., 0.]])).save(
        directory / "00000/suture_00000.vtp"
    )
    options = SimpleNamespace(
        summary_df=summary, pyvista_dir=str(directory),
        options={"SEA_LEVEL": 0., "RIGHT": 2000.},
        resample_visualization_df=lambda interval: summary,
    )
    monkeypatch.setattr(post_process, "read_topography_data", lambda *a, **kw: (
        np.array([0., 1000., 2000.]), np.array([500., 1500., 2500.])
    ))
    figures = []
    monkeypatch.setattr(Figure, "savefig", lambda fig, *a, **kw: figures.append(fig))
    try:
        getattr(post_process, plot_name)(str(tmp_path), options, 0.)
        marker = 0. if plot_name == "plot_topography_orogen" else 0.5
        assert any(np.all(np.asarray(line.get_xdata()) == marker) for line in figures[0].axes[0].lines)
    finally:
        plt.close("all")
