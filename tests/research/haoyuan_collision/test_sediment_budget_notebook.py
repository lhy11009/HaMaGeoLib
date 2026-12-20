"""Check the sediment table, adjacent changes, and plot conventions."""
from pathlib import Path
import nbformat
import numpy as np
import pandas as pd
import pytest


NOTEBOOK = Path(__file__).resolve().parents[3] / 'notebooks/research/haoyuan_collision/sediment1_budget_thickness.ipynb'


def run_cell(cell_id, namespace):
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    cell = next(c for c in notebook.cells if c.id == cell_id)
    exec(compile(cell.source, str(NOTEBOOK), 'exec'), namespace)


def comparison_function():
    namespace = {'np': np, 'pd': pd}
    run_cell('budget-comparison-function', namespace)
    return namespace['compare_budgets']


def records():
    return pd.DataFrame({
        'target_Ma': [0., 1., 2.], 'actual_Ma': [0., 1.1, 2.3],
        'timestep': [0, 10, 20], 'fastscape_budget_km2': [0., 4., 6.],
        'aspect_sediment1_global_km2': [0., 10., 7.],
        'aspect_sediment_global_km2': [2., 3., 4.],
    })


def test_signed_adjacent_changes_and_first_row():
    table = comparison_function()(records(), 'sediment1')
    np.testing.assert_allclose(table.gap_km2, [0., 6., 1.])
    assert np.isnan(table.aspect_to_fastscape.iloc[0])
    np.testing.assert_allclose(table.aspect_change_km2.iloc[1:], [10., -3.])
    np.testing.assert_allclose(table.fastscape_change_km2.iloc[1:], [4., 2.])
    np.testing.assert_allclose(table.gap_change_km2.iloc[1:], [6., -5.])
    np.testing.assert_allclose(table.change_ratio.iloc[1:], [2.5, -1.5])
    for column in ['aspect_change_km2', 'fastscape_change_km2', 'gap_change_km2', 'change_ratio']:
        assert np.isnan(table[column].iloc[0])
    assert table.aspect_change_km2.sum() == 7.
    assert table.fastscape_change_km2.sum() == 6.
    np.testing.assert_allclose(table.actual_Ma, [0.,1.1,2.3])


def test_exact_field_name_selects_one_field():
    table = comparison_function()(records(), 'sediment')
    np.testing.assert_allclose(table.aspect_km2, [2.,3.,4.])
    with pytest.raises(KeyError):
        comparison_function()(records(), 'missing_sediment')


@pytest.mark.parametrize('field', [['sediment1'], '', ' sediment1', None])
def test_only_one_exact_field_name(field):
    with pytest.raises(ValueError, match='one exact'):
        comparison_function()(records(), field)


def test_near_zero_changes_and_unordered_records():
    data = records().iloc[::-1].copy()
    data['fastscape_budget_km2'] = 0.001
    table = comparison_function()(data, 'sediment1')
    assert table.aspect_to_fastscape.isna().all()
    assert table.change_ratio.isna().all()
    np.testing.assert_allclose(table.actual_Ma, [0.,1.1,2.3])


def test_duplicate_actual_time_is_rejected():
    data = records()
    data.loc[1, 'actual_Ma'] = 0.
    with pytest.raises(ValueError, match='distinct'):
        comparison_function()(data, 'sediment1')


def test_plot_styles_time_colors_and_rc_restoration(monkeypatch, tmp_path, capsys):
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba
    monkeypatch.setattr(plt, 'show', lambda: None)
    before = plt.rcParams.copy()
    namespace = {'np': np, 'pd': pd, 'Path': Path, 'case_directory': tmp_path,
                 'stage_tag': None, 'sediment_field': 'sediment1',
                 'budget_records': records(), 'target_times_years': np.array([0.,1.,2.])*1e6}
    run_cell('budget-diagnostics-settings', namespace)
    namespace['budget_comparison'] = comparison_function()(records(), 'sediment1')
    namespace['fastscape_profiles'] = {step: pd.DataFrame({
        'x':[0.,1.,2.], 'topography':[3.,4.,5.], 'basement':[1.,2.,3.], 'thickness':[2.,2.,2.]})
        for step in [0,10,20]}
    run_cell('budget-history-plots', namespace)
    lines = namespace['budget_axes'][0].lines
    assert lines[0].get_linestyle() == lines[1].get_linestyle()
    assert lines[0].get_marker() == lines[1].get_marker()
    assert lines[0].get_color() != lines[1].get_color()
    run_cell('budget-interval-plots', namespace)
    run_cell('budget-profile-plots', namespace)
    axes = namespace['profile_axes']
    cmap = plt.get_cmap('rainbow')
    for i,t in enumerate([0.,1.1,2.3]):
        expected = cmap(t/2.3)
        np.testing.assert_allclose(to_rgba(axes[0].lines[2*i].get_color()), expected)
        np.testing.assert_allclose(to_rgba(axes[0].lines[2*i+1].get_color()), expected)
        np.testing.assert_allclose(to_rgba(axes[1].lines[i].get_color()), expected)
    for key in ['font.family','font.size','lines.linewidth','pdf.fonttype','ps.fonttype']:
        assert plt.rcParams[key] == before[key]
    for stem in ['budget_history', 'budget_changes', 'fastscape_profiles']:
        for extension in ['png', 'pdf']:
            path = tmp_path / 'img' / f'sediment1_{stem}.{extension}'
            assert path.is_file() and path.stat().st_size > 0
    namespace['stage_tag'] = 'St20.0Ma'
    saved = namespace['save_budget_figure'](namespace['budget_figure'], 'budget_history')
    assert all(path.parent == tmp_path / 'img' for path in saved)
    assert all('_St20.0Ma.' in path.name for path in saved)
    output = capsys.readouterr().out
    for path in (tmp_path / 'img').iterdir():
        assert f'Saved figure: {path.resolve()}' in output
    for name in ['budget_figure','interval_figure','profile_figure']:
        plt.close(namespace[name])
