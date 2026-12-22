"""Check aligned budget arrays, adjacent changes, and plot conventions."""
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
    namespace = {'np': np}
    run_cell('budget-comparison-function', namespace)
    return namespace['compare_budgets']


def arrays():
    return np.array([0.,1.1,2.3])*1e6, np.array([0.,10.,7.]), np.array([0.,4.,6.])


def test_signed_adjacent_changes_and_first_row():
    gaps,ratios,da,df,dg,dr = comparison_function()(*arrays())
    np.testing.assert_allclose(gaps,[0.,6.,1.])
    assert np.isnan(ratios[0])
    np.testing.assert_allclose(da[1:],[10.,-3.])
    np.testing.assert_allclose(df[1:],[4.,2.])
    np.testing.assert_allclose(dg[1:],[6.,-5.])
    np.testing.assert_allclose(dr[1:],[2.5,-1.5])
    assert all(np.isnan(value[0]) for value in [da,df,dg,dr])
    assert np.nansum(da)==7.
    assert np.nansum(df)==6.


def test_near_zero_changes():
    times,aspect,_=arrays()
    result=comparison_function()(times,aspect,np.full(3,.001))
    assert np.isnan(result[1]).all()
    assert np.isnan(result[-1]).all()


@pytest.mark.parametrize('times,aspect,fastscape', [
    ([0.,0.],[1.,2.],[1.,2.]),
    ([1.,0.],[1.,2.],[1.,2.]),
    ([0.,1.],[1.],[1.,2.]),
    ([0.,np.nan],[1.,2.],[1.,2.]),
    ([],[],[]),
    ([[0.,1.]],[[1.,2.]],[[1.,2.]]),
])
def test_invalid_or_misaligned_arrays(times,aspect,fastscape):
    with pytest.raises(ValueError):comparison_function()(times,aspect,fastscape)


def test_single_sample_has_no_change():
    result=comparison_function()([0.],[2.],[1.])
    assert result[0][0]==1.
    assert result[1][0]==2.
    assert all(np.isnan(value[0]) for value in result[2:])


def test_plot_styles_time_colors_and_rc_restoration(monkeypatch, tmp_path, capsys):
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba
    monkeypatch.setattr(plt, 'show', lambda: None)
    before = plt.rcParams.copy()
    namespace = {'np': np, 'pd': pd, 'Path': Path, 'case_directory': tmp_path,
                 'stage_tag': None, 'sediment_field': 'sediment1',
                 'target_times_years': np.array([0.,1.,2.])*1e6,
                 'actual_times_years': arrays()[0], 'time_steps': np.array([0,10,20]),
                 'aspect_budgets_km2': arrays()[1], 'fastscape_budgets_km2': arrays()[2],
                 'display': lambda value: None}
    run_cell('budget-diagnostics-settings', namespace)
    run_cell('budget-comparison-function', namespace)
    run_cell('budget-comparison-tables', namespace)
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
