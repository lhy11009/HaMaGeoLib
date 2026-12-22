"""Read matched ASPECT snapshots only when the optional check is enabled."""
from pathlib import Path
from types import SimpleNamespace

import nbformat
import numpy as np
import pandas as pd
import pyvista as pv
import pytest


NOTEBOOK = Path(__file__).resolve().parents[3] / 'notebooks/research/haoyuan_collision/sediment1_budget_thickness.ipynb'


def loader_namespace(tmp_path):
    calls = []
    def retrieve(snapshot):
        calls.append(snapshot)
        return 'output/solution/solution-00002'
    namespace = {'Path': Path, 'np': np, 'pv': pv, 'case_directory': tmp_path,
                 'Case_Options_2d': SimpleNamespace(retrieve_visualization_file=retrieve)}
    notebook = nbformat.read(NOTEBOOK,4)
    cell = next(c for c in notebook.cells if 'def aspect_exported_budget' in c.source)
    exec(compile(cell.source,str(NOTEBOOK),'exec'),namespace)
    return namespace,calls


def snapshot(tmp_path, field='sediment1', association='point'):
    path = tmp_path/'output/solution/solution-00002.vtu'
    path.parent.mkdir(parents=True)
    grid = pv.ImageData(dimensions=(3,3,1), spacing=(1000.,1000.,1.)).cast_to_unstructured_grid()
    values = np.full(grid.n_points if association=='point' else grid.n_cells,.25)
    getattr(grid,association+'_data')[field] = values
    grid.save(path)
    return path


@pytest.mark.parametrize('association',['point','cell'])
def test_loader_checks_selected_field_and_step(tmp_path, association):
    path = snapshot(tmp_path,association=association)
    namespace,calls = loader_namespace(tmp_path)
    namespace['Case_Options_2d'].retrieve_visualization_file = lambda step: str(path.relative_to(tmp_path))
    grid,loaded = namespace['load_aspect_snapshot'](2,'sediment1')
    assert loaded == path
    assert grid.n_cells == 4
    budget,loaded = namespace['aspect_exported_budget'](2,'sediment1')
    assert budget == pytest.approx(1.)  # .25 times the 4 km² domain


def test_missing_file_error(tmp_path):
    namespace,calls = loader_namespace(tmp_path)
    with pytest.raises(FileNotFoundError,match='solution-00002'):
        namespace['load_aspect_snapshot'](2,'sediment1')
    assert calls == [2]


def test_missing_field_error(tmp_path):
    path=snapshot(tmp_path,field='crust')
    namespace,_=loader_namespace(tmp_path)
    namespace['Case_Options_2d'].retrieve_visualization_file=lambda step:str(path)
    with pytest.raises(KeyError,match='sediment1'):
        namespace['load_aspect_snapshot'](2,'sediment1')


def test_nonfinite_field_error(tmp_path):
    path=snapshot(tmp_path)
    grid=pv.read(path)
    grid['sediment1'][0]=np.nan
    grid.save(path)
    namespace,_=loader_namespace(tmp_path)
    namespace['Case_Options_2d'].retrieve_visualization_file=lambda step:str(path)
    with pytest.raises(ValueError,match='finite'):
        namespace['load_aspect_snapshot'](2,'sediment1')


@pytest.mark.parametrize('enabled',[False,True])
def test_optional_loading_records_provenance(tmp_path,enabled):
    notebook=nbformat.read(NOTEBOOK,4)
    cell=next(c for c in notebook.cells if c.id=='b6ed9d8b')
    summary=pd.DataFrame({'Time':[0.,1e6], 'Time step number':[1,2], 'Vtu step':[0,1]})
    statistics=summary.rename(columns={'Vtu step':'unused'}).copy()
    statistics['Global mass for composition sediment1']=[1e6,2e6]
    statistics=statistics.set_index('Time step number')
    fastscape=tmp_path/'fastscape'
    fastscape.mkdir()
    for step in [1,2]:(fastscape/f'Topography{step:07d}.vtk').touch()
    profile=pd.DataFrame({'x':[0.,1e3],'topography':[1.,1.], 'basement':[0.,0.], 'thickness':[1.,1.]})
    fake_processor=lambda *args,**kwargs:SimpleNamespace(average_profile=lambda:profile,integrate_budget=lambda p:1000.)
    calls=[]
    def budget(snapshot,field):
        calls.append((snapshot,field))
        return 1.,tmp_path/f'solution-{snapshot:05d}.pvtu'
    namespace={'pd':pd,'np':np,'Path':Path,'target_times_years':[0.,1e6], 'summary':summary,
               'Case_Options_2d':SimpleNamespace(get_pvtu_step=lambda step:step+4),
               'output_directory':tmp_path,'max_time_offset_years':1e4,'statistics_by_step':statistics,
               'FastscapePostprocessor':fake_processor,'fastscape_has_ghost_nodes':True,
               'domain_width_m':1e3,'sediment_field':'sediment1','check_aspect_vtk':enabled,
               'statistics_path':tmp_path/'statistics','aspect_exported_budget':budget}
    exec(compile(cell.source,str(NOTEBOOK),'exec'),namespace)
    assert len(calls)==(2 if enabled else 0)
    assert 'budget_records' not in namespace
    np.testing.assert_allclose(namespace['actual_times_years'],[0.,1e6])
    np.testing.assert_allclose(namespace['aspect_budgets_km2'],[1.,2.])
    np.testing.assert_allclose(namespace['fastscape_budgets_km2'],[.001,.001])
    assert len(namespace['fastscape_files'])==len(namespace['aspect_vtk_files'])==2
    if not enabled:
        assert namespace['aspect_vtk_files']==[None,None]
        assert np.isnan(namespace['aspect_vtk_budgets_km2']).all()
    snapshots=namespace['aspect_vtk_snapshots']
    assert len(snapshots)==(2 if enabled else 0)
    if enabled:
        assert snapshots[2]['actual_Ma']==1.
        assert snapshots[2]['visualization_snapshot']==5
        assert snapshots[2]['sediment_field']=='sediment1'
        assert snapshots[2]['path']==tmp_path/'solution-00005.pvtu'


@pytest.mark.parametrize('enabled',[False,True])
def test_thickness_sampling_is_optional_and_uses_matched_snapshots(enabled):
    notebook=nbformat.read(NOTEBOOK,4)
    cell=next(c for c in notebook.cells if c.id=='aspect-thickness-sampling')
    calls=[]
    def load(snapshot,field):
        calls.append((snapshot,field))
        return object(),Path('solution-00002.pvtu')
    def sample(grid,field,**kwargs):
        assert kwargs=={'threshold':.6,'horizontal_spacing':2000.,'vertical_spacing':50.,'y_limits':None}
        return pd.DataFrame({'x_m':[0.],'thickness_m':[10.],'max_contiguous_m':[10.]})
    namespace={'check_aspect_vtk':enabled,'aspect_vtk_snapshots':{20:{'sediment_field':'sediment1',
               'visualization_snapshot':2,'actual_Ma':1.1}},'sediment_field':'sediment1',
               'load_aspect_snapshot':load,'sample_vertical_thickness':sample,
               'aspect_composition_threshold':.6,'aspect_horizontal_spacing_m':2000.,
               'aspect_vertical_spacing_m':50.}
    exec(compile(cell.source,str(NOTEBOOK),'exec'),namespace)
    assert len(calls)==(1 if enabled else 0)
    profiles=namespace['aspect_thickness_profiles']
    assert len(profiles)==(1 if enabled else 0)
    if enabled:
        assert profiles[20].attrs['actual_Ma']==1.1
        assert profiles[20].attrs['timestep']==20
        assert profiles[20].attrs['source_path']=='solution-00002.pvtu'


def test_aspect_profile_plot_is_skipped_when_disabled():
    notebook=nbformat.read(NOTEBOOK,4)
    cell=next(c for c in notebook.cells if c.id=='aspect-thickness-plots')
    # No plotting or data objects are needed when the option is off.
    exec(compile(cell.source,str(NOTEBOOK),'exec'),{'check_aspect_vtk':False})


def test_aspect_profiles_use_time_colors_and_save(tmp_path,monkeypatch,capsys):
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba
    monkeypatch.setattr(plt,'show',lambda:None)
    notebook=nbformat.read(NOTEBOOK,4)
    namespace={'Path':Path,'np':np,'pd':pd,'case_directory':tmp_path,'stage_tag':None,
               'sediment_field':'sediment1','aspect_composition_threshold':.5,
               'check_aspect_vtk':True,
               'target_times_years':np.array([0.,1.,2.])*1e6,
               'actual_times_years':np.array([0.,1.1,2.3])*1e6,
               'time_steps':np.array([0,10,20])}
    namespace['aspect_thickness_profiles']={}
    for step,time in zip([0,10,20],[0.,1.1,2.3]):
        profile=pd.DataFrame({'x_m':[0.,1000.],'thickness_m':[time*1000,time*2000],
                              'max_contiguous_m':[0.,0.]})
        profile.attrs.update(actual_Ma=time,field='sediment1',threshold=.5)
        namespace['aspect_thickness_profiles'][step]=profile
    before=plt.rcParams.copy()
    for name in ['budget-diagnostics-settings','aspect-thickness-plots']:
        cell=next(c for c in notebook.cells if c.id==name)
        exec(compile(cell.source,str(NOTEBOOK),'exec'),namespace)
    ax=namespace['aspect_thickness_ax']
    assert len(ax.lines)==3
    for line,time in zip(ax.lines,[0.,1.1,2.3]):
        np.testing.assert_allclose(to_rgba(line.get_color()),plt.get_cmap('rainbow')(time/2.3))
        np.testing.assert_allclose(line.get_xdata(),[0.,1.])
        np.testing.assert_allclose(line.get_ydata(),[time,time*2])
    output=capsys.readouterr().out
    for extension in ['png','pdf']:
        path=tmp_path/'img'/f'sediment1_aspect_thickness_profiles.{extension}'
        assert path.is_file() and path.stat().st_size>0
        assert str(path.resolve()) in output
    for key in ['font.family','font.size','lines.linewidth']:
        assert plt.rcParams[key]==before[key]
    plt.close(namespace['aspect_thickness_figure'])
