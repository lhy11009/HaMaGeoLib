"""Analytic checks for Fastscape averaging and budgets."""
import numpy as np
import pyvista as pv
import pytest

from hamageolib.utils.fastscape import FastscapePostprocessor


def surface(x=(0., 1., 2.), y=(0., 1., 3.)):
    xx, yy, zz = np.meshgrid(x, y, [0.], indexing='ij')
    grid = pv.StructuredGrid(xx, yy, zz)
    grid['topography'] = grid.points[:, 0] + grid.points[:, 1] ** 2 + 10.
    grid['basement'] = np.full(grid.n_points, 10.)
    return grid


def test_weighted_average_and_budget():
    processor = FastscapePostprocessor(surface(), remove_ghost_nodes=False)
    profile = processor.average_profile()
    # Trapezoidal mean of y**2 on y=[0,1,3] is 3.5.
    np.testing.assert_allclose(profile['thickness'], [3.5, 4.5, 5.5])
    assert processor.integrate_budget(profile) == pytest.approx(9.)  # m², no km² conversion
    assert profile.attrs['averaging_method'] == 'width_weighted'
    assert processor.source_path is None


def test_arithmetic_average_is_explicit():
    processor = FastscapePostprocessor(surface(), remove_ghost_nodes=False)
    profile = processor.average_profile(method='arithmetic', x_tolerance=.1)
    np.testing.assert_allclose(profile['thickness'], np.arange(3) + 10./3)
    assert profile.attrs['averaging_method'] == 'arithmetic'


def test_ghost_removal_and_origin(tmp_path):
    grid = surface(x=(-1., 0., 1., 2., 3.), y=(-1., 0., 1., 3., 4.))
    boundary = (grid.points[:, 0] < 0) | (grid.points[:, 0] > 2) | (grid.points[:, 1] < 0) | (grid.points[:, 1] > 3)
    grid['topography'][boundary] = 1e6
    path = tmp_path / 'Topography0000000.vtk'
    grid.save(path)
    processor = FastscapePostprocessor(path)
    profile = processor.average_profile()
    np.testing.assert_allclose(profile['thickness'], [3.5, 4.5, 5.5])
    assert processor.physical_bounds == (0., 2., 0., 3.)
    assert processor.source_path == path
    assert processor.grid.n_points == 25  # Raw input remains intact.


def test_shifted_coordinates():
    processor = FastscapePostprocessor(surface(x=(10.,11.,12.), y=(20.,21.,23.)),
                                     remove_ghost_nodes=False)
    np.testing.assert_allclose(processor.average_profile()['x'], [0.,1.,2.])
    assert processor.physical_bounds == (10.,12.,20.,23.)


def test_export_is_explicit(tmp_path):
    processor = FastscapePostprocessor(surface(), remove_ghost_nodes=False)
    profile = processor.average_profile(include_extrema=True)
    assert not list(tmp_path.iterdir())
    path = tmp_path / 'profile.txt'
    processor.export_profile(profile, path, fields=['topography','basement'])
    assert path.read_text().splitlines()[0] == '# x topography topography_min topography_max basement basement_min basement_max'
    data = np.loadtxt(path)
    np.testing.assert_allclose(data[:,1]-data[:,4], profile.thickness)


def test_invalid_data_and_modes():
    grid = surface()
    del grid.point_data['basement']
    with pytest.raises(KeyError, match='basement'):
        FastscapePostprocessor(grid, remove_ghost_nodes=False).average_profile()
    processor = FastscapePostprocessor(surface(), remove_ghost_nodes=False)
    with pytest.raises(ValueError, match='method'):
        processor.average_profile(method='unknown')
    grid = surface()
    grid['topography'][0] = np.nan
    with pytest.raises(ValueError, match='finite'):
        FastscapePostprocessor(grid, remove_ghost_nodes=False).average_profile()


def test_signed_thickness_is_not_clipped():
    grid = surface()
    grid['topography'] = np.full(grid.n_points, 9.)
    processor = FastscapePostprocessor(grid, remove_ghost_nodes=False)
    assert processor.integrate_budget() == pytest.approx(-2.)


def test_legacy_collision_export_matches_point_mean(tmp_path):
    from scipy.interpolate import interp1d
    from hamageolib.research.haoyuan_collision0.post_process import PYVISTA_PROCESS_COLLISION

    grid = surface(x=(-1.,0.,1.,2.), y=(-2.,0.,1.,4.))
    process = PYVISTA_PROCESS_COLLISION.__new__(PYVISTA_PROCESS_COLLISION)
    process.fs_grid = grid
    process.pyvista_outdir = str(tmp_path)
    process.pvtu_step = 12
    process.average_fastscape_horizontally(x_tolerance=.1, dx_export=.5)
    fields = sorted(grid.point_data.keys())
    x = np.arange(0., 2. + .25, .5)
    columns = [x]
    groups = np.round(grid.points[:,0]/.1)*.1
    unique, inverse = np.unique(groups, return_inverse=True)
    for field in fields:
        values = grid[field]
        means = np.bincount(inverse, weights=values)/np.bincount(inverse)
        low = np.array([values[inverse==i].min() for i in range(len(unique))])
        high = np.array([values[inverse==i].max() for i in range(len(unique))])
        for values_1d in (means,low,high):
            columns.append(interp1d(unique, values_1d, fill_value='extrapolate')(x))
        np.testing.assert_allclose(process.fs_hz_interp[field](x), columns[-3])
    expected = tmp_path/'expected.txt'
    header = '# x  ' + ' '.join(f'{f} {f}_min {f}_max' for f in fields)
    np.savetxt(expected,np.column_stack(columns),header=header,comments='',fmt='%.8e')
    assert (tmp_path/'fastscape_00012.txt').read_bytes()==expected.read_bytes()


def test_legacy_reader_exposes_processor(tmp_path):
    from hamageolib.core.post_process import PYVISTA_PROCESS
    solution = tmp_path/'solution'
    fastscape = tmp_path/'fastscape'
    solution.mkdir()
    fastscape.mkdir()
    surface().save(fastscape/'Topography0000007.vtk')
    process = PYVISTA_PROCESS(str(solution), pyvista_outdir=str(tmp_path/'processed'))
    process.read_fastscape(7)
    assert isinstance(process.fastscape_processor, FastscapePostprocessor)
    assert process.fs_grid is process.fastscape_processor.grid
