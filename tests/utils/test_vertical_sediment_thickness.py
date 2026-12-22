"""Known-layer checks for vertical threshold thickness."""
import numpy as np
import pyvista as pv
import pytest
from hamageolib.utils.pyvista_utilities import sample_vertical_thickness


def grid():
    return pv.ImageData(dimensions=(5,7,1),spacing=(1.,1.,1.)).cast_to_unstructured_grid()


def test_full_layer_and_partial_last_bin():
    mesh=grid()
    mesh['sediment']=np.ones(mesh.n_points)
    profile=sample_vertical_thickness(mesh,'sediment',horizontal_spacing=1.5,vertical_spacing=1.3,batch_columns=2)
    np.testing.assert_allclose(profile.x_m,[0.,1.5,3.,4.])
    np.testing.assert_allclose(profile.thickness_m,6.)
    np.testing.assert_allclose(profile.max_contiguous_m,6.)


def test_linear_point_field_and_window():
    mesh=grid()
    mesh['sediment']=mesh.points[:,1]/6.
    profile=sample_vertical_thickness(mesh,'sediment',vertical_spacing=.5)
    np.testing.assert_allclose(profile.thickness_m,3.)
    profile=sample_vertical_thickness(mesh,'sediment',vertical_spacing=.5,y_limits=(4.,8.))
    np.testing.assert_allclose(profile.thickness_m,2.)  # Outside the mesh is excluded.


def test_cell_layer():
    mesh=grid()
    mesh.cell_data['sediment']=((mesh.cell_centers().points[:,1]>=2.) & (mesh.cell_centers().points[:,1]<4.)).astype(float)
    profile=sample_vertical_thickness(mesh,'sediment',vertical_spacing=.25,horizontal_spacing=1.)
    np.testing.assert_allclose(profile.thickness_m,2.)


def test_separate_layers_sum_and_contiguous():
    lower=pv.ImageData(dimensions=(3,2,1)).cast_to_unstructured_grid()
    upper=lower.copy();upper.points[:,1]+=3.
    mesh=lower.merge(upper)
    mesh['sediment']=np.ones(mesh.n_points)
    profile=sample_vertical_thickness(mesh,'sediment',horizontal_spacing=.5,vertical_spacing=.25)
    np.testing.assert_allclose(profile.thickness_m,2.)
    np.testing.assert_allclose(profile.max_contiguous_m,1.)


def test_zero_and_strict_threshold():
    mesh=grid();mesh['sediment']=np.full(mesh.n_points,.5)
    profile=sample_vertical_thickness(mesh,'sediment')
    assert (profile.thickness_m==0.).all()
    assert profile.attrs['threshold']==.5


@pytest.mark.parametrize('options',[{'threshold':1.1},{'vertical_spacing':0.}, {'horizontal_spacing':np.nan},
                                  {'y_limits':(4.,2.)},{'batch_columns':0}])
def test_invalid_settings(options):
    mesh=grid();mesh['sediment']=np.ones(mesh.n_points)
    with pytest.raises(ValueError):sample_vertical_thickness(mesh,'sediment',**options)


def test_missing_or_invalid_field():
    mesh=grid()
    with pytest.raises(KeyError):sample_vertical_thickness(mesh,'sediment')
    mesh['sediment']=np.full(mesh.n_points,np.nan)
    with pytest.raises(ValueError,match='finite'):sample_vertical_thickness(mesh,'sediment')


def test_higher_order_point_interpolation_is_not_pruned_by_vertex_values():
    points=np.array([[0,0,0],[2,0,0],[2,2,0],[0,2,0],
                     [1,0,0],[2,1,0],[1,2,0],[0,1,0]],dtype=float)
    mesh=pv.UnstructuredGrid(np.r_[8,np.arange(8)],np.array([pv.CellType.QUADRATIC_QUAD]),points)
    mesh['sediment']=np.r_[np.zeros(4),np.full(4,.5)]
    # Serendipity interpolation exceeds all nodal values inside this cell.
    profile=sample_vertical_thickness(mesh,'sediment',threshold=.6,
                                      horizontal_spacing=1.,vertical_spacing=.25)
    assert profile.thickness_m.max()>0.
