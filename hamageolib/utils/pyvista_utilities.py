import numpy as np

def get_corner_point_ids(cell):
    """
    Return point IDs in the order:
        [top_right, top_left, bottom_left, bottom_right]

    Parameters
    ----------
    cell : pyvista.Cell

    Returns
    -------
    list[int]
    """
    point_ids = np.array(cell.point_ids)
    points = cell.points

    # Sort by y coordinate
    sorted_by_y = np.argsort(points[:, 1])

    bottom_local = sorted_by_y[:2]
    top_local = sorted_by_y[-2:]

    # Top points
    top_points = points[top_local]
    top_ids = point_ids[top_local]

    top_left_id = top_ids[np.argmin(top_points[:, 0])]
    top_right_id = top_ids[np.argmax(top_points[:, 0])]

    # Bottom points
    bottom_points = points[bottom_local]
    bottom_ids = point_ids[bottom_local]

    bottom_left_id = bottom_ids[np.argmin(bottom_points[:, 0])]
    bottom_right_id = bottom_ids[np.argmax(bottom_points[:, 0])]

    return [
        top_right_id,
        top_left_id,
        bottom_left_id,
        bottom_right_id,
    ]

def sample_vertical_thickness(grid, field, *, threshold=0.5,
                              horizontal_spacing=1000., vertical_spacing=100.,
                              y_limits=None, batch_columns=64):
    """Sample a 2D composition field and return thickness versus x, in metres.

    Sum vertical bin widths where the interpolated field is strictly above
    ``threshold`` and the probe is inside the mesh. Also report the longest
    continuous interval. These are column thicknesses, not layer-normal or
    stratigraphic thicknesses. Separate buried layers contribute to the sum.

    Point data use VTK interpolation; cell data retain the containing cell's
    value. By default the whole mesh depth is sampled. ``y_limits`` optionally
    restricts the elevation range. The last vertical bin can be shorter than
    ``vertical_spacing``. Grid and input arrays are left unchanged.
    """
    import pandas as pd
    import pyvista as pv

    if not isinstance(grid, pv.DataSet) or grid.n_cells == 0:
        raise ValueError('A nonempty 2D mesh is required.')
    if not np.isfinite(threshold) or not 0. <= threshold <= 1.:
        raise ValueError('threshold must be between zero and one.')
    if (not np.isfinite(horizontal_spacing) or horizontal_spacing <= 0
            or not np.isfinite(vertical_spacing) or vertical_spacing <= 0):
        raise ValueError('Sampling spacings must be finite and positive.')
    if not isinstance(batch_columns, (int, np.integer)) or isinstance(batch_columns, bool) or batch_columns <= 0:
        raise ValueError('batch_columns must be a positive integer.')
    associations = [name for name in ('point_data', 'cell_data') if field in getattr(grid, name)]
    if not associations:
        raise KeyError(f'Missing composition field: {field}')
    if len(associations) != 1:
        raise ValueError(f'Field {field!r} is ambiguous between point and cell data.')
    association = associations[0]
    values = np.asarray(getattr(grid, association)[field])
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError('The composition field must contain finite scalar values.')
    xmin, xmax, ymin, ymax, zmin, zmax = grid.bounds
    if not np.isfinite(grid.bounds).all() or xmax <= xmin or ymax <= ymin or not np.isclose(zmin,zmax):
        raise ValueError('Expected a finite 2D mesh in the x-y plane.')
    if y_limits is not None:
        limits = np.asarray(y_limits, dtype=float)
        if limits.shape != (2,) or not np.isfinite(limits).all() or limits[0] >= limits[1]:
            raise ValueError('y_limits must contain two finite, increasing elevations.')
        ymin, ymax = limits
    x = np.r_[np.arange(xmin, xmax, horizontal_spacing), xmax]
    profile = pd.DataFrame({'x_m': x, 'thickness_m': np.zeros(len(x)),
                            'max_contiguous_m': np.zeros(len(x))})
    profile.attrs.update(field=field, threshold=threshold, horizontal_spacing_m=horizontal_spacing,
                         vertical_spacing_m=vertical_spacing, y_limits_m=(float(ymin),float(ymax)),
                         field_association=association, units='m')
    # Nodal bounds are safe for linear triangles/quads, but higher-order
    # interpolation can exceed all nodal values. Keep the full mesh then.
    cell_types = grid.cast_to_unstructured_grid().celltypes
    can_prune = association == 'cell_data' or np.isin(cell_types, [5, 8, 9]).all()
    if can_prune and not np.any(values > threshold):
        return profile
    if not can_prune:
        support = grid.copy(deep=False)
    elif association == 'point_data':
        support = grid.extract_points(values > threshold, adjacent_cells=True, include_cells=True)
    else:
        support = grid.extract_cells(np.flatnonzero(values > threshold))
    for name in list(support.point_data):
        if association != 'point_data' or name != field:
            del support.point_data[name]
    for name in list(support.cell_data):
        if association != 'cell_data' or name != field:
            del support.cell_data[name]
    edges = np.r_[np.arange(ymin, ymax, vertical_spacing), ymax]
    centers, widths = .5*(edges[:-1]+edges[1:]), np.diff(edges)
    keep = (centers >= support.bounds[2]) & (centers <= support.bounds[3])
    if not np.any(keep):
        return profile
    centers, widths = centers[keep], widths[keep]
    for start in range(0, len(x), batch_columns):
        stop = min(start + batch_columns, len(x))
        xx, yy = np.meshgrid(x[start:stop], centers)
        points = pv.PolyData(np.c_[xx.ravel(), yy.ravel(), np.full(xx.size,zmin)])
        sampled = points.sample(support)
        valid = np.asarray(sampled['vtkValidPointMask'], dtype=bool).reshape(xx.shape)
        fraction = np.asarray(sampled[field]).reshape(xx.shape)
        mask = valid & (fraction > threshold)
        profile.loc[start:stop-1, 'thickness_m'] = (mask * widths[:,None]).sum(axis=0)
        for column in range(mask.shape[1]):
            transitions = np.diff(np.r_[False,mask[:,column],False].astype(int))
            starts, ends = np.flatnonzero(transitions==1), np.flatnonzero(transitions==-1)
            lengths = [widths[left:right].sum() for left,right in zip(starts,ends)]
            profile.loc[start+column, 'max_contiguous_m'] = max(lengths,default=0.)
    return profile
