"""Read Fastscape surface output and calculate profiles and area budgets."""
from pathlib import Path

import numpy as np
import pandas as pd
import pyvista as pv
from scipy.interpolate import interp1d


class FastscapePostprocessor:
    """Process one Fastscape snapshot without writing unless export is requested.

    Parameters
    ----------
    source : path-like or pyvista.DataSet
        Raw Fastscape surface. Point fields are kept on ``grid`` unchanged.
    remove_ghost_nodes : bool
        Remove the outer node ring before averaging (default True).
    shift_origin : bool
        Shift profile coordinates to the first physical node (default True).

    Lengths are in metres; integrated budgets are in square metres. Time
    selection belongs to the caller, for example a Case_Options instance.
    """

    def __init__(self, source, *, remove_ghost_nodes=True, shift_origin=True):
        self.source_path = None if isinstance(source, pv.DataSet) else Path(source)
        self.grid = source if self.source_path is None else pv.read(self.source_path)
        self.remove_ghost_nodes = remove_ghost_nodes
        self.shift_origin = shift_origin
        self.physical_bounds = None

    def _surface_arrays(self, fields):
        if not hasattr(self.grid, 'dimensions'):
            raise ValueError('Expected a structured Fastscape surface.')
        nx, ny, nz = self.grid.dimensions
        if nz != 1 or min(nx, ny) < (4 if self.remove_ghost_nodes else 2):
            raise ValueError('Expected a 2D surface with at least two physical nodes per direction.')
        coordinates = self.grid.points.reshape(ny, nx, 3)
        selection = (slice(1, -1), slice(1, -1)) if self.remove_ghost_nodes else (slice(None), slice(None))
        points = coordinates[selection]
        x, y = points[0, :, 0].astype(float), points[:, 0, 1].astype(float)
        if (not np.isfinite(points).all() or np.any(np.diff(x) <= 0)
                or np.any(np.diff(y) <= 0)):
            raise ValueError('Coordinates must be finite and increasing.')
        if not np.allclose(points[:, :, 0], x[None, :]) or not np.allclose(points[:, :, 1], y[:, None]):
            raise ValueError('Expected a rectangular horizontal Fastscape grid.')
        self.physical_bounds = (float(x[0]), float(x[-1]), float(y[0]), float(y[-1]))
        arrays = {}
        for field in fields:
            if field not in self.grid.point_data:
                raise KeyError(f'Missing Fastscape point field: {field}')
            values = np.asarray(self.grid.point_data[field], dtype=float)
            if values.ndim != 1 or not np.isfinite(values).all():
                raise ValueError(f'Field {field} must contain finite scalar values.')
            arrays[field] = values.reshape(ny, nx)[selection]
        if self.shift_origin:
            x, y = x - x[0], y - y[0]
        return x, y, arrays

    def average_profile(self, *, method='width_weighted', fields=None,
                        include_extrema=False, x_tolerance=1e3):
        """Return a DataFrame of x-dependent means and optional minima/maxima.

        ``width_weighted`` uses trapezoidal quadrature over the extra horizontal
        coordinate. ``arithmetic`` reproduces the legacy point mean after
        rounding x to multiples of ``x_tolerance``. ``fields=None`` selects
        topography and basement. Their difference is returned as ``thickness``.
        Original scalar field names are retained in the returned columns.
        """
        if method not in ('width_weighted', 'arithmetic'):
            raise ValueError("method must be 'width_weighted' or 'arithmetic'.")
        fields = list(('topography', 'basement') if fields is None else fields)
        if not fields or len(set(fields)) != len(fields):
            raise ValueError('Select unique scalar fields.')
        x, y, arrays = self._surface_arrays(fields)
        if method == 'arithmetic':
            if not np.isfinite(x_tolerance) or x_tolerance <= 0:
                raise ValueError('x_tolerance must be finite and positive.')
            groups = np.broadcast_to(np.round(x / x_tolerance) * x_tolerance,
                                     (len(y), len(x))).ravel()
            unique_x, inverse = np.unique(groups, return_inverse=True)
            counts = np.bincount(inverse)
            profile = pd.DataFrame({'x': unique_x})
        else:
            profile = pd.DataFrame({'x': x})
        for field, values in arrays.items():
            if method == 'width_weighted':
                profile[field] = np.trapezoid(values, y, axis=0) / (y[-1] - y[0])
                low, high = values.min(axis=0), values.max(axis=0)
            else:
                flat = values.ravel()
                profile[field] = np.bincount(inverse, weights=flat) / counts
                low = np.full(len(unique_x), np.inf)
                high = np.full(len(unique_x), -np.inf)
                np.minimum.at(low, inverse, flat)
                np.maximum.at(high, inverse, flat)
            if include_extrema:
                profile[field + '_min'], profile[field + '_max'] = low, high
        if 'topography' in fields and 'basement' in fields:
            profile['thickness'] = profile['topography'] - profile['basement']
        profile.attrs.update(averaging_method=method, units='m',
                             remove_ghost_nodes=self.remove_ghost_nodes,
                             source_path=str(self.source_path) if self.source_path else None,
                             physical_bounds=self.physical_bounds)
        return profile

    def integrate_budget(self, profile=None):
        """Integrate the full thickness profile in m², without positive clipping."""
        if profile is None:
            profile = self.average_profile()
        x, thickness = np.asarray(profile['x'], float), np.asarray(profile['thickness'], float)
        if (len(x) < 2 or not np.isfinite(x).all() or not np.isfinite(thickness).all()
                or np.any(np.diff(x) <= 0)):
            raise ValueError('Budget requires finite values and increasing x coordinates.')
        return float(np.trapezoid(thickness, x))

    def export_profile(self, profile, path, *, fields=None, x_export=None, header=None):
        """Write named columns; optionally interpolate onto supplied x positions.

        With extrema, each field is followed by its minimum and maximum. This
        preserves the legacy ``fastscape_XXXXX.txt`` layout. A supplied header
        can preserve existing whitespace exactly. Explicit export
        coordinates may extrapolate, matching the existing processing workflow.
        """
        fields = list(fields if fields is not None else
                      [c for c in profile if c != 'x' and not c.endswith(('_min', '_max'))])
        columns = ['x']
        for field in fields:
            columns.append(field)
            if field + '_min' in profile and field + '_max' in profile:
                columns.extend([field + '_min', field + '_max'])
        if x_export is None:
            data = profile[columns].to_numpy()
        else:
            x_export = np.asarray(x_export, dtype=float)
            if x_export.ndim != 1 or not np.isfinite(x_export).all():
                raise ValueError('Export coordinates must be a finite 1D array.')
            data = np.column_stack([x_export] + [
                interp1d(profile['x'], profile[c], bounds_error=False,
                         fill_value='extrapolate')(x_export) for c in columns[1:]])
        path = Path(path)
        np.savetxt(path, data, header=header if header is not None else '# ' + ' '.join(columns),
                   comments='', fmt='%.8e')
        return path
