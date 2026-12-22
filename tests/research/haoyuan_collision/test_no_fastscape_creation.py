"""Regression checks for creating a source-derived case without Fastscape."""
from io import StringIO

import pytest

from hamageolib.research.haoyuan_collision0.config import CornerRule, FastScapeRule
from hamageolib.utils.aspect.io import parse_parameters_to_dict, save_parameters_from_dict


def test_no_fastscape_normalizes_inherited_sediment_options():
    config = {'include_fastscape': False, 'erosion_sediment_reference_density': 2650.,
              'erosion_sediment_use_upper_crust_plasticity': True}
    FastScapeRule().add_default(config)
    assert config['erosion_sediment_reference_density'] == -1.
    assert config['erosion_sediment_use_upper_crust_plasticity'] is False


def test_expression_with_leading_newline_roundtrips():
    expression = '\n\t(y > ymax)?\\\n\t 2: -1'
    stream = StringIO()
    save_parameters_from_dict(stream, {'Function expression': expression})
    stream.seek(0)
    assert parse_parameters_to_dict(stream, format_entry=True)['Function expression'] == '(y > ymax)? 2: -1'


def test_multiline_continuation_whitespace_and_windows_path():
    values = {'Function expression': '\n x + \\  \n\t y', 'Data directory': r'C:\Users\example\inputs'}
    stream = StringIO()
    save_parameters_from_dict(stream, values)
    stream.seek(0)
    parsed = parse_parameters_to_dict(stream, format_entry=True)
    assert parsed['Function expression'] == 'x + y'
    assert parsed['Data directory'] == values['Data directory']


@pytest.mark.parametrize('fastscape', [False, True])
@pytest.mark.parametrize('boundary_flow', [False, True])
@pytest.mark.parametrize('add_sediment', [False, True])
@pytest.mark.parametrize('already_present', [False, True])
def test_ridge_remapping_uses_final_background_index(
        fastscape, boundary_flow, add_sediment, already_present):
    config = {
        'customize_corner': True, 'customize_ridge': True,
        'customize_corner_viscosity': 0., 'customize_corner_temperature': False,
        'customize_corner_temperature_fix': False, 'customize_corner_composition': False,
        'customize_ridge_taper_length': 0., 'chapman_model_surface_heatflux': .055,
        'include_fastscape': fastscape, 'include_boundary_flow': boundary_flow,
        'add_erosion_sediment': add_sediment,
    }
    rule = CornerRule()
    rule.add_default(config)
    names = ['gabbro', 'MORB', 'sediment', 'harzburgite', 'crust_upper', 'crust_lower']
    if already_present:
        names.append('sediment1')
    prm = {'Compositional fields': {'Names of fields': ', '.join(names)}, 'Particles': {}}
    # The ridge rule needs only these feature outlines when tapering is disabled.
    wb = {'features': [
        {'name': name, 'coordinates': [[0., -1.], [0., 1.], [5e6, 1.], [5e6, -1.]]}
        for name in ['Subducting Continent', 'Subducting Plate', 'Overriding Continent', 'Overriding Plate']
    ]}
    context = {'domain_length': 5e6, 'domain_depth': 2e6,
               'slab_layer_compositions': ['sediment', 'MORB', 'gabbro', 'harzburgite'],
               'slab_layer_depths': [0., 4e3, 7.5e3, 11.5e3, 39.2e3]}
    rule.apply(config, prm, wb, context)
    expected = len(names) + int(fastscape and add_sediment and not already_present)
    expression = prm['Particles']['Initial composition']['From composition function']['Function expression']
    assert expression.endswith(f'? {expected}: -1')
