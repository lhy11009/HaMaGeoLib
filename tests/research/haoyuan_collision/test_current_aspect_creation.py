"""Collision creation targets the current main_collision ASPECT interface."""
from pathlib import Path

import pytest

from hamageolib.research.haoyuan_collision0.config import CornerRule, SolverRule
from hamageolib.utils.aspect.config_engine import RuleEngine
from hamageolib.utils.aspect.io import parse_parameters_to_dict

FILES = Path(__file__).parents[3] / 'hamageolib/research/haoyuan_collision0/files/11162026'


@pytest.mark.parametrize('name', ['init_compressible_test.prm', 'post_compressible_test.prm'])
def test_active_templates_use_current_initial_selectors(name):
    with (FILES / name).open() as stream:
        prm = parse_parameters_to_dict(stream)
    for section in ['Initial temperature model', 'Initial composition model']:
        assert 'Model name' not in prm[section]
        assert prm[section]['List of model names'] == 'world builder'


def test_solver_uses_current_failure_strategy_without_branch_flag():
    prm = {'Solver parameters': {'Stokes solver parameters': {}}}
    RuleEngine([SolverRule()]).apply_all({'skip_expensive_stokes': True}, prm, {})
    assert prm['Linear solver failure strategy'] == 'continue with nonlinear solver'
    solver = prm['Solver parameters']['Stokes solver parameters']
    assert solver['Maximum number of expensive Stokes solver steps'] == '0'
    assert 'Skip expensive stokes solver' not in solver
    assert 'use_rebased_branch' not in SolverRule.requires


def test_corner_uses_current_prescribed_temperature_without_branch_flag():
    rule = CornerRule()
    config = {'customize_corner': True, 'customize_corner_temperature': True}
    rule.add_default(config)
    prm = {}
    rule.apply(config, prm, {}, {'domain_length': 5000e3, 'domain_depth': 2000e3})
    assert prm['Prescribed solution']['List of model names'] == 'initial temperature'
    assert 'Initial temperature' in prm['Prescribed solution']
    assert 'Temperature from initial' not in prm['Prescribed solution']


def test_creation_notebook_runs_independently_with_actions_disabled(monkeypatch):
    import json

    repository = Path(__file__).parents[3]
    directory = repository / 'notebooks/research/haoyuan_collision'
    notebook = json.loads((directory / 'Collision_case_creation.ipynb').read_text())
    monkeypatch.chdir(directory)
    namespace = {}
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            exec(compile(''.join(cell['source']), 'Collision_case_creation.ipynb', 'exec'), namespace)
    assert namespace['package_root'] == repository
    for switch in ('create_plate_test_case', 'is_create_new_case',
                   'is_create_two_stage_case', 'fix_all_case_tests'):
        assert namespace[switch] is False
