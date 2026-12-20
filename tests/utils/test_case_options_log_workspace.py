"""Keep case-options log parsing out of simulation output directories."""
from pathlib import Path
import shutil

from hamageolib.utils.case_options import CASE_OPTIONS, parse_log_file_for_time_info_to_pd


FIXTURE = Path(__file__).resolve().parents[1] / 'integration/fixtures/aspect_case_examples/case_2d_subduction'


def test_log_parser_uses_requested_workspace(tmp_path):
    source = tmp_path / 'source'
    workspace = tmp_path / 'workspace'
    source.mkdir()
    workspace.mkdir()
    log = source / 'log.txt'
    shutil.copyfile(FIXTURE / 'output/log.txt', log)
    result = parse_log_file_for_time_info_to_pd(log, output_directory=workspace)
    assert 'Corrected Wall Clock' in result.columns
    assert (workspace / 'parse_time_info_results').is_file()
    assert not (source / 'parse_time_info_results').exists()


def test_case_options_routes_log_parser_to_pp_directory(tmp_path):
    case = tmp_path / 'case'
    shutil.copytree(FIXTURE, case)
    generated = case / 'output/parse_time_info_results'
    generated.unlink(missing_ok=True)
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    options = CASE_OPTIONS(str(case), pp_directory=str(workspace))
    assert 'Corrected Wall Clock' in options.time_df.columns
    assert (workspace / 'parse_time_info_results').is_file()
    assert not generated.exists()
