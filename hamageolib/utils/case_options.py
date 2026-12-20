# dealii_param_parser.py
# MIT License
# Copyright (c) 2024 Haoyuan Li
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""
case_options.py

Author: Haoyuan Li
Description: A utility for parsing and handling deal.ii parameter files 
             in the hamageolib package.

Functions:
    - parse_parameters: Parses a deal.ii parameter file and returns a dictionary 
                        of parameters.
    - save_parameters: Saves a dictionary of parameters to a deal.ii formatted file.
"""

import json
import os
import re
import subprocess
import pandas as pd
import numpy as np
from .dealii_param_parser import parse_parameters_to_dict, save_parameters_from_dict
from .exception_handler import my_assert
from .handy_shortcuts_haoyuan import func_name, strip_and_split, str_to_bool_int
from .file_reader import read_aspect_header_file
from ..utils.world_builder_param_parser import find_wb_feature
from ..research.haoyuan_2d_subduction.legacy_utilities import CODESUB, string2list, re_neat_word
from ..research.haoyuan_2d_subduction.legacy_tools import VISIT_OPTIONS_BASE, DEPTH_AVERAGE_PLOT,\
COMPOSITION
import copy

class CASE_OPTIONS(CODESUB):
    """
    A class to substitute existing code with specific values and parameters for geodynamic modeling cases.

    Attributes:
        _case_dir (str): Directory path of the case.
        output_dir (str): Directory path for output files.
        visit_file (str): Path to the visit file for case visualization.
        paraview_file (str): Path to the paraview file for case visualization.
        img_dir (str): Directory path for image outputs.
        idict (dict): Dictionary containing parsed parameters from the .prm file.
        wb_dict (dict): Dictionary containing parsed parameters from the .wb file if it exists.
        options (dict): Dictionary storing interpreted options for data output and model parameters.
        summary_df (panda object): case summary
    """
    def __init__(self, case_dir, *,
                 case_file="case.prm",
                 wb_basename="case.wb",
                 image_directory="img",
                 output_directory="output",
                 pyvista_basename="pyvista_outputs",
                 summary_filename="summary.csv",
                 pp_directory=None):
        """
        Initializes the CASE_OPTIONS class by setting up file paths, checking directories,
        and loading parameters from .prm and .wb files if available.

        Args:
            case_dir (str): The directory of the case.
            pp_directory (str, optional): This would assign a different path to save the
                results other than the case_dir
        """
        # Validate and set case directory
        self.case_dir = case_dir
        my_assert(os.path.isdir(self.case_dir), FileNotFoundError,
                  'BASH_OPTIONS.__init__: case directory - %s doesn\'t exist' % self.case_dir)

        # Validate and set output directory
        self.output_dir = os.path.join(case_dir, output_directory)
        my_assert(os.path.isdir(self.output_dir), FileNotFoundError,
                  'BASH_OPTIONS.__init__: case output directory - %s doesn\'t exist' % self.output_dir)

        # Set paths for visualization files and validate access
        self.visit_file = None
        visit_file_tmp = os.path.join(self.output_dir, 'solution.visit')
        if os.path.isfile(visit_file_tmp):
            self.visit_file = visit_file_tmp

        self.paraview_file = None
        paraview_file_tmp = os.path.join(self.output_dir, 'solution.pvd')
        if os.path.isfile(paraview_file_tmp):
            self.paraview_file = paraview_file_tmp

        # Parse parameters from .prm file
        prm_file = os.path.join(self.case_dir, case_file)
        my_assert(os.access(prm_file, os.R_OK), FileNotFoundError,
                  'BASH_OPTIONS.__init__: case prm file - %s cannot be read' % prm_file)
        with open(prm_file, 'r') as fin:
            self.idict = parse_parameters_to_dict(fin)

        # Parse .wb file if available, or initialize an empty dictionary
        self.wb_dict = {}
        wb_file = os.path.join(self.case_dir, wb_basename)
        if os.access(wb_file, os.R_OK):
            with open(wb_file, 'r') as fin:
                self.wb_dict = json.load(fin)

        # Initialize options dictionary
        self.options = {}
        
        # Initialize summary dictionary
        self.summary_df = None

        # Read statistic results
        self.statistic_df = None
        statistic_path = os.path.join(self.output_dir, "statistics")
        if os.path.isfile(statistic_path):
            self.statistic_df = read_aspect_header_file(statistic_path)

        # Read horiztonal average results
        self.depth_average = None
        depth_average_path = os.path.join(self.output_dir, "depth_average.txt")
        if os.path.isfile(depth_average_path):
            self.depth_average = DEPTH_AVERAGE_PLOT('DepthAverage')
            self.depth_average.ReadHeader(depth_average_path)
            self.depth_average.ReadData(depth_average_path)
            self.depth_average.SplitTimeStep()

        # Log file
        log_file_path = os.path.join(self.output_dir, "log.txt")
        # my_assert(os.access(log_file_path, os.R_OK), FileNotFoundError,
                #   'BASH_OPTIONS.__init__: log file - %s cannot be read' % log_file_path)
        if os.access(log_file_path, os.R_OK):
            # header infomation: versions
            self.time_df = parse_log_file_for_time_info_to_pd(log_file_path, output_directory=pp_directory)
            results = parse_log_file_for_header_info(log_file_path)
            if len(results) > 0:
                self.aspect_version = results[0]
                self.dealii_version = results[1]
                self.world_builder_version = results[2]
                self.n_mpi = int(results[3])
        else:
            self.time_df = None
            self.aspect_version = None
            self.dealii_version = None
            self.world_builder_version = None
            self.n_mpi = None
        
        # Directory to save outputs, if not specifically
        # assigned, outputs will be saved in the same
        # case directory
        # an image directory
        # a paraview output directory
        # a directory for pyvista outputs
        self.pp_dir = case_dir
        if pp_directory is not None:
            self.pp_dir = pp_directory
        my_assert(os.path.isdir(self.pp_dir), FileExistsError, "The post-process output directory %s doesn't exist." % self.pp_dir)
        
        self.img_dir = os.path.join(self.pp_dir, image_directory)
        if not os.path.isdir(self.img_dir):
            os.mkdir(self.img_dir)
        
        pv_output_dir = os.path.join(self.img_dir, "pv_outputs")
        if not os.path.isdir(pv_output_dir):
            os.mkdir(pv_output_dir)
        
        self.pyvista_dir = os.path.join(self.pp_dir, pyvista_basename)
        if not os.path.isdir(self.pyvista_dir):
            os.mkdir(self.pyvista_dir)
        
        self.summary_file = os.path.join(self.pp_dir, summary_filename)
        

        # Read visualization files
        # parse information of the output file
        try:
            time_between_graphical_output = self.idict['Postprocess']['Visualization']['Time between graphical output']
        except KeyError:
            time_between_graphical_output = 1e8 # default value

        try:
            graphical_output_format = self.idict['Postprocess']['Visualization']['Output format']
        except KeyError:
            graphical_output_format = "vtu" # default value

        self.visualization_df = None
        if self.statistic_df is not None:
            statistic_time = self.statistic_df["Time"]
            statistic_timestep = self.statistic_df["Time step number"]
            try:
                statistic_visualization_file_name = self.statistic_df["Visualization file name"]
            except KeyError:
                pass # self.visualization_df remains None in case no visualization file is generated
            else:
                not_nan_indexes, non_nan_visualization_file_name, matched_series_list = \
                    filter_and_match(statistic_visualization_file_name, statistic_time, statistic_timestep)

                
                data = {
                    "Vtu step": np.arange(0, matched_series_list[1].values.size, dtype=int) if matched_series_list else [],
                    "Index": not_nan_indexes,
                    "Visualization file name": non_nan_visualization_file_name.values,
                    "Time": matched_series_list[0].values if matched_series_list else [],
                    "Time step number": matched_series_list[1].values if matched_series_list else []
                }

                self.visualization_df = pd.DataFrame(data)
                if graphical_output_format == "vtu":
                    self.visualization_df['File Exists'] = self.visualization_df["Visualization file name"].apply(
                        lambda file_name: os.path.isfile(os.path.join(case_dir, file_name + ".pvtu"))
                    )
                else:
                    raise NotImplementedError()

                self.visualization_df.attrs["Time between graphical output"] = time_between_graphical_output

    def SummaryCaseVtuStep(self, ifile=None):
        '''
        Generate a Case Summary
        ofile (str): if this provided, output the csv summary
        '''
        my_assert(self.options != {}, ValueError, "The Case needs to be interpreted first")
        my_assert(self.visualization_df is not None, ValueError, "The Case doesn't have visualization outputs")
        
        # Get a summary of case status
        initial_adaptive_refinement = int(self.options['INITIAL_ADAPTIVE_REFINEMENT'])

        # Get the first visualization snapshot
        pvtu_step0 = self.get_pvtu_step(0)
        Time = self.visualization_df["Time"].iloc[pvtu_step0:]
        Time_step_number = self.visualization_df["Time step number"].iloc[pvtu_step0:]
        File_exists = self.visualization_df['File Exists'].iloc[pvtu_step0:]
        Vtu_step = np.arange(0, Time_step_number.size, dtype=int)
        Vtu_snapshot = self.get_pvtu_step(Vtu_step)

        self.summary_df = pd.DataFrame({
            "Vtu step": Vtu_step,
            "Time": Time,
            "Time step number": Time_step_number,
            "Vtu snapshot": Vtu_snapshot,
            "File Exists": File_exists
            })

        if ifile is not None and os.path.isfile(ifile): 
            self.SummaryCaseVtuStepUpdateFromFile(ifile, self.summary_df.copy(deep=True))
        
    def SummaryCaseVtuStepUpdateFromFile(self, ifile, summary_df_foo):
        '''
        Read a csv file and update values in self.summary_df
        Start from an exisiting pandas object summary_df_foo
        '''
        # start from old file
        assert(os.path.isfile(ifile))

        # rewrite the results from file
        self.summary_df = pd.read_csv(ifile)

        # Identify new rows in summary_df_foo
        old_vtu_steps = set(self.summary_df["Vtu step"])
        new_rows_mask = ~summary_df_foo["Vtu step"].isin(old_vtu_steps)
        new_rows = summary_df_foo[new_rows_mask]

        # Concatenate new rows to the existing summary
        self.summary_df = pd.concat([self.summary_df, new_rows], ignore_index=True)

        # Sort by "Vtu step"
        self.summary_df.sort_values("Vtu step", inplace=True)
        self.summary_df.reset_index(drop=True, inplace=True)

    def SummaryCaseVtuStepUpdateValue(self, field_name, vtu_step, value):
        '''
        Update the value of a give field at vtu_step with value
        '''
        # Get the matching index
        index_list = self.summary_df.index[self.summary_df["Vtu step"] == vtu_step].tolist()
        my_assert(len(index_list)==1, ValueError, "Given value of vtu_step should match exact one value in the recorded values")
        index = index_list[0]

        # assign value
        my_assert(field_name in self.summary_df.columns, ValueError, "Given %s is not an entry of summary" % field_name)
        self.summary_df.at[index, field_name] = value
    
    
    def SummaryCaseVtuStepExport(self, ofile):
        '''
        exprot summary based on vtu steps
        '''
        self.summary_df.to_csv(ofile, index=False)
        print("%s: saved file %s" % (func_name(), ofile))



    def resample_visualization_df(self, time_interval):

            resampled_df = resample_time_series_df(self.visualization_df, time_interval)
            resampled_df.attrs["Time between graphical output"] = self.visualization_df.attrs["Time between graphical output"]

            return resampled_df
    
    def Interpret(self, **kwargs):
        
        from hamageolib.utils.aspect.io import parse_entry_as_list

        # set model_type to default
        self.options["MODEL_TYPE"] = "default"

        # paths
        self.options["OUTPUT_DIRECTORY"] = self.output_dir
        self.options["VISUALIZATION_DIRECTORY"] = os.path.join(self.output_dir, "solution")
        self.options["PYVISTA_DIRECTORY"] = self.pyvista_dir
        self.options["IMAGE_DIRECTORY"] = self.img_dir

        # fastscape
        # todo_fs
        self.options["INCLUDE_FASTSCAPE"] = "False"
        if os.path.isdir(os.path.join(self.output_dir, "fastscape")):
            self.options["INCLUDE_FASTSCAPE"] = "True"
        self.options["PLOT_FASTSCAPE_CONTOURS"] = "False"

        # default operations
        self.options["ANIMATION"] = "False"

        # dimension
        dimension = int(self.idict['Dimension'])
        self.options['DIMENSION'] = dimension

        # geometry
        geometry = self.idict['Geometry model']['Model name']
        self.options['GEOMETRY'] = geometry

        if geometry == 'chunk':
            self.options["BOTTOM"]  = float(self.idict['Geometry model']['Chunk']['Chunk inner radius'])
            self.options["TOP"]  = float(self.idict['Geometry model']['Chunk']['Chunk outer radius'])
            self.options["LEFT"] = float(self.idict['Geometry model']['Chunk']['Chunk minimum longitude'])
            self.options["RIGHT"] = float(self.idict['Geometry model']['Chunk']['Chunk maximum longitude'])
            if dimension == 2:
                self.options["FRONT"] = None
                self.options["BACK"] = None
            elif dimension == 3:
                self.options["FRONT"] = float(self.idict['Geometry model']['Chunk']['Chunk minimum latitude'])
                self.options["BACK"] = float(self.idict['Geometry model']['Chunk']['Chunk maximum latitude'])
            else: 
                raise ValueError("%d is not a dimension option" % self.options['DIMENSION'])
            
        elif geometry == 'box':
            self.options["LEFT"] = 0.0
            self.options["RIGHT"] = float(self.idict['Geometry model']['Box']['X extent'])
            if dimension == 2:
                self.options["BOTTOM"] = 0.0
                self.options["TOP"]  = float(self.idict['Geometry model']['Box']['Y extent'])
                self.options["FRONT"] = None
                self.options["BACK"] = None
            elif dimension == 3:
                self.options["BOTTOM"] = 0.0
                self.options["TOP"]  = float(self.idict['Geometry model']['Box']['Z extent']) 
                self.options["FRONT"] = 0.0
                self.options["BACK"] = float(self.idict['Geometry model']['Box']['Y extent'])
            else: 
                raise ValueError("%d is not a dimension option" % self.options['DIMENSION'])

        # adaptive mesh
        self.options['INITIAL_ADAPTIVE_REFINEMENT'] = self.idict['Mesh refinement'].get('Initial adaptive refinement', '0')

        # whether postprocessers are run on initial refinement
        self.options["PP_INITIAL_REFINEMENT"] = str_to_bool_int(self.idict["Mesh refinement"].get("Run postprocessors on initial refinement", 'false'))

        # composition fields
        self.options['COMPOSITION_FIELDS'] = []
        try:
            names_of_fields = parse_entry_as_list(self.idict["Compositional fields"]["Names of fields"])
        except KeyError:
            pass
        else:
            self.options['COMPOSITION_FIELDS'] = names_of_fields

        # get the graphical steps
        # first make sure a summary is generated
        # Interpret the visualization information
        # The float(x) is added explicitly to convert numpy float object to
        # normal float object.
        vtu_step = kwargs.get("step", None)
        
        if self.summary_df is None and (self.visualization_df is not None):
            # Summary based on the visualization steps
            self.SummaryCaseVtuStep(ifile=self.summary_file)
        
        if vtu_step is None:
            if self.visualization_df is not None:
                self.options['GRAPHICAL_TIMES'] = self.summary_df["Time"].to_list()
                self.options['GRAPHICAL_STEPS'] = [float(x) for x in self.summary_df["Vtu step"].to_list()]
                self.options['GRAPHICAL_TIME_STEPS'] = self.summary_df["Time step number"].to_list()
            else:
                self.options['GRAPHICAL_TIMES'] = None
                self.options['GRAPHICAL_STEPS'] = None
                self.options['GRAPHICAL_TIME_STEPS'] = None
        else:
            row_idx = self.summary_df[self.summary_df["Vtu step"] == vtu_step].index[0]
            self.options['GRAPHICAL_STEPS'] = [vtu_step]
            self.options['GRAPHICAL_TIMES'] = [float(self.summary_df.loc[row_idx, "Time"])]
            self.options['GRAPHICAL_TIME_STEPS'] = [self.summary_df.loc[row_idx, "Time step number"]]

        # dynamic pressure
        # data types
        self.options["HAS_DYNAMIC_PRESSURE"] = '0'
        try:
            visualization_output_variables = self.idict['Postprocess']['Visualization']['List of output variables']
        except KeyError:
            pass
        else:
            if re.match('.*nonadiabatic\ pressure', visualization_output_variables):
                self.options["HAS_DYNAMIC_PRESSURE"] = '1'

        # reserve some addition options
        for i in range(100):
            key = "FOO%02d" % i
            self.options[key] = 0

    def get_pvtu_step(self, vtu_step):
        '''
        Compute the corresponding .pvtu step index from a given .vtu step.
        Parameters:
            vtu_step (int or array): Index of the .vtu file step.
        Returns:
            pvtu_step (int or array): Adjusted .pvtu step index, offset by initial adaptive refinement
                             if `PP_INITIAL_REFINEMENT` option is enabled.
        Notes:
            `.pvtu` files represent parallel data aggregation steps, and may require shifting
            when adaptive refinement is applied at the beginning of the simulation.
        '''

        # If initial refinement was used, offset the step index by required refinement levels
        if self.options["PP_INITIAL_REFINEMENT"]:
            pvtu_step = vtu_step + int(self.options['INITIAL_ADAPTIVE_REFINEMENT'])
        else:
            pvtu_step = vtu_step  # Otherwise, .pvtu and .vtu steps align directly

        return pvtu_step
    
    def retrieve_visualization_file(self, visualization_snapshot_step):
        '''
        Retrieve the visualization file name corresponding to a given VTU/PVTU snapshot step.
        This function also reset the VISUALIZATION_FILE_DIRECTORY variable

        Parameters:
            visualization_snapshot_step (int):
                Visualization snapshot number stored in the summary dataframe.

        Returns:
            visualization_file_name (str):
                Name of the visualization file associated with the matching time step.

        Attributes used:
            self.summary_df (pandas.DataFrame):
                DataFrame containing mappings between visualization snapshots
                and simulation time step numbers.

            self.visualization_df (pandas.DataFrame):
                DataFrame containing mappings between simulation time steps
                and visualization file names.
        '''

        assert(self.summary_df is not None)
        assert(self.visualization_df is not None)

        # locate matching entry in summary dataframe
        summary_mask = (
            self.summary_df["Vtu snapshot"] == visualization_snapshot_step
        )

        assert summary_mask.any(), (
            "Could not find a matching entry in summary_df for "
            f"visualization_snapshot_step={visualization_snapshot_step}. "
            f"Available Vtu snapshot range: "
            f"[{self.summary_df['Vtu snapshot'].min()}, "
            f"{self.summary_df['Vtu snapshot'].max()}]. "
            f"Think of updating the case summary.csv file."
        )

        simulation_time_step = (
            self.summary_df
            .loc[summary_mask, "Time step number"]
            .iloc[0]
        )

        # locate matching visualization file
        visualization_mask = (
            self.visualization_df["Vtu step"] == visualization_snapshot_step
        )

        available_timesteps = sorted(
            self.visualization_df["Time step number"].dropna().unique()
        )

        assert visualization_mask.any(), (
            "Could not find a matching visualization entry for "
            f"simulation_time_step={simulation_time_step}. "
            f"Available timestep range: "
            f"[{available_timesteps[0]}, {available_timesteps[-1]}], "
            f"count={len(available_timesteps)}, "
            f"head={available_timesteps[:10]}, "
            f"tail={available_timesteps[-10:]}. "
            f"Think of updating the case summary.csv file."
        )

        visualization_file_name = (
            self.visualization_df
            .loc[visualization_mask, "Visualization file name"]
            .iloc[0]
        )

        # Reset the visualization directory to the parental
        # directory where we find this file
        self.options["VISUALIZATION_DIRECTORY"] = \
            os.path.join(self.case_dir, os.path.dirname(visualization_file_name))

        return visualization_file_name
            
class CASE_SUMMARY:

    def __init__(self, **kwargs):

        # initiate a data object to save the case summary
        self.df = pd.DataFrame(columns=["basename", "name", "end time step", "end time", "wall clock", "abs path"])

        units_map = {}
        units_map["basename"] = None
        units_map["name"] = None
        units_map["end time step"] = None
        units_map["end time"] = 'yr'
        units_map["wall clock"] = 'hr'
    
        self.df.attrs["units"] = units_map

        self.CASE_OPTIONS = CASE_OPTIONS


    def update_single_case(self, abs_path):
        """
        Updates or adds a new case entry in the DataFrame based on the provided absolute path.
        If an existing row is updated, non-trivial values (non-None, non-empty) from the original row 
        are preserved over default None values in the new entry.

        Parameters:
            self.df (pandas.DataFrame): The DataFrame containing case entries.
            abs_path (str): The absolute path of the case to update or add.

        Returns:
            pandas.DataFrame: The updated DataFrame with the modified or new case entry.

        Notes:
            - If `abs_path` already exists in the DataFrame, the corresponding row is updated.
            - If `abs_path` is new, a new row is appended to the DataFrame with default values.
            - When updating an existing row, None values in `new_row` are replaced with original row values.
        """

        # Define new row data with default placeholders
        new_row, Case_Options = self.update_single_case_attributes(abs_path)

        # Check if the absolute path already exists in the DataFrame
        abs_path_1 = os.path.abspath(abs_path)
        existing_index = self.df[self.df["abs path"] == abs_path_1].index

        if not existing_index.empty:
            # If abs_path exists, preserve non-trivial values from the existing row
            existing_row = self.df.loc[existing_index].to_dict(orient="records")[0]  # Convert to dictionary

            # Merge values, keeping existing non-trivial values over None values in new_row
            merged_row = {key: existing_row[key] if new_row[key] in [None, ""] and existing_row[key] not in [None, ""] 
                        else new_row[key] 
                        for key in new_row}

            # Update the row in the DataFrame
            self.df.loc[existing_index, :] = merged_row

        else:
            # If abs_path does not exist, append a new row
            self.df = pd.concat([self.df, pd.DataFrame([new_row])], ignore_index=True)


    def update_single_case_attributes(self, abs_path):
        """
        Updates or adds a new case entry in the DataFrame based on the provided absolute path.
        This is the one function to reload for different project.

        Parameters:
            df (pandas.DataFrame): The DataFrame containing case entries.
            abs_path (str): The absolute path of the case to update or add.
        """
        Case_Options = CASE_OPTIONS(abs_path)

        try: 
            new_row = {
                "basename": os.path.basename(abs_path),
                "name": None,  # Placeholder for name
                "end time step": Case_Options.time_df["Time step number"].iloc[-1],  # end time step
                "end time": Case_Options.time_df["Time"].iloc[-1],  # end time
                "wall clock": Case_Options.time_df["Corrected Wall Clock"].iloc[-1],  # wall clock
                "abs path": os.path.abspath(abs_path)  # absolute path
            }
        except IndexError:
            new_row = {
                "basename": os.path.basename(abs_path),
                "name": None,  # Placeholder for name
                "end time step": 0.0,  # end time step
                "end time": 0.0,  # end time
                "wall clock": 0.0,  # wall clock
                "abs path": os.path.abspath(abs_path)  # absolute path
            }

        return new_row, Case_Options


def df_to_latex(df, output_file=None, columns=None):
    """
    Converts a pandas DataFrame to a LaTeX table while preserving selected column names.

    Parameters:
        df (pandas.DataFrame): The DataFrame to convert.
        output_file (str, optional): Path to save the LaTeX table (if provided).
        columns (list of str, optional): List of column names to include in the LaTeX table. 
                                         If None, all columns are included.

    Returns:
        str: LaTeX formatted table as a string.

    Notes:
        - If `columns` is provided, only those columns are included.
        - Uses `to_latex()` with formatting options for better readability.
        - If `output_file` is specified, saves the LaTeX table instead of returning it.
    """

    # If specific columns are provided, filter the DataFrame
    if columns:
        df = df[columns]

    # Convert DataFrame to LaTeX format
    latex_table = df.to_latex(index=False, column_format="l" + "c" * (df.shape[1] - 1))

    # Save to file if an output path is provided
    if output_file:
        with open(output_file, "w") as f:
            f.write(latex_table)
        return f"LaTeX table saved to {output_file}"

    return latex_table

    

def find_case_files(directory_path):
    """
    Determines whether a given directory contains a case based on the presence of a .prm file.
    If a .prm file is found, the function also checks for a corresponding .wb file.
    
    Selection criteria:
    - The function first looks for "case.prm" as the preferred .prm file. If not found, 
      it selects the first available .prm file in the directory.
    - If a .prm file is found, the function then searches for a .wb file.
    - The function prioritizes "case.wb" as the preferred .wb file. If not found, 
      it selects the first available .wb file in the directory.
    
    Parameters:
        directory_path (str): Path to the directory being checked.

    Returns:
        tuple (str or None, str or None): A tuple containing:
            - The absolute path to the selected .prm file, or None if no .prm file is found.
            - The absolute path to the selected .wb file, or None if no .wb file is found.

    Notes:
        - If no .prm file exists, the function returns (None, None).
        - If no .wb file exists, only the .prm file path is returned with None for .wb.
    """

    # Ensure the provided path is a valid directory
    if not os.path.isdir(directory_path):
        return None, None

    # List all .prm and .wb files in the directory
    prm_files = sorted([f for f in os.listdir(directory_path) if f.endswith(".prm")])
    wb_files = sorted([f for f in os.listdir(directory_path) if f.endswith(".wb")])

    # Determine the .prm file
    prm_file = os.path.abspath(os.path.join(directory_path, "case.prm")) if "case.prm" in prm_files else (
        os.path.join(directory_path, prm_files[0]) if prm_files else None
    )

    # Determine the .wb file (only if a .prm file exists)
    wb_file = None
    if prm_file:
        wb_file = os.path.abspath(os.path.join(directory_path, "case.wb")) if "case.wb" in wb_files else (
            os.path.join(directory_path, wb_files[0]) if wb_files else None
        )

    return prm_file, wb_file


def parse_log_file_for_time_info(log_file_path, output_path, **kwargs):
    """
    Parses a log file to extract visualization snapshot information using an AWK script.

    Args:
        log_file_path (str): Path to the input log file containing snapshot data.
        output_path (str): Path to save the extracted snapshot information.
        **kwargs: Additional optional arguments:
            - debug (bool): If True, prints the executed command and its output for debugging purposes. Defaults to False.

    Details:
        - The function uses an AWK script to process the log file. The script's path is determined relative
          to the script's directory.
        - The `subprocess.run` command executes the AWK script with the provided log file and output path.
        - If `debug` is enabled, the executed command and the captured output are printed.

    Notes:
        - Ensure the AWK script (`parse_snapshots.awk`) exists at the expected relative location.
        - The output path should be writable, and the input log file should be readable.

    Example:
        parse_log_file_for_visualization_snapshots(
            log_file_path="/path/to/log_file.log",
            output_path="/path/to/output.txt",
            debug=True
        )
    """
    debug = kwargs.get("debug", False)

    awk_configuration_file = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "scripts/awk/parse_block_output.awk"))
    assert(os.path.isfile(awk_configuration_file))

    with open(output_path, "w") as fout: 
        completed_process = subprocess.run(
            ["awk", "-f", awk_configuration_file, log_file_path],
            stdout=fout,
            stderr=subprocess.PIPE, 
            text=True
        )

    if debug: 
        print(f"Executed command:", completed_process.args)  # Debug: show the executed command
        # print(f"Output:\n", completed_process.stdout)  # Debug: show the captured output
        print(f"Error:\n", completed_process.stderr)  # Debug: show the captured output


def parse_log_file_for_header_info(log_file_path, **kwargs):
    """
    Parses a log file to extract header information using an AWK script.

    Args:
        log_file_path (str): Path to the input log file containing snapshot data.
        **kwargs: Additional optional arguments:
            - debug (bool): If True, prints the executed command and its output for debugging purposes. Defaults to False.

    Details:
        - The function uses an AWK script to process the log file. The script's path is determined relative
          to the script's directory.
        - The `subprocess.run` command executes the AWK script with the provided log file and output path.
        - If `debug` is enabled, the executed command and the captured output are printed.

    Notes:
        - Ensure the AWK script (`parse_snapshots.awk`) exists at the expected relative location.
        - The output path should be writable, and the input log file should be readable.

    Example:
        parse_log_file_for_header_info(
            log_file_path="/path/to/log_file.log",
            debug=True
        )
    """
    debug = kwargs.get("debug", False)

    awk_configuration_file = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "scripts", "awk", "parse_block_header.awk"))
    assert(os.path.isfile(awk_configuration_file))

    completed_process = subprocess.run(
        ["awk", "-f", awk_configuration_file, log_file_path],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, 
        text=True
    )

    results = completed_process.stdout.split("\n")[1]
    
    if debug: 
        print(f"Executed command:", completed_process.args)  # Debug: show the executed command
        print(f"Output:\n", completed_process.stdout)  # Debug: show the captured output
        print(f"Error:\n", completed_process.stderr)  # Debug: show the captured output

    return strip_and_split(results)


def parse_log_file_for_solver_info(log_file_path, output_path, **kwargs):
    """
    Parses a log file to solver information using an awk script.

    Args:
        log_file_path (str): Path to the input log file containing snapshot data.
        output_path (str): Path to save the extracted snapshot information.
        **kwargs: Additional optional arguments:
            - debug (bool): If True, prints the executed command and its output for debugging purposes. Defaults to False.

    Details:
        - The function uses an AWK script to process the log file. The script's path is determined relative
          to the script's directory.
        - The `subprocess.run` command executes the AWK script with the provided log file and output path.
        - If `debug` is enabled, the executed command and the captured output are printed.

    Notes:
        - Ensure the AWK script exists at the expected relative location.
        - The output path should be writable, and the input log file should be readable.

    Example:
        parse_log_file_for_solver_info(
            log_file_path="/path/to/log_file.log",
            output_path="/path/to/output.txt",
            debug=True
        )
    """
    debug = kwargs.get("debug", False)
    major_version = kwargs.get("major_version", 2)

    awk_configuration_file = None
    if major_version == 2:
        awk_configuration_file = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "scripts", "awk", "parse_block_newton_v2_6_0.awk"))
    elif major_version == 3:
        awk_configuration_file = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "scripts", "awk", "parse_block_newton_v3_1_0.awk"))
    else:
        raise NotImplementedError()

    assert(os.path.isfile(awk_configuration_file))

    with open(output_path, "w") as fout: 
        completed_process = subprocess.run(
            ["awk", "-f", awk_configuration_file, log_file_path],
            stdout=fout,
            stderr=subprocess.PIPE, 
            text=True
        )

    if debug: 
        print(f"Executed command:", completed_process.args)  # Debug: show the executed command
        # print(f"Output:\n", completed_process.stdout)  # Debug: show the captured output
        print(f"Error:\n", completed_process.stderr)  # Debug: show the captured output


def parse_log_file_for_time_info_to_pd(log_file_path, **kwargs):
    """
    Parses an ASPECT log file to extract time step and wall clock time information, 
    corrects for restarts, and returns a pandas DataFrame with the corrected wall clock times.

    Parameters:
        log_file_path (str): Path to the ASPECT log file.
        **kwargs: ``output_directory`` selects an existing writable folder for
            the intermediate file. By default, use the log file directory.
            Other arguments are passed to `parse_log_file_for_time_info`.

    Returns:
        pandas.DataFrame: A DataFrame containing:
            - "Time step number": The recorded time step index.
            - "Wall Clock": The original wall clock time recorded in the log.
            - "Corrected Wall Clock": The adjusted wall clock time accounting for restarts.

    Raises:
        AssertionError: If the parsed output file is not generated successfully.

    Notes:
        - The function first processes the log file using `parse_log_file_for_time_info`, 
          which extracts time information and stores it in an intermediate file.
        - It then loads the parsed data using `read_aspect_header_file`.
        - The function detects simulation restarts, where the wall clock time resets to zero, 
          and accumulates previous wall clock times to maintain a continuous time record.
    """

    output_directory = kwargs.pop("output_directory", None)
    if output_directory is None:
        output_directory = os.path.dirname(log_file_path)
    awk_output_path = os.path.join(output_directory, "parse_time_info_results")

    parse_log_file_for_time_info(log_file_path, awk_output_path, **kwargs)

    assert(os.path.isfile(awk_output_path))

    # Correct for restart
    time_dat = read_aspect_header_file(awk_output_path)

    corrected_wall_clock = time_dat["Wall Clock"].copy()

    offset = 0.0 # Track cumulative shift

    for i in range(1, len(time_dat)):
        # Detected a restart, add the last wall clock time before restart
        if (time_dat["Time step number"].iloc[i] <= time_dat["Time step number"].iloc[i - 1]) or\
            (time_dat["Wall Clock"].iloc[i] <= time_dat["Wall Clock"].iloc[i - 1]):
            offset += time_dat["Wall Clock"].iloc[i - 1]
        
        # Apply offset
        corrected_wall_clock.iloc[i] += offset

    time_dat["Corrected Wall Clock"] = corrected_wall_clock

    return time_dat



# Parse run time results
def parse_log_file_for_visualization_snapshots(log_file_path, output_path, **kwargs):
    """
    Parses a log file to extract visualization snapshot information using an AWK script.

    Args:
        log_file_path (str): Path to the input log file containing snapshot data.
        output_path (str): Path to save the extracted snapshot information.
        **kwargs: Additional optional arguments:
            - debug (bool): If True, prints the executed command and its output for debugging purposes. Defaults to False.

    Details:
        - The function uses an AWK script to process the log file. The script's path is determined relative
          to the script's directory.
        - The `subprocess.run` command executes the AWK script with the provided log file and output path.
        - If `debug` is enabled, the executed command and the captured output are printed.

    Notes:
        - Ensure the AWK script (`parse_snapshots.awk`) exists at the expected relative location.
        - The output path should be writable, and the input log file should be readable.

    Example:
        parse_log_file_for_visualization_snapshots(
            log_file_path="/path/to/log_file.log",
            output_path="/path/to/output.txt",
            debug=True
        )
    """
    debug = kwargs.get("debug", False)

    awk_configuration_file = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "scripts/awk/parse_snapshots.awk"))
    assert(os.path.isfile(awk_configuration_file))

    with open(output_path, "w") as fout: 
        completed_process = subprocess.run(
            ["awk", "-f", awk_configuration_file, log_file_path],
            stdout=fout,
            stderr=subprocess.PIPE, 
            text=True
        )

    if debug: 
        print(f"Executed command:", completed_process.args)  # Debug: show the executed command
        # print(f"Output:\n", completed_process.stdout)  # Debug: show the captured output
        print(f"Error:\n", completed_process.stderr)  # Debug: show the captured output



def parse_case_log(case_dir, **kwargs):
    """
    Parses a case directory's log file to extract and process visualization snapshot data.

    Args:
        case_dir (str): The directory containing the case data, including the log file to be processed.
        **kwargs: Additional optional arguments:
            - output directory (str): The name of the subdirectory within `case_dir` where the log file is located. Defaults to "output".
            - debug (bool): If True, enables debug output for logging and executed actions. Defaults to False.

    Details:
        - The function identifies the log file (`log.txt`) in the specified `case_dir` and creates necessary temporary directories
          for processing the output.
        - If the log file or output directories do not exist, they are created as needed.
        - Calls `parse_log_file_for_visualization_snapshots` to process the log file using an AWK script.
        - Ensures the existence of the processed output file after the AWK script execution.

    Steps:
        1. Validates the presence of `log.txt` in the specified case directory.
        2. Creates a temporary directory (`temp`) and a subdirectory (`awk_outputs`) to store intermediate results.
        3. Removes any pre-existing output file (`snapshots_outputs`) to ensure clean processing.
        4. Processes the log file using the `parse_log_file_for_visualization_snapshots` function.
        5. Verifies the successful creation of the output file.
        6. If debug mode is enabled, logs actions and created files.

    Example:
        parse_case_log(
            case_dir="/path/to/case_directory",
            output_directory="output",
            debug=True
        )
    """
    _output = kwargs.get("output directory", "output")
    debug = kwargs.get("debug", False)

    log_file = os.path.join(case_dir, _output, "log.txt")
    assert(os.path.isfile(log_file))

    temp_dir = os.path.join(case_dir, "temp")
    if not os.path.isdir(temp_dir):
        os.mkdir(temp_dir)
    
    temp_dir1 = os.path.join(case_dir, "temp", "awk_outputs")
    if not os.path.isdir(temp_dir1):
        os.mkdir(temp_dir1)

    output_file = os.path.join(temp_dir1, "snapshots_outputs")
    if os.path.isfile(output_file):
        os.remove(output_file)
 
    parse_log_file_for_visualization_snapshots(log_file, output_file, debug=debug)

    assert(os.path.isfile(output_file))

    if debug:
        print("created file %s" % output_file)


def filter_and_match(series1, *args):
    """
    Filters and matches values between a primary pandas Series and multiple other Series.
    The primary Series (series1) may contain NaN values, and the function matches corresponding values 
    from other Series based on the non-NaN indexes of series1.

    Args:
        series1 (pd.Series): The primary pandas Series object (may contain NaN values).
        *args: A variable number of pandas Series objects to match against series1.

    Returns:
        tuple: A tuple containing:
            - indexes (pd.Index): The indexes of non-NaN values in `series1`.
            - non_nan_first (pd.Series): The non-NaN values in `series1`.
            - matched_series_list (list of pd.Series): A list of Series objects corresponding to 
              the non-NaN indexes in `series1` from the provided `*args`.
    """
    # Get the indexes where `series1` is not NaN
    not_nan_indexes = series1.dropna().index

    # Get the corresponding non-NaN values in `series1`
    non_nan_first = series1.loc[not_nan_indexes]

    # Get the corresponding values for all Series in *args
    matched_series_list = [series.loc[not_nan_indexes] for series in args]

    return not_nan_indexes, non_nan_first, matched_series_list


def resample_time_series_df(target_df, time_interval, time_column="Time"):
    """
    Resamples the DataFrame based on a given time interval from the "Time" column.

    Args:
        target_df (pd.DataFrame): The DataFrame to be resampled.
        time_interval (float): The time interval for resampling.
        time_column (str): The column name representing time. Defaults to "Time".

    Returns:
        pd.DataFrame: A resampled DataFrame containing rows closest to the specified time intervals.
    """
    # Sort the DataFrame by the time column
    target_df = target_df.sort_values(by=time_column)

    # Identify resampling intervals
    time_min = target_df[time_column].min()
    time_max = target_df[time_column].max()
    resample_points = pd.Series(
        [time_min + i * time_interval for i in range(int((time_max - time_min) / time_interval) + 1)]
    )

    # Find the closest rows to each resampling point
    resampled_rows = []
    for target_time in resample_points:
        # Calculate absolute differences
        time_diffs = (target_df[time_column] - target_time).abs()
        min_diff = time_diffs.min()
        
        # Get all rows with the same minimum difference
        closest_rows = target_df[time_diffs == min_diff]
        
        # Select the last row among those equidistant
        closest_row = closest_rows.iloc[-1]
        resampled_rows.append(closest_row)

    # Create a new DataFrame with the resampled rows
    resampled_df = pd.DataFrame(resampled_rows)

    return resampled_df


class VISIT_OPTIONS_TWOD(VISIT_OPTIONS_BASE, CASE_OPTIONS):
    """
    parse .prm file to a option file that bash can easily read
    """

    def __init__(self, case_dir):
        CASE_OPTIONS.__init__(self, case_dir)
        VISIT_OPTIONS_BASE.__init__(self, case_dir)

    def Interpret(self, **kwargs):
        """
        Interpret the inputs, to be reloaded in children
        kwargs: options
            last_step(list): plot the last few steps
        """
        # call function from parent
        CASE_OPTIONS.Interpret(self, **kwargs)
        VISIT_OPTIONS_BASE.Interpret(self, **kwargs)
        
        additional_fields = [] # initiate the additional fields list

        # default settings
        self.options['IF_PLOT_SHALLOW'] = kwargs.get('if_plot_shallow', "False") # plot the shallow part of the slab.
        self.options["PLOT_TYPES"] = str(kwargs.get('plot_types', ["upper_mantle"]))
        self.options['IF_EXPORT_SLAB_MORPH'] = 'False'
        self.options['IF_PLOT_SLAB'] = 'True'
        self.options['GLOBAL_UPPER_MANTLE_VIEW_BOX'] = 0.0
        self.options['ROTATION_ANGLE'] = 0.0
        self.options['PLOT_SLAB_INTERFACE_POINTS'] = kwargs.get("plot_slab_interface_points", "False")
        self.options['PLOT_MDD_EXTRACT_PROFILE_POINTS'] = kwargs.get("plot_mdd_extract_profile_points", "False")
        self.options['PLOT_MDD_EXTRACT_PROFILE_DEPTHS'] = kwargs.get("plot_mdd_extract_profile_depths", [])
        self.options["PLOT_T_SHALLOW_CONTOURS"] = kwargs.get("plot_T_shallow_contours", "False")
        self.options["PLOT_P_TRANS_CONTOURS"] = kwargs.get("plot_P_trans_contours", "False")
        self.options["PLOT_P_TRANS_CONTOUR_LEVELS"] = kwargs.get("plot_P_trans_contour_levels", np.arange(1.5e9, 2.6e9, 0.1e9).tolist())
        self.options["PLOT_CRUST_CONTOUR_LEVEL"] = kwargs.get("plot_crust_contour_level", 0.8)
        self.options["PLOT_NON_ADIABATIC_PRESSURE_RANGE"] = kwargs.get("plot_non_adiabatic_pressure_range", [-200e6, 200e6])
        

        # additional inputs
        rotation_plus = kwargs.get("rotation_plus", 0.0) # additional rotation

        # try using the value for the background
        try:
            self.options['ETA_MIN'] =\
                string2list(self.idict['Material model']['Visco Plastic TwoD']['Minimum viscosity'], float)[0]
        except ValueError:
            eta_min_inputs =\
                COMPOSITION(self.idict['Material model']['Visco Plastic TwoD']['Minimum viscosity']) 
            self.options['ETA_MIN'] = eta_min_inputs.data['background'][0] # use phases
        try:
            self.options['ETA_MAX'] =\
                string2list(self.idict['Material model']['Visco Plastic TwoD']['Maximum viscosity'], float)[0]
        except ValueError:
            eta_max_inputs =\
                COMPOSITION(self.idict['Material model']['Visco Plastic TwoD']['Maximum viscosity']) 
            self.options['ETA_MAX'] = eta_max_inputs.data['background'][0] # use phases
        # self.options['IF_DEFORM_MECHANISM'] = value.get('deform_mechanism', 0)
        self.options['IF_DEFORM_MECHANISM'] = 1
        # crustal layers
        
        is_crust_2l = False
        composition_fields = []
        temp_list = self.idict['Compositional fields']['Names of fields'].split(",")
        for temp in temp_list:
            temp1 = re_neat_word(temp)
            if temp1 != "":
                composition_fields.append(temp1)
        if "spcrust_up" in composition_fields:
            is_crust_2l = True
        # currently only works for chunk geometry
        if self.options['GEOMETRY'] == 'chunk':
            sp_age = -1.0
            ov_age = -1.0
            Ro = 6371e3
            try:
                index = find_wb_feature(self.wb_dict, "Subducting plate")
                index1 = find_wb_feature(self.wb_dict, "Overiding plate")
            except KeyError:
                # either there is no wb file found, or the feature 'Subducting plate' is not defined
                sp_age = -1.0
                ov_age = -1.0
            else:
                feature_sp = self.wb_dict['features'][index]
                feature_ov = self.wb_dict['features'][index1]
                trench_angle = feature_sp["coordinates"][2][0]
                spreading_velocity = feature_sp["temperature models"][0]["spreading velocity"]
                sp_age = trench_angle * np.pi / 180.0 * Ro/ spreading_velocity 
                ov_age = feature_ov["temperature models"][0]["plate age"]
            self.options['SP_AGE'] = sp_age
            self.options['OV_AGE'] =  ov_age
        elif self.options['GEOMETRY'] == 'box':
            self.options['BOX_LENGTH'] = self.idict["Geometry model"]["Box"]["X extent"]
            self.options['BOX_THICKNESS'] = self.idict["Geometry model"]["Box"]["Y extent"]

            sp_age = -1.0
            ov_age = -1.0
            try:
                
                index = find_wb_feature(self.wb_dict, 'Subducting plate')
                index1 = find_wb_feature(self.wb_dict, "Overiding plate")
                feature_sp = self.wb_dict['features'][index]
                feature_ov = self.wb_dict['features'][index1]
                trench_x = feature_sp["coordinates"][2][0]
                spreading_velocity = feature_sp["temperature models"][0]["spreading velocity"]
                sp_age = trench_x / spreading_velocity 
                ov_age = feature_ov["temperature models"][0]["plate age"]
            except KeyError:
                # either there is no wb file found, or the feature 'Subducting plate' is not defined
                sp_age = -1.0
                ov_age = -1.0
                pass
            self.options['SP_AGE'] = sp_age
            self.options['OV_AGE'] =  ov_age
        else:
            raise ValueError("Geometry should be \"chunk\" or \"box\"")
        # rotation of the domain
        if self.options['GEOMETRY'] == 'chunk':
            try:
                index = find_wb_feature(self.wb_dict, 'Subducting plate')
            except KeyError:
                # either there is no wb file found, or the feature 'Subducting plate' is not defined
                rotation_angle = 52.0 + rotation_plus
            else:
                # rotate to center on the slab
                feature_sp = self.wb_dict['features'][index]
                rotation_angle = 90.0 - feature_sp["coordinates"][2][0] - 2.0 + rotation_plus
            self.options['ROTATION_ANGLE'] = rotation_angle
        elif self.options['GEOMETRY'] == 'box':
            try:
                index = find_wb_feature(self.wb_dict, 'Subducting plate')
            except KeyError:
                # either there is no wb file found, or the feature 'Subducting plate' is not defined
                trench_x = 4e6
            else:
                # reset the view point
                feature_sp = self.wb_dict['features'][index]
                trench_x = feature_sp["coordinates"][2][0]
            window_width = 1.8e6
            self.options['GLOBAL_UPPER_MANTLE_VIEW_BOX'] =\
            "(%.4e, %.4e, 1.9e6, 2.9e6)" % (trench_x - window_width/2.0, trench_x + window_width/2.0)
        else:
            raise ValueError("Geometry should be \"chunk\" or \"box\"")
        # Slab configuration
        index = find_wb_feature(self.wb_dict, 'Subducting plate')
        feature_sp = self.wb_dict['features'][index]
        # shear zone:
        #   the initial thickness is parsed from the wb file
        #   parse the cutoff depth if the viscosity is decoupled from the eclogite transition
        use_lookup_table_morb = self.idict['Material model']['Visco Plastic TwoD'].get("Use lookup table morb", 'false')
        sz_method = 0
        if use_lookup_table_morb == 'true':
            phase_rheology_mixing_models_str = self.idict['Material model']['Visco Plastic TwoD'].get('Phase rheology mixing models', "0, 0, 0, 0, 0")
            phase_rheology_mixing_models = string2list(phase_rheology_mixing_models_str, int)
            sz_method = phase_rheology_mixing_models[1]
        elif use_lookup_table_morb == 'false':
            pass
        else:
            raise ValueError()
        self.options["SHEAR_ZONE_METHOD"] = sz_method
        self.options["INITIAL_SHEAR_ZONE_THICKNESS"] = feature_sp["composition models"][0]["max depth"]
        decoupling_eclogite_viscosity = self.idict['Material model']['Visco Plastic TwoD'].get('Decoupling eclogite viscosity', 'false')
        if decoupling_eclogite_viscosity == 'true':
            self.options["SHEAR_ZONE_CUTOFF_DEPTH"] = float(self.idict['Material model']['Visco Plastic TwoD']["Eclogite decoupled viscosity"]["Decoupled depth"])
        else:
            self.options["SHEAR_ZONE_CUTOFF_DEPTH"] = -1.0
        #  the shear zone constant viscosity is calculated from the prefactor of spcrust
        A_diff_inputs = COMPOSITION(self.idict['Material model']['Visco Plastic TwoD']['Prefactors for diffusion creep'])
        
        if is_crust_2l:
            self.options["N_CRUST"] = 2
            self.options["SHEAR_ZONE_CONSTANT_VISCOSITY"] = 1.0 / 2.0 / A_diff_inputs.data['spcrust_up'][0] # use phases
        else:
            self.options["N_CRUST"] = 1
            self.options["SHEAR_ZONE_CONSTANT_VISCOSITY"] = 1.0 / 2.0 / A_diff_inputs.data['spcrust'][0] # use phases
        # yield stress
        try:
            self.options["MAXIMUM_YIELD_STRESS"] = float(self.idict['Material model']['Visco Plastic TwoD']["Maximum yield stress"])
        except KeyError:
            self.options["MAXIMUM_YIELD_STRESS"] = 1e8

        # peierls rheology
        try:
            include_peierls_rheology = self.idict['Material model']['Visco Plastic TwoD']['Include Peierls creep']
            if include_peierls_rheology == 'true':
                self.options['INCLUDE_PEIERLS_RHEOLOGY'] = True
            else:
                self.options['INCLUDE_PEIERLS_RHEOLOGY'] = False
        except KeyError:
            self.options['INCLUDE_PEIERLS_RHEOLOGY'] = False

        # reference trench point
        self.options['THETA_REF_TRENCH'] = 0.0  # initial value
        if self.options['GEOMETRY'] == 'chunk':
            try:
                index = find_wb_feature(self.wb_dict, 'Subducting plate')
            except KeyError:
                # either there is no wb file found, or the feature 'Subducting plate' is not defined
                theta_ref_trench = 0.63
            else:
                # rotate to center on the slab
                feature_sp = self.wb_dict['features'][index]
                theta_ref_trench = feature_sp["coordinates"][2][0] / 180.0 * np.pi
        elif self.options['GEOMETRY'] == 'box':
            try:
                index = find_wb_feature(self.wb_dict, 'Subducting plate')
            except KeyError:
                # either there is no wb file found, or the feature 'Subducting plate' is not defined
                # for the box geometry, this is the x distance of the trench
                theta_ref_trench = 4000000.0
            else:
                # rotate to center on the slab
                feature_sp = self.wb_dict['features'][index]
                theta_ref_trench = feature_sp["coordinates"][2][0]        
        else:
            raise ValueError("Value of geometry must be either \"chunk\" or \"box\"")
        self.options['THETA_REF_TRENCH'] = theta_ref_trench
        if "metastable" in self.idict["Compositional fields"]["Names of fields"]:
            self.options['INCLUDE_METASTABLE'] = "True"
            additional_fields.append("metastable")
        else:
            self.options['INCLUDE_METASTABLE'] = "False"
        
        self.options["ADDITIONAL_FIELDS"] = str(additional_fields) # prescribe additional fields


    def vtk_options(self, **kwargs):
        '''
        options of vtk scripts
        '''
        # call function from parent
        VISIT_OPTIONS_BASE.vtk_options(self, **kwargs)
        # reference trench point
        self.options['THETA_REF_TRENCH'] = 0.0  # initial value
        if self.options['GEOMETRY'] == 'chunk':
            try:
                index = find_wb_feature(self.wb_dict, 'Subducting plate')
            except KeyError:
                # either there is no wb file found, or the feature 'Subducting plate' is not defined
                theta_ref_trench = 0.63
            else:
                # rotate to center on the slab
                feature_sp = self.wb_dict['features'][index]
                theta_ref_trench = feature_sp["coordinates"][2][0] / 180.0 * np.pi
        elif self.options['GEOMETRY'] == 'box':
            try:
                index = find_wb_feature(self.wb_dict, 'Subducting plate')
            except KeyError:
                # either there is no wb file found, or the feature 'Subducting plate' is not defined
                # for the box geometry, this is the x distance of the trench
                theta_ref_trench = 4000000.0
            else:
                # rotate to center on the slab
                feature_sp = self.wb_dict['features'][index]
                theta_ref_trench = feature_sp["coordinates"][2][0]        
        else:
            raise ValueError("Value of geometry must be either \"chunk\" or \"box\"")
        self.options['THETA_REF_TRENCH'] = theta_ref_trench


    def get_snaps_for_slab_morphology(self, **kwargs):
        '''
        get the snaps for processing slab morphology
        kwargs (dict):
            time_interval (float)
        '''
        ptime_start = kwargs.get('time_start', None)
        ptime_interval = kwargs.get('time_interval', None)
        ptime_end = kwargs.get('time_end', None)
        assert(ptime_interval is None or type(ptime_interval) == float)      
        # steps for processing slab morphology
        snaps, times, _ = GetSnapsSteps(self._case_dir, 'graphical')
        psnaps = []
        ptimes = []
        last_time = -1e8  # initiate as a small value, so first step is included
        # loop within all the available steps, find steps satisfying the time interval requirement.
        for i in range(len(times)):
            time = times[i]
            snap = snaps[i]
            if ptime_start is not None and time < ptime_start:
                # check on the start
                continue
            if ptime_end is not None and time > ptime_end:
                # check on the end
                break
            if type(ptime_interval) == float:
                if (time - last_time) < ptime_interval:
                    continue  # continue if interval is not reached
            pvtu_file_path = os.path.join(self.options["DATA_OUTPUT_DIR"], "solution", "solution-%05d.pvtu" % snap)
            if os.path.isfile(pvtu_file_path):
                # append if the file is found
                last_time = time
                psnaps.append(snap)
                ptimes.append(time)
        return psnaps

    def get_times_for_slab_morphology(self, **kwargs):
        '''
        get the snaps for processing slab morphology
        kwargs (dict):
            time_interval (float)
        '''
        ptime_start = kwargs.get('time_start', None)
        ptime_interval = kwargs.get('time_interval', None)
        ptime_end = kwargs.get('time_end', None)
        assert(ptime_interval is None or type(ptime_interval) == float)      
        # steps for processing slab morphology
        snaps, times, _ = GetSnapsSteps(self._case_dir, 'graphical')
        psnaps = []
        ptimes = []
        last_time = -1e8  # initiate as a small value, so first step is included
        # loop within all the available steps, find steps satisfying the time interval requirement.
        for i in range(len(times)):
            time = times[i]
            snap = snaps[i]
            if ptime_start is not None and time < ptime_start:
                # check on the start
                continue
            if ptime_end is not None and time > ptime_end:
                # check on the end
                break
            if type(ptime_interval) == float:
                if (time - last_time) < ptime_interval:
                    continue  # continue if interval is not reached
            pvtu_file_path = os.path.join(self.options["DATA_OUTPUT_DIR"], "solution", "solution-%05d.pvtu" % snap)
            if os.path.isfile(pvtu_file_path):
                # append if the file is found
                last_time = time
                psnaps.append(snap)
                ptimes.append(time)
        return ptimes
    
    def get_snaps_for_slab_morphology_outputs(self, **kwargs):
        '''
        get the snaps for processing slab morphology, look for existing outputs
        kwargs (dict):
            time_interval (float)
        '''
        ptime_start = kwargs.get('time_start', None)
        ptime_interval = kwargs.get('time_interval', None)
        ptime_end = kwargs.get('time_end', None)
        assert(ptime_interval is None or type(ptime_interval) == float)      
        # steps for processing slab morphology
        snaps, times, _ = GetSnapsSteps(self._case_dir, 'graphical')
        psnaps = []
        ptimes = []
        last_time = -1e8  # initiate as a small value, so first step is included
        # loop within all the available steps, find steps satisfying the time interval requirement.
        for i in range(len(times)):
            time = times[i]
            snap = snaps[i]
            if ptime_start is not None and time < ptime_start:
                # check on the start
                continue
            if ptime_end is not None and time > ptime_end:
                # check on the end
                break
            if type(ptime_interval) == float:
                if (time - last_time) < ptime_interval:
                    continue  # continue if interval is not reached
            center_profile_file_path = os.path.join(self._case_dir, "vtk_outputs", "slab_morph_s%06d.txt" % snap)
            if os.path.isfile(center_profile_file_path):
                # append if the file is found
                last_time = time
                psnaps.append(snap)
                ptimes.append(time)
        return ptimes, psnaps
