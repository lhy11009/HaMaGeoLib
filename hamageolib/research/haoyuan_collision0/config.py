import os
import json
import re
import numpy as np
from pathlib import Path
from copy import deepcopy
from scipy.interpolate import interp1d
from ...utils.exception_handler import my_assert
from ...utils.handy_shortcuts_haoyuan import func_name
from ...core.AnalyticalSolution import ContinentalThermChapmanPartition
from ...research.haoyuan_2d_subduction.legacy_tools import RHEOLOGY_PRM, RHEOLOGY_OPR,\
    RefitRheology
from ...research.haoyuan_collision0.case_options import CASE_OPTIONS_TWOD
from ...utils.file_reader import read_one_line_header

from hamageolib.utils.aspect.config_engine import Rule, RuleConflictError, RuleInternalError
from hamageolib.utils.aspect.table import DepthAverageTable
from hamageolib.utils.aspect.io import parse_composition_entry, format_composition_entry, parse_entry_as_list, format_list_as_entry, \
    parse_isosurfaces_entry, format_isosurfaces_entry, parse_parameters_to_dict, parse_composition_entry_with_phases
from hamageolib.utils.aspect.prm_wb_utils import delete_composition_from_prm, duplicate_composition_from_prm, remove_composition_from_prm_recursive,\
    find_WB_feature_by_name

# root of the package
package_root = Path(__file__).resolve().parents[3]

year = 365 * 24 * 3600.0  # s in year

def _configure_current_aspect_parameters(prm_dict):
    """Emit current ASPECT selectors for templates and inherited stage inputs."""
    for name in ("Initial temperature model", "Initial composition model"):
        section = prm_dict.get(name, {})
        legacy = section.pop("Model name", None)
        if legacy is not None and legacy != "unspecified":
            selected = section.get("List of model names", legacy)
            if selected != legacy:
                raise ValueError(f"Conflicting initial-model selectors in {name}")
            section["List of model names"] = legacy

    prescribed = prm_dict.get("Prescribed solution", {})
    if "List of model names" in prescribed:
        names = parse_entry_as_list(prescribed["List of model names"])
        if "temperature from initial" in names:
            names = ["initial temperature" if name == "temperature from initial" else name for name in names]
            prescribed["List of model names"] = format_list_as_entry(names)
    if "Temperature from initial" in prescribed:
        prescribed["Initial temperature"] = prescribed.pop("Temperature from initial")

    particle_composition = prm_dict.get("Particles", {}).get("Initial composition", {})
    if particle_composition.get("Remap composition", "false").lower() == "true":
        particle_composition.setdefault("Selected compositional fields", "all")

    solver = prm_dict.get("Solver parameters", {}).get("Stokes solver parameters", {})
    skip = solver.pop("Skip expensive stokes solver", "false")
    if skip.lower() == "true":
        solver["Maximum number of expensive Stokes solver steps"] = "0"
        prm_dict["Linear solver failure strategy"] = "continue with nonlinear solver"


def CaseNameFromVariables(variables:dict, *, prefix="", use_all=True, use_keys=[]):

    # First add the prefix
    case_name = prefix

    if (use_all or "sediments_use_upper_crust_PT" in use_keys) and variables.get("sediments_use_upper_crust_PT", False):
        case_name += "_SedUCPT"
    if (use_all or "sediments_use_upper_crust_prefactors" in use_keys) and variables.get("sediments_use_upper_crust_prefactors", False):
        case_name += "_SedUCA"

    # Geometry
    if use_all or "domain_depth" in use_keys:
        # As the first options, append _ if prefix is given
        if len(prefix) > 0:
            case_name += "_"
        case_name += "D%d" % int(variables["domain_depth"]/1e3)
    
    if use_all or "plate_end_point_pre_modification" in use_keys:
        case_name += "_PE%.2e" % variables["plate_end_point_pre_modification"]

    if use_all or "global_refinement" in use_keys:
        case_name += "_gr%d" % int(variables["global_refinement"])
    
    if use_all or "adaptive_refinement" in use_keys:
        case_name += "_ar%d" % int(variables["adaptive_refinement"])

    # viscosity
    if use_all or "viscosity_range" in use_keys:
        if not np.isclose(variables["viscosity_range"][0], 2.5e18, rtol=1e-6):
            case_name += "_minV%.1e" % variables["viscosity_range"][0]
        if not np.isclose(variables["viscosity_range"][1], 2.5e23, rtol=1e-6):
            case_name += "_maxV%.1e" % variables["viscosity_range"][1]

    # mantle_rheology
    if use_all or "mantle_coh" in use_keys:
        case_name += "_Coh%.1e" % variables["mantle_coh"]
    
    # Weak layer
    if use_all or "weak_layer_compositions" in use_keys:
        if variables["weak_layer_compositions"] == ["sediment"]:
            case_name += "_WLS"
        if "gabbro" in variables["weak_layer_compositions"]:
            case_name += "_WLCG"
        if "MORB" in variables["weak_layer_compositions"]:
            case_name += "_WLM"

    if variables["weak_layer_rheology_scheme"] == "constant viscosity":
        if use_all or "weak_layer_viscosity" in use_keys:
            case_name += "_WLV%.1e" % variables["weak_layer_viscosity"]

    elif variables["weak_layer_rheology_scheme"] == "low friction":
        if use_all or "weak_layer_friction_factor" in use_keys:
            case_name += "_WLF%.1e" % variables["weak_layer_friction_factor"]
        if use_all or "weak_layer_minimum_viscosity" in use_keys:
            case_name += "_WLM%.1e" % variables["weak_layer_minimum_viscosity"]
        

    # Kinematic-driven condition
    if use_all or "kinematic_driven_condition" in use_keys:
        if variables["kinematic_driven_condition"]:
            case_name += "_KC%.1e" % variables["convergence_rate"]
    
    if use_all or "kinematic_driven_condition_depth" in use_keys:
        if variables["kinematic_driven_condition"]:
            case_name += "_KD%d" % int(variables["kinematic_driven_condition_depth"]/1e3)

    if use_all or "kinematic_driven_condition_transition_depth" in use_keys:
        if variables["kinematic_driven_condition"]:
            case_name += "_KT%d" % int(variables["kinematic_driven_condition_transition_depth"]/1e3)
    
    # Prescribe condition
    if use_all or "prescribe_subducting_plate_velocity" in use_keys:
        if variables["prescribe_subducting_plate_velocity"]:
            case_name += "_PC%.1e" % variables["convergence_rate"]

    # Slab
    if use_all or "slab_age" in use_keys:
        case_name += "_SA%.1f" % (variables["slab_age"]/1e6)

    if use_all or "constant_subducting_plate_age" in use_keys:
        if variables.get("constant_subducting_plate_age", False):
            case_name += "_CA"

    if (use_all or "additional_initial_slab_length" in use_keys) and\
    (not np.isclose(variables["additional_initial_slab_length"], 0.0, atol=1e-6)):
        case_name += "_ASL%.1e" % (variables["additional_initial_slab_length"])

    # Continent
    if use_all or "add_continents" in use_keys:
        if variables["add_continents"] == "overriding":
            case_name += "_CTover"
        if variables["add_continents"] == "both":
            case_name += "_CTboth"
        if variables["fix_continent_rheology_with_phase_transition"]:
            case_name += "_RPT"
    
    if use_all or "subducting_continent_length" in use_keys:
        case_name += "_SL%.2e" % variables["subducting_continent_length"]

    if use_all or "upper_crust_water_wt_percent" in use_keys and \
        (not np.isclose(variables["upper_crust_water_wt_percent"], 0.15, atol=1e-6)):
        case_name += "_UCwt%.2e" % variables["upper_crust_water_wt_percent"]
    
    if use_all or "upper_crust_scaling_factor" in use_keys and \
        (not np.isclose(variables["upper_crust_scaling_factor"], 1.0, atol=1e-6)):
        case_name += "_UCf%.2e" % variables["upper_crust_scaling_factor"]
    
    if use_all or "lower_crust_water_fugacity" in use_keys and \
        (not np.isclose(variables["lower_crust_water_fugacity"], 1.0, atol=1e-6)):
        case_name += "_LCwf%.2e" % variables["lower_crust_water_fugacity"]

    if use_all or "continent_taper_length" in use_keys:
        if variables["continent_taper_length"] > 0.0:
            case_name += "_CTL%.2e" % variables["continent_taper_length"]
    
    # Corner
    # todo_visc
    if use_all or "customize_corner" in use_keys:
        if variables["customize_corner"]:
            case_name += "_Cn"
    
    if variables["customize_corner"]:
        if use_all or "customize_corner_width" in use_keys:
            if (not np.isclose(variables["customize_corner_width"], 600e3, atol=1e-6)):
                case_name += "_Cw%.1e" % variables["customize_corner_width"]
        if (use_all or "customize_ridge" in use_keys) and \
            (variables["customize_ridge"]):
            case_name += "_CR"
            if (use_all or "customize_ridge_taper_length" in use_keys) and \
                (variables["customize_ridge_taper_length"]>0.0):
                case_name += "_CRT%.2e" % (variables["customize_ridge_taper_length"])

    if variables["customize_corner_viscosity"] > 0.0:
        if use_all or "customize_corner_viscosity" in use_keys:
            case_name += "_CRV%.2e" % (variables["customize_corner_viscosity"])

    # Phase transition
    if use_all or "include_phase_transition" in use_keys:
        if variables["include_phase_transition"]:
            case_name += "_PTr"

    if use_all or "include_strain_weakening" in use_keys:
        if variables["include_strain_weakening"]:
            case_name += "_PS"  # short for plastic strain

    # Two-stage models
    if use_all or "two_stage_base_case" in use_keys:
        if len(variables["two_stage_base_case"]) > 0:
            case_name += "_Two"

            if (use_all or "second_stage_earliest_time" in use_keys) and variables["second_stage_earliest_time"] is not None:
                case_name += "Et%.2e" % variables["second_stage_earliest_time"]
            if (use_all or "second_stage_start_time" in use_keys) and variables.get("second_stage_start_time") is not None:
                case_name += "St%.2e" % variables["second_stage_start_time"]

    # Fastscape
    if variables["include_fastscape"]:
        if use_all or "include_fastscape" in use_keys:
            case_name += "_FS"
        if use_all or "customize_no_incision_width" in use_keys:
            if variables["customize_no_incision_width"] > 0:
                case_name += "_Nw%.2e" % variables["customize_no_incision_width"]
        if use_all or "bedrock_river_incision_rate" in use_keys:
            if variables["bedrock_river_incision_rate"] > 0:
                case_name += "_Kf%.2e" % variables["bedrock_river_incision_rate"]
        if use_all or "erosional_base_level" in use_keys:
            if variables["erosional_base_level"] > 0:
                case_name += "_Ebl%.2e" % variables["erosional_base_level"]
        if use_all or "kf_start_time" in use_keys:
            if variables["kf_start_time"] > 0:
                case_name += "_Est%.2e" % variables["kf_start_time"]
        if use_all or "include_marine_component" in use_keys:
            if variables["include_marine_component"]:
                case_name += "_marine"
        if use_all or "sea_level" in use_keys:
            if variables["sea_level"] != 0.0:
                case_name += "_SeaL%.2e" % variables["sea_level"]
        if (use_all or "marine_transport_coefficient" in use_keys) and \
                variables.get("include_marine_component", False) and \
                variables.get("marine_transport_coefficient") is not None:
            case_name += "_MTC%.2e" % variables["marine_transport_coefficient"]
        if use_all or "silt_fraction" in use_keys:
            if variables["include_marine_component"]:
                case_name += "_SF%.2e" % variables["silt_fraction"]
        if use_all or "erosion_sediment_reference_density" in use_keys:
            if variables["erosion_sediment_reference_density"] > 0.0:
                case_name += "_ESD%.2e" % variables["erosion_sediment_reference_density"]
        if use_all or "erosion_sediment_use_upper_crust_plasticity" in use_keys:
            if variables.get("erosion_sediment_use_upper_crust_plasticity", False):
                case_name += "_ESUCP"
        if use_all or "use_reflective_left_right" in use_keys:
            if variables["use_reflective_left_right"]:
                case_name += "_RLR"
        if (use_all or "uplift_and_advect_with_fastscape" in use_keys) and \
                not variables.get("uplift_and_advect_with_fastscape", True):
            case_name += "_NoFSAdv"
        if use_all or "use_ghost_nodes" in use_keys:
            if variables["use_ghost_nodes"]:
                case_name += "_GN"


    if use_all or "do_topography_test" in use_keys:
        if variables["do_topography_test"]:
            case_name += "_topoT"

    if variables["include_initial_topography"]:
        if use_all or "include_initial_topography" in use_keys:
            case_name += "_topoI"
        if use_all or "topography_continent" in use_keys:
            case_name += "_TC%.2e" % variables["topography_continent"]
        if use_all or "topography_different_ocean_continent" in use_keys:
            case_name += "_TDOC%.2e" % variables["topography_different_ocean_continent"]

    if len(variables["include_initial_topograph_filepath"]) > 0:
        if use_all or "include_initial_topograph_filepath" in use_keys:
            case_name += "_topoIF"
        if not np.isclose(variables["initial_topograph_fileout_migration"], 0, atol=1e-6):
            if use_all or "initial_topograph_fileout_migration" in use_keys:
                case_name += "_topoIM%.2e" % variables["initial_topograph_fileout_migration"]

    if variables["include_initial_isostacy"]:
        if use_all or "include_initial_isostacy" in use_keys:
            case_name += "_isoI"

    if use_all or "customize_corner_temperature_fix" in use_keys:
        if variables["customize_corner_temperature_fix"]:
            case_name += "_CTF"
    
        

    return case_name


def TwoStageNameFromVariables(variables: dict, *, prefix="", use_all=True, use_keys=()):
    """Name a second-stage configuration using selected, non-None inputs.

    Start time is expressed in Ma with one decimal place; velocities retain
    their m/year values in scientific notation. Far-field range is in metres.
    Tags have a fixed order.
    """
    patterns = (
        ("second_stage_start_time", "St", lambda value: f"{value / 1e6:.1f}Ma"),
        ("second_stage_convergence", "Cv", lambda value: f"{value:.2e}"),
        ("second_stage_sp_velocity", "Sp", lambda value: f"{value:.2e}"),
        ("second_stage_far_field_range", "FFR", lambda value: f"{value:.2e}"),
        ("second_stage_fastscape_rate_factor", "FSr", lambda value: f"{value:.2e}"),
        ("second_stage_sediment1_friction_factor", "Sed1F", lambda value: f"{value:.2e}"),
        ("second_stage_additional_upper_crust_scaling_factor", "UCa", lambda value: f"{value:.2e}"),
        ("second_stage_additional_lower_crust_scaling_factor", "LCa", lambda value: f"{value:.2e}"),
    )
    parts = [prefix] if prefix else []
    for key, tag, format_value in patterns:
        value = variables.get(key)
        if key in ("second_stage_additional_upper_crust_scaling_factor",
                   "second_stage_additional_lower_crust_scaling_factor") and value == 1.0:
            continue
        if (use_all or key in use_keys) and value is not None:
            parts.append(tag + format_value(value))
    key = "second_stage_sediments_use_upper_crust_prefactors"
    if (use_all or key in use_keys) and variables.get(key, False):
        parts.append("SedUCA")
    return "_".join(parts)


class CompositionRule(Rule):
    """
    This rule customizes composition field such that one can choose
    to remove the peridotite compositin. User needs to specify
    remove_peridotite = True, otherwise, this class does nothing

    Required configuration parameters:
        remove_peridotite (bool) - whether to remove fluid compositions

    Provided configuration parameters:
        removed_peridotite_compositional_indexes (list) - list of compositional indexes removed
    """
    requires = ["remove_peridotite", "slab_layer_depths", "add_harzburgite"]

    requires_comments = {"remove_peridotite": "Remove the peridotitle composition options and modify other compositional indices consistently",
                         "slab_layer_depths": "Layer depths of the compositions, start from 0 and has number of layer compositions + 1",
                         "add_harzburgite": "Add harzburgite composition.",
                         }
    
    defaults = {
        "remove_peridotite": False, 
        "slab_layer_depths": [0.0, 4e3, 7.5e3, 11.5e3],
        "add_harzburgite": False,
        }
    
    provides = ["removed_peridotite_compositional_indexes"]

    def apply(self, config, prm_dict, wb_dict, context):
        """
        Apply this rule to the configuration and parameter dictionaries.

        Parameters
        ----------
        config : dict
            Rule configuration dictionary containing validated values for all
            required configuration parameters.
        prm_dict : dict
            Deal.II/ASPECT-style nested parameter dictionary to be modified
            in-place by the rule.
        wb_dict : dict
            WorldBuilder configuration dictionary. This rule does not assume any
            specific structure but receives it for consistency with the Rule
            interface.
        context : dict
            Shared execution context passed between rules, used for coordination
            and state-sharing at the framework level.

        Returns
        -------
        None
            This method always modifies the provided dictionaries in-place and
            does not return a value.
        """
        remove_peridotite = config["remove_peridotite"]
        slab_layer_depths = config["slab_layer_depths"]
        add_harzburgite = config["add_harzburgite"]

        # initialize the provided variables to trivial initial values
        context["removed_peridotite_compositional_indexes"] = []
        context["add_harzburgite_index"] = None

        if remove_peridotite:
            # Remove the composition and record the removed indexes
            remove_idx = delete_composition_from_prm(prm_dict, "peridotite")
            context["removed_peridotite_compositional_indices"] = sorted([remove_idx])

            # Recursively manage other entries related to compositions
            remove_composition_from_wb_recursive(wb_dict, context["removed_peridotite_compositional_indices"])

            # the peridotite mantle section is also removed
            features = wb_dict["features"]
            for i, feature in enumerate(features):
                if feature["name"] == "peridotite mantle":
                    features.pop(i)
                    break
            
            # Edit the slab to make sure the overiding composition is reset
            # To handle this, we add a composition model that replac e that
            # composition with 0.0
            if not add_harzburgite:
                if context["remove_fluid"]:
                    index_diff = -2
                else:
                    index_diff = 0
                for i, feature in enumerate(features):
                    if feature["name"] == "Slab":
                        rm_ov_composition_model = \
                        {
                            "model": "uniform",
                            "compositions": [
                                5
                            ],
                            "fractions": [0.0],
                            "min distance slab top": slab_layer_depths[-1] + index_diff,
                            "max distance slab top": 150000.0,
                            "operation": "replace" 
                        }
                        
                        feature["composition models"].append(rm_ov_composition_model)
                    
                        break

        # To add a new composition, we need to copy from an existing one,
        # both in the prm file and in the wb file
        if add_harzburgite:
            context["add_harzburgite_index"] = duplicate_composition_from_prm(prm_dict, "gabbro", "harzburgite")

            names_of_fields = parse_entry_as_list(prm_dict["Compositional fields"]["Names of fields"])
            condition_index = names_of_fields.index("gabbro")
            add_composition_to_wb_conditionally_recursive(wb_dict, condition_index, context["add_harzburgite_index"])



            
                
class RemoveFluidRule(Rule):
    """
    This rule customizes composition field such that one can choose
    to remove the composition related to fluids. User needs to specify
    remove_fluid = True, otherwise, this class does nothing

    Required configuration parameters:
        remove_fluid (bool) - whether to remove fluid compositions
        remove_fluid_compositions (list) - compositions to remove

    Provided configuration parameters:
        remove_fluid - whether fluid composition is removed
        removed_fluid_compositional_indexes (list) - list of compositional indexes removed

    
    """
    requires = ["remove_fluid", "remove_fluid_compositions"]
    
    defaults = {"remove_fluid": False, "remove_fluid_compositions":[]}

    requires_comments = {"remove_fluid": "Remove the fluid compositions and modify other compositional indices consistently",
                         "remove_fluid_compositions": "Specify which are the fluid compositions"}
    
    provides = ["remove_fluid", "removed_fluid_compositional_indexes"]

    def apply(self, config, prm_dict, wb_dict, context):
        """
        Apply this rule to the configuration and parameter dictionaries.

        Parameters
        ----------
        config : dict
            Rule configuration dictionary containing validated values for all
            required configuration parameters.
        prm_dict : dict
            Deal.II/ASPECT-style nested parameter dictionary to be modified
            in-place by the rule.
        wb_dict : dict
            WorldBuilder configuration dictionary. This rule does not assume any
            specific structure but receives it for consistency with the Rule
            interface.
        context : dict
            Shared execution context passed between rules, used for coordination
            and state-sharing at the framework level.

        Returns
        -------
        None
            This method always modifies the provided dictionaries in-place and
            does not return a value.
        """
        remove_fluid = config["remove_fluid"]
        remove_fluid_compositions = config["remove_fluid_compositions"]

        # initialize the provided variables to trivial initial values
        context["remove_fluid"] = remove_fluid
        context["removed_fluid_compositional_indexes"] = []

        if remove_fluid:
            # Directly manage entries in Compositional fields
            # For this, first figure out the indexes of the fields to remove
            # Then remove this from related fields
            names_of_fields = parse_entry_as_list(prm_dict["Compositional fields"]["Names of fields"])
            compositional_field_methods = parse_entry_as_list(prm_dict["Compositional fields"]["Compositional field methods"])
            relevant_compositions_in_worldbuilder = parse_entry_as_list(prm_dict["Initial composition model"]["World builder"]["List of relevant compositions"])
            remove_idxs = []
            for composition in remove_fluid_compositions:
                # First, record the indexes to remove
                remove_idx = names_of_fields.index(composition)
                remove_idxs.append(remove_idx)
            for remove_idx in sorted(remove_idxs, reverse=True):
                # Second, remove them in reverse order
                names_of_fields.pop(remove_idx)
                compositional_field_methods.pop(remove_idx)
                relevant_compositions_in_worldbuilder.pop(remove_idx)
            number_of_compositional_fields = len(names_of_fields)

            prm_dict["Compositional fields"]["Number of fields"] = str(number_of_compositional_fields)
            prm_dict["Compositional fields"]["Names of fields"] = format_list_as_entry(names_of_fields)
            prm_dict["Compositional fields"]["Compositional field methods"] = format_list_as_entry(compositional_field_methods)
            prm_dict["Initial composition model"]["World builder"]["List of relevant compositions"] = format_list_as_entry(relevant_compositions_in_worldbuilder)

            # Record the removed indexes
            context["removed_fluid_compositional_indices"] = sorted(remove_idxs)

            # Reset the related entry in mesh refinement
            compositional_field_thresholds = parse_entry_as_list(prm_dict["Mesh refinement"]["Composition threshold"]["Compositional field thresholds"])
            for remove_idx in sorted(remove_idxs, reverse=True):
                compositional_field_thresholds.pop(remove_idx)
            prm_dict["Mesh refinement"]["Composition threshold"]["Compositional field thresholds"] = format_list_as_entry(compositional_field_thresholds)

            # Reset the related viscosity scheme
            prm_dict["Material model"]["Visco Plastic"]["Viscosity prefactor scheme"] = "none"
            try:
                prm_dict["Material model"]["Visco Plastic"].pop("Water fugacity exponents for diffusion creep")
            except KeyError:
                pass
            try:
                prm_dict["Material model"]["Visco Plastic"].pop("Water fugacity exponents for dislocation creep")
            except KeyError:
                pass
            try:
                prm_dict["Material model"]["Visco Plastic"].pop("Minimum mass fraction bound water content for fugacity")
            except KeyError:
                pass

            # Recursively manage other entries related to compositions
            remove_composition_from_prm_recursive(prm_dict, remove_compositions=remove_fluid_compositions)
            remove_composition_from_wb_recursive(wb_dict, context["removed_fluid_compositional_indices"])

            # the operation section is related to the fluid
            # compositions, and are thus removed
            features = wb_dict["features"]
            for feature in features:
                try:
                    composition_models = feature["composition models"]
                except KeyError:
                    pass
                else:
                    for composition_model in composition_models:
                        if "operation" in composition_model:
                            composition_model.pop("operation")


def remove_composition_from_wb_recursive(wb_dict, removed_indices):
    """
    Remove entries related to composition from the wb file
    wb_dict : dict
        WorldBuilder configuration dictionary. This rule does not assume any
        specific structure but receives it for consistency with the Rule
        interface.
    context : dict
        A dict of provided parameters passed to the rule or defined in previous
        substeps by the rule.
    """
    features = wb_dict["features"]

    # loop for every feature and modify the composition models
    for feature in features:
        try:
            composition_models = feature["composition models"]
        except KeyError:
            pass
        else:
            indices_to_remove = []
            for i, composition_model in enumerate(composition_models):
                compositions = composition_model["compositions"]
                if compositions[0] in removed_indices:
                    # In case this is the compsotion to remove, mark
                    # the composition model to be removed
                    indices_to_remove.append(i)
                else:
                    # In case this is not the composition to remove,
                    # modify the compositional index to account for
                    # the removed compositions
                    subtract_value = len(removed_indices)
                    for j, removed_idx in enumerate(removed_indices):
                        if compositions[0] < removed_idx:
                            subtract_value = j
                            break
                    compositions[0] -= subtract_value
            # Remove the marked composition model
            for i in sorted(indices_to_remove, reverse=True):
                composition_models.pop(i)

# todo
def add_composition_to_wb_conditionally_recursive(wb_dict, condition_index, add_index):
    """
    Add entries related to composition from the wb file
    wb_dict : dict
        WorldBuilder configuration dictionary. This rule does not assume any
        specific structure but receives it for consistency with the Rule
        interface.
    """
    features = wb_dict["features"]

    # loop for every feature and modify the composition models
    for feature in features:
        try:
            composition_models = feature["composition models"]
        except KeyError:
            pass
        else:
            found_i = -1
            for i, composition_model in enumerate(composition_models):
                compositions = composition_model["compositions"]
                if compositions[0] == condition_index:
                    # In case this is the compsotion to add, mark
                    # the composition model to be copied
                    found_i = i
                    break

            if found_i > 0:
                foo_model = deepcopy(composition_models[found_i])
                foo_model["compositions"][0] = add_index
                composition_models.append(foo_model)



def expand_phase_in_composition_from_prm_recursive(prm_dict:dict, composition:str, from_index:int, to_index:int, *, force_expand_entries=[], force_expand_length=2):
    """
    expand phase entries of composition in the prm file
    prm_dict : dict
        Deal.II/ASPECT-style nested parameter dictionary to be modified
        in-place by the rule.
    compositions: str
        names of composition to expand the phases
    from_index: int
        index of phase to expand from
    to_index: int
        index of phase to expand to
    """
    for key, value in prm_dict.items():
        if isinstance(value, dict):
            # call function recursively in case value is dict
            expand_phase_in_composition_from_prm_recursive(value, composition, from_index, to_index,
                                                           force_expand_entries=force_expand_entries, force_expand_length=force_expand_length)
        else:
            my_assert(isinstance(value, str), TypeError, "value must be dict or str, get %s" % str(value))
            try:
                # look for entries with composition options
                comp_dict = parse_composition_entry(value)
            except ValueError:
                pass
            else:
                # expand phase configurations of the given composition
                try:
                    phase_configurations = comp_dict[composition]
                except KeyError:
                    pass
                else:
                    # if this object is a list, then it means the phases
                    # are explicit in the entries of the assigned composition
                    # and we should expand the existing phases
                    if isinstance(phase_configurations, list):
                        configuration = phase_configurations[from_index]
                        phase_configurations.insert(from_index, configuration)
                        prm_dict[key] = format_composition_entry(comp_dict)
                    # The force expand entries give it an option to expand
                    # a single value represents all phases to multiple entris
                    elif isinstance(phase_configurations, (str, float)):
                        if key in force_expand_entries:
                            comp_dict[composition] = [phase_configurations for i in range(force_expand_length)]
                            prm_dict[key] = format_composition_entry(comp_dict)


# todo_config
class PostProcessorRule(Rule):
    """
    For this class, I vary the configurations for post-processor.
    Here, I add the depth average postprocessors

    This rule customizes post-processing behavior by optionally injecting a
    predefined postprocessor setup and by harmonizing output intervals across
    multiple postprocessor sections. It is intended to provide a lightweight,
    configuration-driven way to control how frequently diagnostic outputs are
    written and whether additional diagnostics (such as depth averages) are enabled.

    Required configuration parameters:
    - use_my_setup_of_postprocess (bool):
      Controls whether a custom postprocessor configuration is injected.
      Default value: False
    - time_between_output (float):
      Time interval (in model time units) used to synchronize output frequency
      across supported postprocessors.
      Default value: 100000.0
    - configure_checkpointing (bool):
      Controls whether checkpoint frequency and retention are configured.
      Default value: False
    - steps_between_checkpoint (int):
      Number of timesteps between checkpoints when checkpoint configuration is
      enabled. Default value: 100
    - number_of_checkpoints_to_keep (int):
      Number of checkpoint slots retained when checkpoint configuration is
      enabled. Default value: 10000
    """

    requires = ["use_my_setup_of_postprocess", "time_between_output", "include_initial_particle_position", "include_topography_output",
                "configure_checkpointing", "steps_between_checkpoint", "number_of_checkpoints_to_keep"]
    
    defaults = {"use_my_setup_of_postprocess": False,
                "time_between_output": 100e3,
                "include_initial_particle_position": False,
                "include_topography_output": False,
                "configure_checkpointing": False,
                "steps_between_checkpoint": 100,
                "number_of_checkpoints_to_keep": 10000}

    requires_comments = {"use_my_setup_of_postprocess": "Add depth_average plot",
                        "time_between_output": "Set time between output for all postprocess modules",
                        "configure_checkpointing": "Configure checkpoint frequency and retention",
                        "steps_between_checkpoint": "Set the number of timesteps between checkpoints",
                        "number_of_checkpoints_to_keep": "Set the number of checkpoint slots to retain"}

    provides = []

    def apply(self, config, prm_dict, wb_dict, context):
        """
        Apply this rule to the configuration and parameter dictionaries.

        Parameters
        ----------
        config : dict
            Rule configuration dictionary containing validated values for all
            required configuration parameters.
        prm_dict : dict
            Deal.II/ASPECT-style nested parameter dictionary to be modified
            in-place by the rule.
        wb_dict : dict
            WorldBuilder configuration dictionary. This rule does not assume any
            specific structure but receives it for consistency with the Rule
            interface.
        context : dict
            Shared execution context passed between rules, used for coordination
            and state-sharing at the framework level.

        Returns
        -------
        None
            This method always modifies the provided dictionaries in-place and
            does not return a value.
        """

        # Get values of configurations
        use_my_setup_of_postprocess = config["use_my_setup_of_postprocess"]
        time_between_output = config["time_between_output"]
        include_initial_particle_position = config["include_initial_particle_position"]
        include_topography_output = config["include_topography_output"]
        configure_checkpointing = config["configure_checkpointing"]
        steps_between_checkpoint = config["steps_between_checkpoint"]
        number_of_checkpoints_to_keep = config["number_of_checkpoints_to_keep"]

        # Things to add in my own setup of the postprocessors
        if use_my_setup_of_postprocess:
            # Inject a custom postprocessor setup when explicitly enabled
            prm_dict["Postprocess"]["List of postprocessors"] = "visualization, composition statistics, velocity statistics, particles, material statistics, depth average"
            prm_dict["Postprocess"]["Depth average"] = {
                "Number of zones": "50",
                "Output format": "txt",
                "Time between graphical output": "0"
            }
            # set up output variables in visualization
            prm_dict["Postprocess"]["Visualization"]["List of output variables"] = "material properties, strain rate, named additional outputs, stress second invariant, depth, heat flux map, nonadiabatic pressure, principal stress"
        else:
            pass
                
        if include_initial_particle_position:
            prm_dict["Particles"]["List of particle properties"] += ", initial position"

        if include_topography_output:
            prm_dict["Postprocess"]["List of postprocessors"] += ", topography"
            prm_dict["Postprocess"]["Topography"] = {
                "Output to file": "true"
            }

        if configure_checkpointing:
            checkpointing = prm_dict.setdefault("Checkpointing", {})
            checkpointing["Steps between checkpoint"] = str(steps_between_checkpoint)
            checkpointing["Number of checkpoints to keep"] = str(number_of_checkpoints_to_keep)


        # Fix the section of post-process
        if "Postprocess" in prm_dict:
            # Synchronize output intervals across supported postprocessor blocks
            if "Visualization" in prm_dict["Postprocess"]:
                prm_dict["Postprocess"]["Visualization"]["Time between graphical output"] = "%de3" % int(time_between_output/1e3)
            if "Particles" in prm_dict["Postprocess"]:
                prm_dict["Postprocess"]["Particles"]["Time between data output"] = "%de3" % int(time_between_output/1e3)
            if "Depth average" in prm_dict["Postprocess"]:
                prm_dict["Postprocess"]["Depth average"]["Time between graphical output"] = "%de3" % int(time_between_output/1e3)
            if "Topography" in prm_dict["Postprocess"]:
                prm_dict["Postprocess"]["Topography"]["Time between text output"] = "%de3" % int(time_between_output/1e3)


class SlabRule(Rule):
    """
    Configures slab-layer geometry based on composition-specific depth intervals.

    This rule assigns depth ranges to slab-related composition models in the
    WorldBuilder dictionary. It interprets user-provided slab layering information
    (compositions and corresponding depth boundaries) and applies these consistently
    to the relevant composition models in the WorldBuilder features. The rule also
    performs validation to ensure consistency with other rules and with the internal
    model configuration.

    Required configuration parameters:

    - slab_layer_compositions (list[str]):
      A list of composition names that define the ordered layers within the slab.
      Each entry corresponds to one slab layer.
      Default value: ["sediment", "MORB", "gabbro"].

    - slab_layer_depths (list[float]):
      A list of depth boundaries (in meters) defining the slab layering. This list
      must contain exactly one more element than ``slab_layer_compositions``, since
      each layer is bounded by a lower and upper depth.
      Default value: [0.0, 4e3, 7.5e3, 11.5e3].
    
    - plate_start_point_pre_modification (float):
      Position of the ridge tied to the start of the subduction plate
      Default value: 1000e3

    - slab_hinge_point_pre_modification:
      Position of the trench
      Default value: 5000e3

    - plate_end_point_pre_modification:
      Position of the end of the overriding plate
      Default value: 7500e3

    Provided configuration parameters:
    - spreading_velocity (float)
      The speed of ridge spreading rate (half spreading rate geologically)
    - plate_start_point_pre_modification:
      Position of the ridge tied to the start of the subduction plate
    - slab_hinge_point_pre_modification:
      Position of the trench
    - additional_initial_slab_length:
      additional length of the slab to be added to the default 300 km segment with
      a continued dip angle
    """
    requires = ["slab_layer_compositions", "slab_layer_depths", "plate_start_point_pre_modification", "slab_hinge_point_pre_modification",
                "plate_end_point_pre_modification", "slab_age", "constant_subducting_plate_age", "kinematic_driven_condition", "kinematic_driven_condition_domain_modification",
                "use_convergence_rate_for_ridge_position", "convergence_rate", "do_topography_test", "additional_initial_slab_length"]
    
    defaults = {"slab_layer_compositions": ["sediment", "MORB", "gabbro"], "slab_layer_depths": [0.0, 4e3, 7.5e3, 11.5e3],
                "plate_start_point_pre_modification": 1000e3,
                "slab_hinge_point_pre_modification": 5000e3, 
                "plate_end_point_pre_modification": 7500e3, 
                "slab_age": 100e6,
                "constant_subducting_plate_age": False,
                "kinematic_driven_condition": False,
                "kinematic_driven_condition_domain_modification": [1000e3, 1000e3],
                "use_convergence_rate_for_ridge_position": False,
                "convergence_rate": 0.05,
                "do_topography_test": False,
                "additional_initial_slab_length": 0.0
                }
    
    requires_comments = {"slab_layer_compositions": "Include these compositions for the slab",
                         "slab_layer_depths": "Layer depths of the compositions, start from 0 and has number of layer compositions + 1",
                         "slab_age": "Age of the subducting plate at the trench, or throughout the plate when constant_subducting_plate_age is enabled",
                         "constant_subducting_plate_age": "Use a uniform oceanic Subducting Plate thermal age equal to slab_age; leave the slab and continental thermal models unchanged",
                         "plate_start_point_pre_modification": "Start point of subducting plate before modificaton",
                         "slab_hinge_point_pre_modification": "Position of the trench",
                         "use_convergence_rate_for_ridge_position": "Whether to use convergence rate to inform ridge position",
                         "additional_initial_slab_length": "additional length of the slab to be added to the default 300 km segment with a continued dip angle"}
    provides = ["spreading_velocity", "slab_hinge_point", "plate_start_point", "slab_layer_compositions"]

    # todo_comments
    provides_comments = {
            "plate_start_point": "Start point of subducting plate",
            "slab_hinge_point": "Hinge point of the trench",
            "slab_layer_compositions": "Slab compositions",
            "slab_layer_depths": "Depths of the interfaces of slab compositions"
    }
    
    def apply(self, config, prm_dict, wb_dict, context):
        """
        Apply the rule to modify model configuration dictionaries in-place.

        Parameters
        ----------
        config : dict
            A dictionary of resolved configuration values for the current model case.
            This contains all parameters listed in ``requires`` and any additional
            configuration provided by the broader rule system.

        prm_dict : dict
            A nested dictionary representation of the ASPECT parameter file that this
            rule may modify in-place.

        wb_dict : dict
            A dictionary containing WorldBuilder-related configuration or data that
            rules may read from or modify in-place.

        context : dict
            A dictionary for passing shared contextual information between rules during
            execution (e.g., derived values, cached objects, or workflow state).

        Returns
        -------
        None
            This method always modifies the provided dictionaries in-place and does
            not return a value.
        """

        # read the slab layer configurations
        slab_layer_compositions = config["slab_layer_compositions"]
        slab_layer_depths = config["slab_layer_depths"]
        plate_start_point_pre_modification = config["plate_start_point_pre_modification"]
        slab_hinge_point_pre_modification = config["slab_hinge_point_pre_modification"]
        plate_end_point_pre_modification = config["plate_end_point_pre_modification"]
        slab_age = config["slab_age"]
        constant_subducting_plate_age = config["constant_subducting_plate_age"]
        kinematic_driven_condition = config["kinematic_driven_condition"]
        kinematic_driven_condition_domain_modification = config["kinematic_driven_condition_domain_modification"]
        use_convergence_rate_for_ridge_position = config["use_convergence_rate_for_ridge_position"]
        convergence_rate = config["convergence_rate"]
        do_topography_test = config["do_topography_test"]
        additional_initial_slab_length = config["additional_initial_slab_length"]

        domain_length = context["domain_length"]

        # apply the migration requried by the kinematic driven condition
        #   The idea is to match start and end point of plates to the migrated boundary
        #   The two sides are slightly different, the left side should be migrated by left migration and compared with 0
        #   while the right side should be migrated by left migration and compared to the right boundary migrated by right migration
        #   The ridge should follow the plate start point, with the execption that the ridge point could be virtual (i.e. x < 0)
        if kinematic_driven_condition:
            plate_start_point  = max(plate_start_point_pre_modification - kinematic_driven_condition_domain_modification[0], 0.0)

            slab_hinge_point  = slab_hinge_point_pre_modification - kinematic_driven_condition_domain_modification[0]
            assert(slab_hinge_point > 0.0)

            plate_end_point = min(plate_end_point_pre_modification - kinematic_driven_condition_domain_modification[0], domain_length)

            ridge_point = None
            if use_convergence_rate_for_ridge_position:
                raise NotImplementedError("use_convergence_rate_for_ridge_position is not implemented for the kinematic-driven model") 
            else:
                ridge_point = plate_start_point_pre_modification - kinematic_driven_condition_domain_modification[0]
        else:
            plate_start_point = plate_start_point_pre_modification
            slab_hinge_point = slab_hinge_point_pre_modification
            plate_end_point = plate_end_point_pre_modification

            ridge_point = None
            if use_convergence_rate_for_ridge_position:
                ridge_point = slab_hinge_point - convergence_rate*slab_age
                if ridge_point > plate_start_point:
                    raise ValueError("ridge point must have smaller X than plate_start_point. The issue is typically triggered because \
                                     the convergence_rate is smaller compared value of plate length/slab age")
            else:
                ridge_point = plate_start_point


        # compute the spreading rate based on the slab age, hinge point and starting point of the plate
        spreading_velocity = (slab_hinge_point - ridge_point) / slab_age

        # assert that the layer depths has number of compositions + 1
        my_assert(len(slab_layer_compositions) + 1 == len(slab_layer_depths), ValueError,
                  "slab_layer_depths should be exactly one element longer than slab_layer_compositions.")

        # check no confliction with other rules
        if context["removed_peridotite_compositional_indexes"]:
            my_assert("peridotie" not in slab_layer_compositions, RuleConflictError, "If peridotite is removed by other rules, it cannot be included here")
        
        if context["add_harzburgite_index"] is not None:
            my_assert("harzburgite" in slab_layer_compositions, RuleConflictError, "If harzburgite is added by other rules, it must be included here")


        # get indices of the slab compositions
        names_of_fields = parse_entry_as_list(prm_dict["Compositional fields"]["Names of fields"])
        slab_composition_indices = [names_of_fields.index(composition) for composition in slab_layer_compositions]

        # loop features and apply the composition layer configurations for slab
        for feature in wb_dict["features"]:
            try:
                composition_models = feature["composition models"]
            except KeyError:
                pass
            else:
                for composition_model in composition_models:
                    try:
                        index = slab_composition_indices.index(composition_model["compositions"][0])
                    except ValueError:
                        pass
                    else:
                        # Update depth bounds depending on whether the model uses absolute depth
                        # or distance relative to slab top
                        if "min depth" in composition_model and "max depth" in composition_model:
                            composition_model["min depth"] = slab_layer_depths[index]
                            composition_model["max depth"] = slab_layer_depths[index+1]
                        elif "min distance slab top" in composition_model and "max distance slab top" in composition_model:
                            composition_model["min distance slab top"] = slab_layer_depths[index]
                            composition_model["max distance slab top"] = slab_layer_depths[index+1]
                        else:
                            raise NotImplementedError("This composition model is neither decribed by min/max depth nor described by min/max distance slab top")

        # configure the start point of the plage, age of the slab and the spreading rate          
        for feature in wb_dict["features"]:
            if feature["name"] == "Subducting Plate":
                feature["coordinates"] = [[slab_hinge_point, -100e3], [slab_hinge_point, 100e3], [plate_start_point, 100e3], [plate_start_point, -100e3]]
                temperature_model = feature["temperature models"][0]
                if constant_subducting_plate_age:
                    temperature_model["model"] = "plate model constant age"
                    temperature_model["plate age"] = slab_age
                    temperature_model.pop("ridge coordinates", None)
                    temperature_model.pop("spreading velocity", None)
                else:
                    temperature_model["ridge coordinates"] = [[[ridge_point,-100e3],[ridge_point,100e3]]]
                    temperature_model["spreading velocity"] = spreading_velocity

            if feature["name"] == "Slab":
                feature["coordinates"] = [[slab_hinge_point, -100e3],[slab_hinge_point, 100e3]]
                feature["temperature models"][0]["ridge coordinates"] = [[[ridge_point,-100e3],[ridge_point,100e3]]]
                feature["temperature models"][0]["subducting velocity"] = spreading_velocity
                feature["temperature models"][0]["spreading velocity"] = spreading_velocity

                if additional_initial_slab_length > 0.0:
                    feature["segments"].append({"length":additional_initial_slab_length,"thickness":[150e3],"top truncation":[-50e3],"angle":[70,70]})

            if feature["name"] == "Overriding Plate":
                feature["coordinates"] = [[slab_hinge_point, -100e3], [slab_hinge_point, 100e3], [plate_end_point, 100e3], [plate_end_point, -100e3]]

        if do_topography_test:
            # elinate slab when performing topography test
            find_index = None
            for i, feature in enumerate(wb_dict["features"]):
                if feature["name"] == "Slab":
                    find_index = i
                    break

            if find_index is not None:
                wb_dict["features"].pop(find_index)

        # put the related parameters into context for later rules 
        context["spreading_velocity"] = spreading_velocity
        context["slab_hinge_point"] = slab_hinge_point
        context["plate_start_point"] = plate_start_point
        context["plate_end_point"] = plate_end_point
        context["do_topography_test"] = do_topography_test
        context["slab_layer_compositions"] = slab_layer_compositions
        context["slab_layer_depths"] = slab_layer_depths

class GeometryRule(Rule):
    """
    For this class, I vary the domain depth and figure out what would be the change
    in the mesh refinement scheme. The mesh refinement should be exactly the same as
    the template if the default values is used. The idea is to scale the "repetitions"
    variable with the domain size.

    Required configuration parameters:
    - domain_length_pre_modification (float):
      The horizontal length of the model domain in meters.
      Default value: 8700e3.

    - domain_depth (float):
      The vertical depth of the model domain in meters.
      Default value: 2900e3.

    - global_refinement (int):
      The base level of global mesh refinement applied at the start of the simulation.
      Default value: 6.

    - adaptive_refinement (int):
      The number of adaptive refinement levels applied on top of the global refinement.
      Default value: 4.

    - repetition_length (float):
      The target physical length scale (in meters) used to determine how many mesh
      repetitions are applied in each direction.
      Default value: 1450e3.

    - use_isosurfaces (bool):
      Flag indicating whether isosurfaces are intended to be used in the workflow.
      This rule modify the usage of composition threshold to isosurfaces in case this is True
      Default value: False.
    
    Provided configuration parameters:
    - use_isosurfaces (bool):
      Flag indicating whether isosurfaces are intended to be used in the workflow.
      This rule modify the usage of composition threshold to isosurfaces in case this is True
      Default value: False.
    """

    requires = ["domain_length_pre_modification", "domain_depth", "global_refinement", "adaptive_refinement", "repetition_length", "use_isosurfaces",
                "kinematic_driven_condition", "kinematic_driven_condition_domain_modification"]
    
    defaults = {
        "domain_length_pre_modification": 8700e3,
        "domain_depth": 2900e3,
        "repetition_length": 1450e3,
        "global_refinement": 6,
        "adaptive_refinement": 4,
        "use_isosurfaces": False,
        "kinematic_driven_condition": False,
        "kinematic_driven_condition_domain_modification": [1000e3, 1000e3],
    }

    requires_comments = {
        "domain_length_pre_modification": "Length of the domain before modification",
        "global_refinement": "Global refinement before modified for the domain size change to maintain the cell size.",
        "use_isosurfaces": "Whether to replace composition threshold with isosurfaces."
        }

    provides = ["use_isosurfaces", "domain_depth", "domain_length", "total_refinement"]

    # todo_comments
    provides_comments = {
        "domain_length": "Length of the domain.",
        "total_refinement": "Total refinement level."
    }

    def apply(self, config, prm_dict, wb_dict, context):

        # Get values of configurations
        domain_depth = config["domain_depth"]
        domain_length_pre_modification = config["domain_length_pre_modification"]
        repetition_length = config["repetition_length"]
        use_isosurfaces = config["use_isosurfaces"]
        kinematic_driven_condition = config["kinematic_driven_condition"]
        kinematic_driven_condition_domain_modification = config["kinematic_driven_condition_domain_modification"]
        default_repetition_length = self.defaults["repetition_length"]
        fix_surface_mesh_resolution = config["fix_surface_mesh_resolution"]

        # apply modification based on the kinematic driven condition
        # the idea is to subtract modification on both sides
        if kinematic_driven_condition:
            domain_length = domain_length_pre_modification -  kinematic_driven_condition_domain_modification[0] - kinematic_driven_condition_domain_modification[1]
        else:
            domain_length = domain_length_pre_modification
        

        # Derive the number of repetition using the length of repetition
        n_repetition_x = int(np.round(domain_length/repetition_length))
        n_repetition_y = int(np.round(domain_depth/repetition_length))

        # Modify the mesh refinement scheme using a modifier
        # Each higher refinements with lower the cell size by 2
        # If repetition length decreases, we can use less refinements
        refinement_modifier = int(np.round(np.log(repetition_length/default_repetition_length) / np.log(2)))

        global_refinement = config["global_refinement"] + refinement_modifier
        adaptive_refinement = config["adaptive_refinement"]
        total_refinement = global_refinement + adaptive_refinement
        context["total_refinement"] = total_refinement
        my_assert(global_refinement > 0, ValueError, "The global refinement has to be positive")
        my_assert(adaptive_refinement > 0, ValueError, "The adaptive refinement has to be positive")

        # Calculate bottom temperature
        bottom_T = self.calculate_bottom_T(domain_depth)

        # Apply to parameter setup
        prm_dict["Geometry model"]["Box"]["X extent"] = "%de3" % int(domain_length/1e3)
        prm_dict["Geometry model"]["Box"]["Y extent"] = "%de3" % int(domain_depth/1e3)
        prm_dict["Geometry model"]["Box"]["X repetitions"] = str(n_repetition_x)
        prm_dict["Geometry model"]["Box"]["Y repetitions"] = str(n_repetition_y)
        prm_dict["Mesh refinement"]["Initial global refinement"] = str(global_refinement)
        prm_dict["Mesh refinement"]["Initial adaptive refinement"] = str(adaptive_refinement)
        prm_dict["Mesh refinement"]["Minimum refinement function"]["Function constants"] = "litho_thickness=120e3, ymax=%de3" % int(domain_depth/1e3)
        prm_dict["Mesh refinement"]["Minimum refinement function"]["Function expression"] = rf"""if(y>(ymax-litho_thickness),{global_refinement}, \
                              if(y>=(ymax - 662e3) && y<=(ymax - 658e3), {max(global_refinement-1, 1)}, {max(global_refinement-2, 1)}))"""
        if fix_surface_mesh_resolution:
            prm_dict["Mesh refinement"]["Minimum refinement function"]["Function expression"] = rf"""if(y>(ymax-surf_thickness), {global_refinement+adaptive_refinement}, (if(y>(ymax-litho_thickness),{global_refinement}, \
                              if(y>=(ymax - 662e3) && y<=(ymax - 658e3), {max(global_refinement-1, 1)}, {max(global_refinement-2, 1)}))))"""
            prm_dict["Mesh refinement"]["Minimum refinement function"]["Function constants"] = "litho_thickness=120e3, surf_thickness=20e3, ymax=%de3" % int(domain_depth/1e3)
        prm_dict["Mesh refinement"]["Maximum refinement function"]["Function constants"] = "ymax=%de3" % int(domain_depth/1e3)
        prm_dict["Mesh refinement"]["Maximum refinement function"]["Function expression"] = \
            rf"""if(y>=(ymax - 660e3), {total_refinement}, {total_refinement-2})"""
        prm_dict["Boundary temperature model"]["Constant"]["Boundary indicator to temperature mappings"] = f"bottom:{bottom_T}, top:273"


        # Change composition threshold to isosurfaces if requried.
        # At this, record this option in the context
        if use_isosurfaces:
            # recover from the context what are the compositions got removed
            removed_fluid_compositional_indices = context.get("removed_fluid_compositional_indices", [])
            mesh_refinement_strategies = parse_entry_as_list(prm_dict["Mesh refinement"]["Strategy"])
            # remove the composition threshold
            mesh_refinement_strategies.remove("composition threshold")
            prm_dict["Mesh refinement"].pop("Composition threshold")
            mesh_refinement_strategies.append("isosurfaces")
            # add isosurfaces
            isosurfaces_configuration = "max, max, sediment: 0.5 | 1.0; max-1, max, gabbro: 0.5 | 1.0; max-1, max, MORB: 0.5 | 1.0; max-2, max, overriding: 0.5 | 1.0"
            if removed_fluid_compositional_indices == []:
                # in case no composition is removed by other rules, add the configurations of porosity and bound_fluid
                isosurfaces_configuration = "max, max, porosity: 0.5 | 1.0; max, max, bound_fluid: 0.5 | 1.0; " + isosurfaces_configuration
            elif len(removed_fluid_compositional_indices) == 2:
                # in case porosity and bound_fluid are already removed
                isosurfaces_configuration = isosurfaces_configuration
            else:
                raise NotImplementedError("removed_fluid_compositional_indices has to be [] or [0, 1] in current implementation")
            isosurfaces_dict = {"Isosurfaces": isosurfaces_configuration}
            prm_dict["Mesh refinement"]["Strategy"] = format_list_as_entry(mesh_refinement_strategies)
            prm_dict["Mesh refinement"]["Isosurfaces"] = isosurfaces_dict


        # Add to context
        context["use_isosurfaces"] = use_isosurfaces
        context["domain_depth"] = domain_depth
        context["domain_length"] = domain_length

    def calculate_bottom_T(self, depth):
        """
        Compute the bottom boundary temperature by interpolating from a depth-averaged profile.

        Parameters
        ----------
        depth : float
            The model domain depth (in meters) at which the temperature should be evaluated.

        Returns
        -------
        float
            The interpolated temperature value corresponding to the given depth.
        """

        da_file = package_root/"hamageolib/research/haoyuan_collision0/files/01112026/depth_average.txt"
        my_assert(da_file.is_file(), FileNotFoundError, "%s doesn't exist" % str(da_file))

        my_table = DepthAverageTable(da_file)

        # extract data at time 1
        profile = my_table.profile(time=1.0, field="temperature")

        # Interpolate temperature to the requested depth
        T = np.interp(depth, profile["depth"].to_numpy(), profile["temperature"].to_numpy())

        return T


class KinematicDrivenRule(Rule):
    """
    Configure a kinematically driven velocity condition at the side boundary.

    This rule enables and parameterizes a depth-dependent kinematic driving
    condition applied to the side boundary of the model domain. When activated,
    it modifies the boundary velocity model so that a prescribed inflow is
    applied above a specified depth, transitions smoothly over a finite depth
    interval, and is balanced by an outflow below to maintain mass conservation.

    Required configuration parameters:

    kinematic_driven_condition (bool):
        Whether to activate the kinematically driven boundary condition.
        If True, the left boundary velocity is prescribed using a depth-
        dependent function.
        Default value: False

    convergence_rate (float):
        Total convergence rate between the subducting and overriding plates.
        This value defines the inflow velocity magnitude applied at the
        shallow portion of the boundary.
        Default value: 0.05

    kinematic_driven_condition_depth (float):
        Depth (in meters) down to which the kinematic inflow condition is
        prescribed along the side boundary.
        Default value: 100e3

    kinematic_driven_condition_transition_depth (float):
        Thickness (in meters) of the transition zone over which the boundary
        condition smoothly changes from inflow to outflow.
        Default value: 20e3

    kinematic_driven_condition_domain_modification (list of 2):
        Migrate the two side boundary to accomodate the new kinematic driven condition
        Default value: [1000e3, 1000e3]
    """ 

    requires = ["kinematic_driven_condition", 
                "convergence_rate",
                "kinematic_driven_condition_depth",
                "kinematic_driven_condition_transition_depth",
                "kinematic_driven_condition_domain_modification",
                "use_isosurfaces",
                "kinematic_driven_condition_assign_velocity_component",
                "kinematic_driven_condition_fix_initial_bd_temperature"]

    defaults = {"kinematic_driven_condition": False, 
                "convergence_rate": 0.05,
                "kinematic_driven_condition_depth": 100e3,
                "kinematic_driven_condition_transition_depth": 20e3,
                "kinematic_driven_condition_domain_modification": [1000e3, 1000e3],
                "kinematic_driven_condition_assign_velocity_component": "x",
                "kinematic_driven_condition_fix_initial_bd_temperature": False}

    requires_comments = {"kinematic_driven_condition": "Whether to add a kinematic driven condition to the model",
                         "convergence_rate": "Total convergence rate between subducting and overriding plate",
                         "kinematic_driven_condition_depth": "Depth to prescribe the kinematic driven condition on the side boundary",
                         "kinematic_driven_condition_transition_depth": "Depth to transit from inflow to outflow condition",
                         "kinematic_driven_condition_domain_modification": "Migrate the two side boundary to accomodate the new kinematic driven condition\
                            The idea is we always first set up the plates in a long model domain, and then migrate the side boundaries to make it short.",
                         "kinematic_driven_condition_assign_velocity_component": "Either assign all components or only the x component.",
                         "kinematic_driven_condition_fix_initial_bd_temperature": "This fixes the boundary temperature on initial condition\
                              while also excluding the out-flow region"}
    
    provides = ["kinematic_driven_condition"]

    def apply(self, config, prm_dict, wb_dict, context):
        """
        Apply this rule to modify model configuration dictionaries.

        Parameters
        ----------
        config : dict
            Dictionary containing resolved configuration parameters required
            by this rule. All keys listed in `requires` are guaranteed to be
            present, either explicitly provided by the user or filled from
            `defaults`.

        prm_dict : dict
            Dictionary representing the ASPECT parameter file structure.
            This rule may modify nested entries in-place to configure
            boundary velocity conditions.

        wb_dict : dict
            Dictionary representing the WorldBuilder configuration.
            This rule may modify it in-place if needed.

        context : dict
            Shared dictionary used to exchange global or derived quantities
            between rules (e.g., domain geometry information). This rule
            may read existing values and store new ones.

        Returns
        -------
        None
            This method modifies `prm_dict`, `wb_dict`, and/or `context`
            in-place and returns None.
        """

        # Parse configuration variables required for this rule
        kinematic_driven_condition = config["kinematic_driven_condition"]
        convergence_rate = config["convergence_rate"]
        kinematic_driven_condition_depth = config["kinematic_driven_condition_depth"]
        kinematic_driven_condition_transition_depth = config["kinematic_driven_condition_transition_depth"]
        kinematic_driven_condition_domain_modification = config["kinematic_driven_condition_domain_modification"]
        kinematic_driven_condition_assign_velocity_component = config["kinematic_driven_condition_assign_velocity_component"]
        kinematic_driven_condition_fix_initial_bd_temperature = config["kinematic_driven_condition_fix_initial_bd_temperature"]

        # Assert configuration
        assert(len(kinematic_driven_condition_domain_modification) == 2)

        # Retrieve global domain depth from shared context
        domain_depth = context["domain_depth"]


        if kinematic_driven_condition:

            # Modify velocity boundary indicators to prescribe a function on the left boundary
            # Compute outflow rate to balance imposed inflow over the specified depth range and then
            # construct a piecewise depth-dependent velocity function expression
            prm_dict["Boundary velocity model"]["Tangential velocity boundary indicators"] = "right, bottom"

            if kinematic_driven_condition_assign_velocity_component == "x":
                prm_dict["Boundary velocity model"]["Prescribed velocity boundary indicators"] = "left x:function"
            elif kinematic_driven_condition_assign_velocity_component == "all":
                prm_dict["Boundary velocity model"]["Prescribed velocity boundary indicators"] = "left:function"
            else:
                raise ValueError("kinematic_driven_condition_assign_velocity_component must be x or all.")

            outflow_rate = -convergence_rate*(kinematic_driven_condition_depth+kinematic_driven_condition_transition_depth/2.0)/\
                (domain_depth-kinematic_driven_condition_depth-kinematic_driven_condition_transition_depth/2.0)

            constants_expr = "v0=%.4e, v1=%.4e, ymax=%.4e, h=%.4e, h1=%.4e" %\
                (convergence_rate, outflow_rate, domain_depth, kinematic_driven_condition_depth, kinematic_driven_condition_transition_depth)

            func_expr = """\\
%sif (y>(ymax-h), v0,\\
%s(if (y>(ymax-h-h1), v0*(y-ymax+h+h1)/h1 -v1*(y-ymax+h)/h1,\\
%sv1)));\\
%s0.0
""" % (12*" ", 14*" ", 16*" ", 12*" ")

            function_subsection = {
                "Function constants": constants_expr,
                "Function expression":func_expr
            }

            prm_dict["Boundary velocity model"]["Function"] = function_subsection

            # Modify the composition boundary condition
            # Here we assume that both continents start from / end at the side boundary
            prm_dict["Boundary composition model"] = {
                "List of model names": "initial composition"
                }
            
            if kinematic_driven_condition_fix_initial_bd_temperature:
                prm_dict["Boundary temperature model"] = {
                    "List of model names": "initial temperature",
                    "Fixed temperature boundary indicators": "top, bottom, left, right",
                    "Allow fixed temperature on outflow boundaries": "false"
                }
        
        # Provide activation state to shared context for downstream rules
        context["kinematic_driven_condition"] = kinematic_driven_condition

# todo_slab
class PrescribConditionRule(Rule):

    requires = ["prescribe_subducting_plate_velocity", "prescribe_subducting_plate_velocity_region_method",
                "prescribe_subducting_plate_velocity_velocity_method", "prescribe_subducting_plate_velocity_hinge_relative_distance",
                "prescribe_subducting_plate_velocity_length", "prescribe_subducting_plate_velocity_depth_range", "convergence_rate"]

    defaults = {"prescribe_subducting_plate_velocity": False, "prescribe_subducting_plate_velocity_region_method":"relative_to_hinge",
                "prescribe_subducting_plate_velocity_velocity_method":"spreading_velocity", "prescribe_subducting_plate_velocity_hinge_relative_distance": 1000e3,
                "prescribe_subducting_plate_velocity_length": 500e3, "prescribe_subducting_plate_velocity_depth_range": [10e3, 30e3], "convergence_rate":0.05}
    
    requires_comments = {"convergence_rate": "Total convergence rate between subducting and overriding plate"}

    provides = []
        
    def apply(self, config, prm_dict, wb_dict, context):

        prescribe_subducting_plate_velocity = config["prescribe_subducting_plate_velocity"]
        prescribe_subducting_plate_velocity_region_method = config["prescribe_subducting_plate_velocity_region_method"]
        prescribe_subducting_plate_velocity_velocity_method = config["prescribe_subducting_plate_velocity_velocity_method"]
        prescribe_subducting_plate_velocity_hinge_relative_distance = config["prescribe_subducting_plate_velocity_hinge_relative_distance"]
        prescribe_subducting_plate_velocity_length = config["prescribe_subducting_plate_velocity_length"]
        prescribe_subducting_plate_velocity_depth_range = config["prescribe_subducting_plate_velocity_depth_range"]
        convergence_rate = config["convergence_rate"]

        # get additional parameters from context
        try:
            domain_depth = context["domain_depth"]
        except KeyError:
            raise RuleConflictError("GeometryRule needs to be put before PrescribConditionRule so that there are domain parameters in the context")
        try:
            spreading_velocity = context["spreading_velocity"]
            slab_hinge_point = context["slab_hinge_point"]
        except KeyError:
            raise RuleConflictError("SlabRule needs to be put before PrescribConditionRule so that there are slab parameters in the context")
        
        # prescribe the velocity
        if prescribe_subducting_plate_velocity:
            my_assert(not context["kinematic_driven_condition"], RuleConflictError, 
                      "The kinematic-driven condition and the prescribe condition cannot be used together")
            # figure out x1, x2, depth1 and depth2
            # note that depth1 should be deeper as it is the one has smaller y
            if prescribe_subducting_plate_velocity_region_method == "relative_to_hinge":
                x1, x2 = slab_hinge_point - prescribe_subducting_plate_velocity_hinge_relative_distance - prescribe_subducting_plate_velocity_length,\
                            slab_hinge_point - prescribe_subducting_plate_velocity_hinge_relative_distance
                x3, x4 = slab_hinge_point + prescribe_subducting_plate_velocity_hinge_relative_distance, \
                            slab_hinge_point + prescribe_subducting_plate_velocity_hinge_relative_distance + prescribe_subducting_plate_velocity_length
                depth1, depth2 = prescribe_subducting_plate_velocity_depth_range[1], prescribe_subducting_plate_velocity_depth_range[0]
            else:
                raise NotImplementedError("Now prescribe_subducting_plate_velocity_region_method could only be relative_to_hinge")

            if prescribe_subducting_plate_velocity_velocity_method == "spreading_velocity":
                velocity_constants_str = "vx=%.2f, vy=0.0, vx_ov=%.2f, vy_ov=0.0" % (spreading_velocity, spreading_velocity-convergence_rate)
            else:
                raise NotImplementedError("Now only the method of spreading_velocity method is implemented for the prescribe velocity condition")
            # check this section exists, if not, add it            
            try:
                prescribed_solution = prm_dict["Prescribed solution"]
            except KeyError:
                prm_dict["Prescribed solution"] = default_prescribed_solution_options
                prescribed_solution = prm_dict["Prescribed solution"]
                domain_constants_str = "x1=%de3, x2=%de3, x3=%de3, x4=%de3, y1=%de3, y2=%de3" % \
                    (int(x1/1e3), int(x2/1e3), int(x3/1e3), int(x4/1e3), int((domain_depth - depth1)/1e3), int((domain_depth - depth2)/1e3))
                prescribed_solution["Velocity function"]["Indicator function"]["Function constants"] = domain_constants_str
                prescribed_solution["Velocity function"]["Function"]["Function constants"] = domain_constants_str + ", " + velocity_constants_str


# The default options for prescribed solution of velocity
default_prescribed_solution_velocity_function_options = {
    "Indicator function":{
        "Variable names": "x, y",
        "Function constants": "x1=3000e3, x2=4000e4, x3=6000e3, x4=7000e3, y1=950e3, y2=980e3",
        "Function expression": "((x>x1)&&(x<x2)&&(y>y1)&&(y<y2))||((x>x3)&&(x<x4)&&(y>y1)&&(y<y2)) ? 1:0; ((x>x1)&&(x<x2)&&(y>y1)&&(y<y2))||((x>x3)&&(x<x4)&&(y>y1)&&(y<y2)) ? 1:0 "
    },
    "Function":{
        "Variable names": "x, y",
        "Function constants": "x1=3000e3, x2=4000e4, x3=6000e3, x4=7000e3, y1=950e3, y2=980e3, vx=0.04, vy=0.0, vx_ov=-0.01, vy_ov=0.0",
        "Function expression": "(x>x1)&&(x<x2)? vx:vx_ov; (x>x1)&&(x<x2)? vy:vy_ov"
    }   
}


# The default options for prescribed solution
default_prescribed_solution_options = {
    "List of model names": "velocity function",
    "Velocity function": default_prescribed_solution_velocity_function_options
}




class RheologyRule(Rule):
    """
    Controls whether a custom rheological setup is applied to the model configuration.

    This rule provides a simple switch that allows the user to enable or disable a
    predefined rheology configuration. When activated through the configuration,
    it modifies rheology-related entries in the parameter dictionary while otherwise
    leaving the template unchanged. This supports optional, user-controlled
    customization of rheological behavior without requiring changes to the base
    parameter setup.

    Required configuration parameters:

    - use_my_setup_of_rheology (bool):
      Flag indicating whether the custom rheology setup should be applied.
      Default value: False.
    - viscosity_range (list of 2):
      The range of viscosity in the model.
      Default value: [2.5e18, 2.5e23]
    """
    requires = ["use_my_setup_of_rheology", "viscosity_range", "use_safer_options", "mantle_rheology_scheme",\
                "mantle_rheology_name", "mantle_coh", "ref_strain_rate", "jump_lower_mantle",\
                    "activation_volume_lower_mantle"]
    
    defaults = {"use_my_setup_of_rheology": False, 
                "viscosity_range": [2.5e18, 2.5e23], 
                "use_safer_options": False,
                "mantle_rheology_scheme": "use_fluid",
                "mantle_rheology_name": "HK03",
                "mantle_coh": 100.0,
                "ref_strain_rate": 1e-15,
                "jump_lower_mantle": 30.0,
                "activation_volume_lower_mantle": 3e-6}

    requires_comments = {"use_my_setup_of_rheology": "Set reference strain rate to 1e-15.", "viscosity_range": "Range of viscosity in the model",
                         "use_safer_options": "Use adiabatic pressure in rheology and also cutoff unrealistic temperatures"}

    provides = []

    def apply(self, config, prm_dict, wb_dict, context):
        """
        Apply the rule to modify model configuration dictionaries in-place.

        Parameters
        ----------
        config : dict
            A dictionary of resolved configuration values for the current model case.
            This contains all parameters listed in ``requires`` and any additional
            configuration provided by the broader rule system.

        prm_dict : dict
            A nested dictionary representation of the ASPECT parameter file that this
            rule may modify in-place.

        wb_dict : dict
            A dictionary containing WorldBuilder-related configuration or data that
            rules may read from or modify in-place.

        context : dict
            A dictionary for passing shared contextual information between rules during
            execution (e.g., derived values, cached objects, or workflow state).

        Returns
        -------
        None
            This method always modifies the provided dictionaries in-place and does
            not return a value.
        """

        # Get values of configurations
        use_my_setup_of_rheology = config["use_my_setup_of_rheology"]
        mantle_rheology_scheme = config["mantle_rheology_scheme"]
        mantle_rheology_name = config["mantle_rheology_name"]
        mantle_coh = config["mantle_coh"]
        ref_strain_rate = config["ref_strain_rate"]
        jump_lower_mantle = config["jump_lower_mantle"]
        activation_volume_lower_mantle = config["activation_volume_lower_mantle"]

        # In my setup, I use a reference strain rate of 1e-15 to start the model
        if use_my_setup_of_rheology:
            prm_dict["Material model"]["Visco Plastic"]["Reference strain rate"] = "%.1e" % ref_strain_rate

        # Prescribe maximum and minimum viscosity
        # Here, just assign every phase to min and max values.
        # Later, the WeakLayerRule will further modify these by weak layer phases.
        viscosity_range = config["viscosity_range"]

        max_viscosity_dict = parse_composition_entry(prm_dict["Material model"]["Visco Plastic"]["Maximum viscosity"])
        min_viscosity_dict = parse_composition_entry(prm_dict["Material model"]["Visco Plastic"]["Minimum viscosity"])

        for key, value in min_viscosity_dict.items():
            min_viscosity_dict[key] = ["%.1e" % viscosity_range[0] for i in range(len(min_viscosity_dict[key]))]
        for key, value in max_viscosity_dict.items():
            max_viscosity_dict[key] = ["%.1e" % viscosity_range[1] for i in range(len(max_viscosity_dict[key]))]
    
        prm_dict["Material model"]["Visco Plastic"]["Maximum viscosity"] = format_composition_entry(max_viscosity_dict)
        prm_dict["Material model"]["Visco Plastic"]["Minimum viscosity"] = format_composition_entry(min_viscosity_dict)

        # Use adiabatic pressure in rheology and also cutoff unrealistic temperatures
        use_safer_options = config["use_safer_options"]
        if use_safer_options:
            prm_dict["Material model"]["Visco Plastic"]["Use adiabatic pressure in creep viscosity"] = "true"
            prm_dict["Material model"]["Visco Plastic"]["Minimum temperature for viscosity"] = "273.15"

        # apply different scheme
        # use fluid would apply the original values I received
        if mantle_rheology_scheme == "use_fluid":
            pass
        elif mantle_rheology_scheme == "combine_prefactor":
            # Assume no correction to flow law
            diff_correction = {'A': 1.0, 'p': 0.0, 'r': 0.0, 'n': 0.0, 'E': 0.0, 'V': 0.0}
            disl_correction = {'A': 1.0, 'p': 0.0, 'r': 0.0, 'n': 0.0, 'E': 0.0, 'V': 0.0}

            # Parse rheology parameters
            max_viscosity_dict = parse_composition_entry(prm_dict["Material model"]["Visco Plastic"]["Maximum viscosity"])
            min_viscosity_dict = parse_composition_entry(prm_dict["Material model"]["Visco Plastic"]["Minimum viscosity"])

            # initiate operators
            rheology_prm_dict = RHEOLOGY_PRM()
            Operator = RHEOLOGY_OPR()

            # import a depth average profile
            LEGACY_FILE_DIR = os.path.join(package_root, "hamageolib/research/haoyuan_2d_subduction/legacy_files")
            da_file = os.path.join(LEGACY_FILE_DIR, 'reference_TwoD', "depth_average.txt")
            Operator.ReadProfile(da_file)
            depths, pressures, temperatures = Operator.depths, Operator.pressures, Operator.temperatures

            # initial rheologic parameters
            diffusion_creep_ori = getattr(rheology_prm_dict, mantle_rheology_name + "_diff")
            dislocation_creep_ori = getattr(rheology_prm_dict, mantle_rheology_name + "_disl")
            rheology_dict = {'diffusion': diffusion_creep_ori, 'dislocation': dislocation_creep_ori}
            
            # prescribe the reference state
            ref_state = {}
            ref_state["Coh"] = mantle_coh # H / 10^6 Si
            ref_state["stress"] = 50.0 # MPa
            ref_state["P"] = 100.0e6 # Pa
            ref_state["T"] = 1250.0 + 273.15 # K
            ref_state["d"] = 15.0 # mu m


            # refit rheology
            rheology_dict_refit = RefitRheology(rheology_dict, diff_correction, disl_correction, ref_state)

            # derive mantle rheology
            rheology, viscosity_profile = Operator.MantleRheology(assign_rheology=True, diffusion_creep=rheology_dict_refit['diffusion'],\
                                                        dislocation_creep=rheology_dict_refit['dislocation'], save_profile=0,\
                                                        use_effective_strain_rate=True, save_json=1, Coh=mantle_coh,\
                                                        jump_lower_mantle=jump_lower_mantle, Vdiff_lm=activation_volume_lower_mantle)

            # extract the rheology components
            diff_um = rheology["diffusion_creep"]
            disl_um = rheology["dislocation_creep"]
            diff_lm = rheology["diffusion_lm"]

            # assign the default grain size
            prm_dict["Material model"]["Visco Plastic"]["Grain size"] = ("%.4e" % diff_um["d"])

            # parse the rheology configuration
            diff_A_dict = parse_composition_entry(prm_dict["Material model"]["Visco Plastic"]["Prefactors for diffusion creep"])
            disl_A_dict = parse_composition_entry(prm_dict["Material model"]["Visco Plastic"]["Prefactors for dislocation creep"])

            
            diff_E_dict = parse_composition_entry_with_phases(prm_dict["Material model"]["Visco Plastic"]["Activation energies for diffusion creep"],
                                                              instance=disl_A_dict)
            
            diff_V_dict = parse_composition_entry_with_phases(prm_dict["Material model"]["Visco Plastic"]["Activation volumes for diffusion creep"],
                                                              instance=disl_A_dict)
            
            disl_E_dict = parse_composition_entry_with_phases(prm_dict["Material model"]["Visco Plastic"]["Activation energies for dislocation creep"],
                                                              instance=disl_A_dict)
            
            disl_V_dict = parse_composition_entry_with_phases(prm_dict["Material model"]["Visco Plastic"]["Activation volumes for dislocation creep"],
                                                              instance=disl_A_dict)
            
            disl_n_dict = parse_composition_entry_with_phases(prm_dict["Material model"]["Visco Plastic"]["Stress exponents for dislocation creep"],
                                                              instance=disl_A_dict)
            

            # assign value from the selected rheology scheme
            # note that not all the compositions in the "upper_mantle_phases" need to exist.
            # They are for lookup reason.
            names_of_fields = parse_entry_as_list(prm_dict["Compositional fields"]["Names of fields"]) + ["background"]
            upper_mantle_phases = {"background": [0], 
                                   "gabbro": [0],
                                   "MORB": [0, 1],
                                   "sediment": [0, 1],
                                   "crust_upper": [0],
                                   "crust_lower": [0],
                                   "overriding":[],
                                   'harzburgite': [0]
                                   }
            lower_mantle_phases = {"background": [1], 
                                   "gabbro": [1],
                                   "MORB": [2],
                                   "sediment": [0, 2],
                                   "crust_upper": [1],
                                   "crust_lower": [1],
                                   "overriding":[],
                                   'harzburgite': [1]
                                   }
            
            for composition in names_of_fields:
                for i in upper_mantle_phases[composition]:
                    diff_A_dict[composition][i] = float(diff_um['A'])
                    diff_V_dict[composition][i] = float(diff_um['V'])
                    diff_E_dict[composition][i] = float(diff_um['E'])
                    disl_A_dict[composition][i] = float(disl_um['A'])
                    disl_V_dict[composition][i] = float(disl_um['V'])
                    disl_E_dict[composition][i] = float(disl_um['E'])
                    disl_n_dict[composition][i] = float(disl_um['n'])
                for i in lower_mantle_phases[composition]:
                    diff_A_dict[composition][i] = float(diff_lm['A'])
                    diff_V_dict[composition][i] = float(diff_lm['V'])
                    diff_E_dict[composition][i] = float(diff_lm['E'])
                    disl_A_dict[composition][i] = 1e-50  # set a big value in dislocation creep to turn it off
                    disl_n_dict[composition][i] = 1.0
                    disl_V_dict[composition][i] = 0.0
                    disl_E_dict[composition][i] = 0.0

            
            prm_dict["Material model"]["Visco Plastic"]["Prefactors for diffusion creep"] = format_composition_entry(diff_A_dict, "%.4e")
            prm_dict["Material model"]["Visco Plastic"]["Activation volumes for diffusion creep"] = format_composition_entry(diff_V_dict, "%.4e")
            prm_dict["Material model"]["Visco Plastic"]["Activation energies for diffusion creep"] = format_composition_entry(diff_E_dict, "%.4e")
            prm_dict["Material model"]["Visco Plastic"]["Prefactors for dislocation creep"] = format_composition_entry(disl_A_dict, "%.4e")
            prm_dict["Material model"]["Visco Plastic"]["Activation volumes for dislocation creep"] = format_composition_entry(disl_V_dict, "%.4e")
            prm_dict["Material model"]["Visco Plastic"]["Activation energies for dislocation creep"] = format_composition_entry(disl_E_dict, "%.4e")
            prm_dict["Material model"]["Visco Plastic"]["Stress exponents for dislocation creep"] = format_composition_entry(disl_n_dict, "%.2f")
        
        else:
            raise ValueError("mantle_rheology_scheme needs to be either use_fluid or combine_prefactor")


class WeakLayerRule(Rule):
    """
    Configures the presence and properties of a weak layer in the model.

    This rule modifies material and mesh-related parameter entries to represent a
    mechanically weak layer associated with selected compositions. It adjusts phase
    transition parameters, constrains viscosities around a prescribed weak-layer
    value, and (optionally) enforces maximum mesh refinement for the weak layer when
    isosurfaces are used. The rule operates by updating the parameter dictionary in a
    controlled, composition-aware manner while leaving unrelated settings unchanged.

    Required configuration parameters:

    - weak_layer_compositions (list[str]):
      A list of composition names that should be treated as belonging to the weak
      layer.
      Default value: ["MORB", "sediment"].

    - weak_layer_viscosity (float):
      The target viscosity (in Pa·s) assigned to the weak layer. The rule enforces
      this value by slightly bounding the minimum and maximum viscosities around it.
      Default value: 2.5e19.

    - weak_layer_cutoff_depth (float):
      Depth (in meters) of the upper phase transition associated with the weak layer,
      used to modify phase transition depths for the selected compositions.
      Default value: 125e3.

    - weak_layer_transition_width (float):
      Width (in meters) of the phase transition zone for the weak layer compositions.
      Default value: 10e3.

    - force_weak_layer_max_refinement (bool):
      Flag indicating whether the mesh refinement level should be forced to the
      maximum for weak layer compositions when isosurfaces are enabled.
      Default value: False.
    """
    
    requires = ["weak_layer_compositions", "weak_layer_viscosity", "weak_layer_cutoff_depth", "weak_layer_transition_width", "force_weak_layer_max_refinement",
                "use_isosurfaces", "weak_layer_rheology_scheme", "weak_layer_friction_factor", "weak_layer_minimum_viscosity"]
    
    defaults = {"weak_layer_compositions": ["MORB", "sediment"],
                "weak_layer_rheology_scheme": "constant viscosity",
                "weak_layer_viscosity": 2.5e19, 
                "weak_layer_cutoff_depth": 125e3, 
                "weak_layer_transition_width":10e3, 
                "force_weak_layer_max_refinement": False,
                "use_isosurfaces": False,
                "weak_layer_friction_factor": 0.02,
                "weak_layer_minimum_viscosity": 2e20
                }
    
    requires_comments = {"weak_layer_compositions": "The weak layer is expand to these compositions. Phase transitions of them are set up consistently.",
                         "force_weak_layer_max_refinement": "Force all weak layer composition with the maximum refinement level with the isosurfaces.",
                         "weak_layer_friction_factor": "If the user choose the low friction scheme, then the value of friction and cohesion are multiplied by this factor.",
                         "weak_layer_minimum_viscosity": "If the user choose the low friction scheme, then this value is used to set the minimum viscosity of the shear zone to prevent undershooting."}

    provides = []
    
    def apply(self, config, prm_dict, wb_dict, context):
        """
        Apply the rule to modify model configuration dictionaries in-place.

        Parameters
        ----------
        config : dict
            A dictionary of resolved configuration values for the current model case.
            This contains all parameters listed in ``requires`` and any additional
            configuration provided by the broader rule system.

        prm_dict : dict
            A nested dictionary representation of the ASPECT parameter file that this
            rule may modify in-place.

        wb_dict : dict
            A dictionary containing WorldBuilder-related configuration or data that
            rules may read from or modify in-place.

        context : dict
            A dictionary for passing shared contextual information between rules during
            execution (e.g., derived values, cached objects, or workflow state).

        Returns
        -------
        None
            This method always modifies the provided dictionaries in-place and does
            not return a value.
        """

        # Get the compositions of weak layer and the assigned viscosity
        weak_layer_compositions = config["weak_layer_compositions"]
        weak_layer_viscosity = config["weak_layer_viscosity"]
        weak_layer_cutoff_depth = config["weak_layer_cutoff_depth"]
        weak_layer_transition_width = config["weak_layer_transition_width"]
        force_weak_layer_max_refinement = config["force_weak_layer_max_refinement"]
        use_isosurfaces = config["use_isosurfaces"]
        weak_layer_rheology_scheme = config["weak_layer_rheology_scheme"]
        weak_layer_friction_factor = config["weak_layer_friction_factor"]
        weak_layer_minimum_viscosity = config["weak_layer_minimum_viscosity"]

        # Expand and make a new phase if compositions are not from "MORB" or "sediment"
        for composition in weak_layer_compositions:
            if composition not in ["MORB", "sediment"]:
                expand_phase_in_composition_from_prm_recursive(prm_dict, composition, 0, 0,
                                                                force_expand_entries=["Phase transition depths", "Phase transition widths",\
                                                                                     "Phase transition temperatures", "Phase transition Clapeyron slopes"],
                                                                force_expand_length=2)

        # Set up the related phase transitions 
        PT_depth_dict = parse_composition_entry(prm_dict["Material model"]["Visco Plastic"]["Phase transition depths"])
        PT_width_dict = parse_composition_entry(prm_dict["Material model"]["Visco Plastic"]["Phase transition widths"])
        for composition in weak_layer_compositions:
            PT_depth_dict[composition][0] = "%.1f" % weak_layer_cutoff_depth
            PT_width_dict[composition][0] = "%.1f" % weak_layer_transition_width
        prm_dict["Material model"]["Visco Plastic"]["Phase transition depths"] = format_composition_entry(PT_depth_dict)
        prm_dict["Material model"]["Visco Plastic"]["Phase transition widths"] = format_composition_entry(PT_width_dict)

        # Make sure the refinement is set to max level for the weak layer compositions
        if force_weak_layer_max_refinement:
            if use_isosurfaces:
                isosurfaces = parse_isosurfaces_entry(prm_dict["Mesh refinement"]["Isosurfaces"]["Isosurfaces"])
                for isosurface in isosurfaces:
                    if isosurface["composition"] in weak_layer_compositions:
                        isosurface["min"] = "max"
                        isosurface["max"] = "max"
                prm_dict["Mesh refinement"]["Isosurfaces"]["Isosurfaces"] = format_isosurfaces_entry(isosurfaces)
            else:
                raise NotImplementedError("The option of force_weak_layer_max_refinement is only implemented with use_isosurfaces")

        # Maximum viscosity is slightly larger than the assigned weak layer viscosity (by 0.4%)
        # Minimum viscosity is slightly smaller than the assigned weak layer viscosity (by 0.4%)
        if weak_layer_rheology_scheme == "constant viscosity":
            max_viscosity_dict = parse_composition_entry(prm_dict["Material model"]["Visco Plastic"]["Maximum viscosity"])
            min_viscosity_dict = parse_composition_entry(prm_dict["Material model"]["Visco Plastic"]["Minimum viscosity"])
            for composition in weak_layer_compositions:
                max_viscosity_dict[composition][0] = "%.3e" % (weak_layer_viscosity * 1.0004)
                min_viscosity_dict[composition][0] = "%.3e" % (weak_layer_viscosity * 0.9996)
            prm_dict["Material model"]["Visco Plastic"]["Maximum viscosity"] = format_composition_entry(max_viscosity_dict)
            prm_dict["Material model"]["Visco Plastic"]["Minimum viscosity"] = format_composition_entry(min_viscosity_dict)
        elif weak_layer_rheology_scheme == "low friction":
            # todo_crust
            disl_A_dict = parse_composition_entry(prm_dict["Material model"]["Visco Plastic"]["Prefactors for dislocation creep"])
            diff_A_dict = parse_composition_entry(prm_dict["Material model"]["Visco Plastic"]["Prefactors for diffusion creep"])

            angle_friction_dict = parse_composition_entry_with_phases(prm_dict["Material model"]["Visco Plastic"]["Angles of internal friction"],
                                                                      instance=disl_A_dict)
            cohesion_dict = parse_composition_entry_with_phases(prm_dict["Material model"]["Visco Plastic"]["Cohesions"],
                                                                      instance=disl_A_dict)
            min_viscosity_dict = parse_composition_entry_with_phases(prm_dict["Material model"]["Visco Plastic"]["Minimum viscosity"],
                                                                     instance=disl_A_dict)


            # For each composition in the weak layer, ensures the weak friction value as well as the quartz flow law is turned on 
            weak_layer_friction = np.tan(angle_friction_dict["background"][0]*np.pi/180.0) * weak_layer_friction_factor
            weak_layer_cohesion = cohesion_dict["background"][0] * weak_layer_friction_factor
            for composition in weak_layer_compositions:
                # set weak plastic law
                angle_friction_dict[composition][0] = "%.3e" % (180.0/np.pi*np.arctan(weak_layer_friction))
                cohesion_dict[composition][0] = "%.3e" % weak_layer_cohesion
                min_viscosity_dict[composition][0] = "%.3e" % weak_layer_minimum_viscosity
                # turn off diffusion creep
                diff_A_dict[composition][0] = 1e-50

            # assign the angle of friction            
            prm_dict["Material model"]["Visco Plastic"]["Angles of internal friction"] = format_composition_entry(angle_friction_dict)
            prm_dict["Material model"]["Visco Plastic"]["Cohesions"] = format_composition_entry(cohesion_dict)
            prm_dict["Material model"]["Visco Plastic"]["Minimum viscosity"] = format_composition_entry(min_viscosity_dict)

            prm_dict["Material model"]["Visco Plastic"]["Prefactors for diffusion creep"] = format_composition_entry(diff_A_dict)




class SolverRule(Rule):

    # todo_rebase
    
    requires = ["stokes_solver_type", "skip_expensive_stokes", "max_nonlinear_iterations", "linear_solver_tolerance", "number_of_cheap_Stokes_solver_steps",
                "GMRES_solver_restart_length", "nonlinear_solver_tolerance", "nonlinear_solver_failure_strategy"]
    
    defaults = {"stokes_solver_type": "block AMG", 
                "skip_expensive_stokes": False, 
                "max_nonlinear_iterations": 70, 
                "linear_solver_tolerance":5e-5,
                "number_of_cheap_Stokes_solver_steps":20000, 
                "GMRES_solver_restart_length": 1000, 
                "nonlinear_solver_tolerance": 5e-3,
                "nonlinear_solver_failure_strategy": "cut timestep size"}
    
    requires_comments = {"skip_expensive_stokes": "Within a nonlinear solver, Skip the expensive stokes iteration even the cheap one fails and continue next linear iteration."}

    provides = []

    def apply(self, config, prm_dict, wb_dict, context):
        _configure_current_aspect_parameters(prm_dict)
        skip_expensive_stokes = config["skip_expensive_stokes"]
        max_nonlinear_iterations = config["max_nonlinear_iterations"]
        linear_solver_tolerance = config["linear_solver_tolerance"]
        number_of_cheap_Stokes_solver_steps = config["number_of_cheap_Stokes_solver_steps"]
        GMRES_solver_restart_length = config["GMRES_solver_restart_length"]
        stokes_solver_type = config["stokes_solver_type"]
        nonlinear_solver_tolerance = config["nonlinear_solver_tolerance"]
        nonlinear_solver_failure_strategy = config["nonlinear_solver_failure_strategy"]

        # configure max nonlinear interations
        prm_dict["Max nonlinear iterations"] = "%d" % max_nonlinear_iterations
        prm_dict["Nonlinear solver tolerance"] = "%.1e" % nonlinear_solver_tolerance
        prm_dict["Nonlinear solver failure strategy"] = nonlinear_solver_failure_strategy

        # configure linear solver scheme
        prm_dict["Solver parameters"]["Stokes solver parameters"]["Stokes solver type"] = stokes_solver_type
        prm_dict["Solver parameters"]["Stokes solver parameters"]["Linear solver tolerance"] = "%.1e" % linear_solver_tolerance
        prm_dict["Solver parameters"]["Stokes solver parameters"]["Number of cheap Stokes solver steps"] = "%d" % number_of_cheap_Stokes_solver_steps
        prm_dict["Solver parameters"]["Stokes solver parameters"]["GMRES solver restart length"] = "%d" % GMRES_solver_restart_length

        # configure solver to skip expensive stokes solves
        if skip_expensive_stokes:
            prm_dict["Linear solver failure strategy"] = "continue with nonlinear solver"
            prm_dict["Solver parameters"]["Stokes solver parameters"]["Maximum number of expensive Stokes solver steps"] = "0"

# todo_crust
class OceanRule(Rule):

    requires = ["fix_continent_rheology_prefactor", "ocean_layer_rheology_scheme", "weak_layer_compositions"]

    defaults = {
                "fix_continent_rheology_prefactor": False,
                "ocean_layer_rheology_scheme": "default",
                "weak_layer_compositions": ["MORB", "sediment"]
                }

    requires_comments = {
    }

    def apply(self, config, prm_dict, wb_dict, context):

        ocean_layer_rheology_scheme = config["ocean_layer_rheology_scheme"]
        fix_continent_rheology_prefactor = config["fix_continent_rheology_prefactor"]
        weak_layer_compositions = config["weak_layer_compositions"]

        if ocean_layer_rheology_scheme == "mineral rheology":

            # get the rheology parameters for the continent
            diffusion_continent, dislocation_continent, plasticity_continent = get_continental_rheology(fix_continent_rheology_prefactor=fix_continent_rheology_prefactor)

            # parse in the angle of friction as phase options
            disl_A_dict = parse_composition_entry(prm_dict["Material model"]["Visco Plastic"]["Prefactors for dislocation creep"])
            diff_A_dict = parse_composition_entry(prm_dict["Material model"]["Visco Plastic"]["Prefactors for diffusion creep"])

            disl_n_dict = parse_composition_entry_with_phases(prm_dict["Material model"]["Visco Plastic"]["Stress exponents for dislocation creep"],
                                                              instance=disl_A_dict)

            disl_E_dict = parse_composition_entry_with_phases(prm_dict["Material model"]["Visco Plastic"]["Activation energies for dislocation creep"],
                                                              instance=disl_A_dict)

            disl_V_dict = parse_composition_entry_with_phases(prm_dict["Material model"]["Visco Plastic"]["Activation volumes for dislocation creep"],
                                                              instance=disl_A_dict)
            
            diff_E_dict = parse_composition_entry_with_phases(prm_dict["Material model"]["Visco Plastic"]["Activation energies for diffusion creep"],
                                                              instance=disl_A_dict)

            diff_V_dict = parse_composition_entry_with_phases(prm_dict["Material model"]["Visco Plastic"]["Activation volumes for diffusion creep"],
                                                              instance=disl_A_dict)
            
            diff_p_dict = parse_composition_entry_with_phases(prm_dict["Material model"]["Visco Plastic"]["Grain size exponents for diffusion creep"],
                                                              instance=disl_A_dict)
            
            for composition in weak_layer_compositions:
        
                # fix with the quartz flow law
                # Assign rheological and density properties to continental compositions
                disl_A_dict[composition][0] = float(dislocation_continent["crust_upper"]['A'])
                disl_n_dict[composition][0] = float(dislocation_continent["crust_upper"]['n'])
                disl_E_dict[composition][0] = float(dislocation_continent["crust_upper"]['E'])
                disl_V_dict[composition][0] = float(dislocation_continent["crust_upper"]['V'])
                diff_A_dict[composition][0] = float(diffusion_continent["crust_upper"]['A'])
                diff_p_dict[composition][0] = float(diffusion_continent["crust_upper"]['p'])
                diff_E_dict[composition][0] = float(diffusion_continent["crust_upper"]['E'])
                diff_V_dict[composition][0] = float(diffusion_continent["crust_upper"]['V'])

            prm_dict["Material model"]["Visco Plastic"]["Prefactors for dislocation creep"] = format_composition_entry(disl_A_dict)
            prm_dict["Material model"]["Visco Plastic"]["Stress exponents for dislocation creep"] = format_composition_entry(disl_n_dict)
            prm_dict["Material model"]["Visco Plastic"]["Activation energies for dislocation creep"] = format_composition_entry(disl_E_dict)
            prm_dict["Material model"]["Visco Plastic"]["Activation volumes for dislocation creep"] = format_composition_entry(disl_V_dict)
            prm_dict["Material model"]["Visco Plastic"]["Prefactors for diffusion creep"] = format_composition_entry(diff_A_dict)
            prm_dict["Material model"]["Visco Plastic"]["Activation energies for diffusion creep"] = format_composition_entry(diff_E_dict)
            prm_dict["Material model"]["Visco Plastic"]["Activation volumes for diffusion creep"] = format_composition_entry(diff_V_dict)
            prm_dict["Material model"]["Visco Plastic"]["Grain size exponents for diffusion creep"] = format_composition_entry(diff_p_dict)

        elif ocean_layer_rheology_scheme == "default":
            pass

        else:
            raise NotImplementedError()

class ContinentRule(Rule): 
    """
    Configure continental structures in the model domain.

    This rule optionally adds continental lithosphere to the overriding plate,
    the subducting plate, or both. It modifies compositional fields, updates
    WorldBuilder features, and assigns rheological and density properties
    consistent with a continental extension reference model. The rule also
    records the resulting continental rheology in the shared context for
    downstream use.

    Required configuration parameters:

    add_continents (str):
        Controls whether continents are added to the model.
        Allowed values: "none", "overriding", "subducting", "both".
        Default value: "none"

    continent_depth_levels (list of float):
        Depth levels (in meters) defining boundaries between continental
        compositional layers (e.g., upper crust–lower crust and lower crust–mantle).
        The list length must match the number of continental layers defined.
        Default value: [20e3, 40e3]

    subducting_continent_length (float):
        Horizontal length (in meters) of the continental portion attached
        to the subducting plate. Only used when add_continents is "both".
        Default value: -1

    upper_crust_water_wt_percent
        water weight percent. The default value is 0.15 wt %. This value is used
        because the Gleason and Tullis 1995 reported value of 0.15 wt %.

    upper_crust_scaling_factor
        This factor will additionally weaken/strengthen the upper-crust rheology from experiment,
        depending on value smaller/bigger than 1.0

    lower_crust_water_fugacity
        lower mantle water fugacity value. The default value is 1 MPa. This value is used 
        because the Rybachi et al., 2006 uses water fugacity in their flow law.
    """
    requires = ["add_continents", "continent_depth_levels", "subducting_continent_length", "chapman_model_type",
                "chapman_model_surface_heatflux", "fix_continent_rheology_prefactor", "continent_taper_length",
                "continent_taper_upper_crust_thickness", "continent_taper_lower_crust_thickness", "continent_taper_sediment_thickness",
                "fix_continent_rheology_with_phase_transition", "include_phase_transition", "PT_config_file",
                "fix_surface_mesh_resolution", "upper_crust_water_wt_percent", "lower_crust_water_fugacity",
                "upper_crust_scaling_factor"]

    defaults = {"add_continents": "none",\
                "continent_depth_levels": [20e3, 40e3],\
                    "subducting_continent_length": -1,
                    "chapman_model_type": "default",
                    "chapman_model_surface_heatflux": 0.055,
                    "fix_continent_rheology_prefactor": False,
                    "continent_taper_length": -1.0,
                    "continent_taper_upper_crust_thickness": 3.5e3,
                    "continent_taper_lower_crust_thickness": 3.5e3,
                    "continent_taper_sediment_thickness": 4e3,
                    "fix_continent_rheology_with_phase_transition": False,
                    "include_phase_transition": False,
                    "PT_config_file": "hamageolib/research/haoyuan_collision0/files/HeFESTo/phases_fit_04242026.json",
                    "fix_surface_mesh_resolution": False,
                    "upper_crust_water_wt_percent": 0.15,
                    "lower_crust_water_fugacity": 1.0,
                    "upper_crust_scaling_factor": 1.0}

    requires_comments = {"add_continents": "Whether to add continents in the model. This option could be \"none\", \"overriding\", \"subducting\", \"both\"",
                         "continent_depth_levels": "Depth levels of the boundary between compositions (e.g. between upper and lower crust, lower crust and mantle)",
                         "subducting_continent_length": "Length of the continent at the end of the subducting plate.",
                         "chapman_model_type": "Type of Chapman model configuration, the default approach prescribes layer HPE, temperature and heat flux.\
                            the partition coefficent approach would first compute layer parameters by assigning a partition coefficent as defined in the \
                            Hasterok and Chapman, 2011 paper",
                         "chapman_model_surface_heatflux": "Surface heat flux value used in the Chapman model",
                         "upper_crust_water_wt_percent": "Water weight percent to use with Gleason and Tullis 1995. The default value is 0.15 wt %.",
                         "lower_crust_water_fugacity": "Lower mantle water fugacity value to be used with the Rybachi et al., 2006.",
                         "upper_crust_scaling_factor": "Weaken/strengthen the upper-crust rheology from experiment, depending on value smaller/bigger than 1.0"
                         } 
    
    provides = ["continent_rheology"]

    def apply(self, config, prm_dict, wb_dict, context):
        """
        Apply this rule to modify model configuration dictionaries.

        Parameters
        ----------
        config : dict
            Dictionary containing resolved configuration parameters required
            by this rule. All keys listed in `requires` are guaranteed to be
            present, either provided explicitly or filled from `defaults`.

        prm_dict : dict
            Dictionary representing the ASPECT parameter file structure.
            This rule may modify compositional fields and material model
            properties in-place.

        wb_dict : dict
            Dictionary representing the WorldBuilder configuration.
            This rule may modify features and thermal structures in-place.

        context : dict
            Shared dictionary used to exchange global or derived quantities
            between rules (e.g., plate geometry or domain parameters).
            This rule reads geometry information and may store derived
            rheological information.

        Returns
        -------
        None
            This method modifies `prm_dict`, `wb_dict`, and/or `context`
            in-place and returns None.
        """
        chapman_model_type = config["chapman_model_type"]
        chapman_model_surface_heatflux = config["chapman_model_surface_heatflux"]
        fix_continent_rheology_prefactor = config["fix_continent_rheology_prefactor"]
        continent_taper_length = config["continent_taper_length"]
        continent_taper_upper_crust_thickness = config["continent_taper_upper_crust_thickness"]
        continent_taper_lower_crust_thickness = config["continent_taper_lower_crust_thickness"]
        continent_taper_sediment_thickness = config["continent_taper_sediment_thickness"]
        fix_continent_rheology_with_phase_transition = config["fix_continent_rheology_with_phase_transition"]
        include_phase_transition = config["include_phase_transition"]
        PT_config_file = config["PT_config_file"]
        fix_surface_mesh_resolution = config["fix_surface_mesh_resolution"]
        upper_crust_water_wt_percent = config["upper_crust_water_wt_percent"]
        lower_crust_water_fugacity = config["lower_crust_water_fugacity"]
        upper_crust_scaling_factor = config["upper_crust_scaling_factor"]

        # handle the overriding plate
        if config["add_continents"] == "both" or config["add_continents"] == "overriding":
            pass
            # Define names for new continental compositional fields
            name_upper = "crust_upper"
            name_lower = "crust_lower"
            N_continent = 2

            continent_depth_levels = config["continent_depth_levels"]
            assert(len(continent_depth_levels) == N_continent)

            # Duplicate an existing crustal composition to create upper and lower crust
            duplicate_composition_from_prm(prm_dict, "gabbro", name_upper)
            duplicate_composition_from_prm(prm_dict, "gabbro", name_lower)

            # Remove the overriding composition to replace it with continental layers
            remove_idx = delete_composition_from_prm(prm_dict, "overriding")

            N_fields = int(prm_dict["Compositional fields"]["Number of fields"])

            # Identify indices of newly added compositional fields
            idx_upper = N_fields - 2
            idx_lower = N_fields - 1

            # Update WorldBuilder version to ensure compatibility with features used below
            wb_dict["version"] =  "1.2"

            # Locate overriding plate feature for modification
            idx_feature, feature = find_WB_feature_by_name(wb_dict, "Overriding Plate")
            assert(idx_feature is not None)

            # Convert overriding plate model to a continental plate
            feature["model"] = "continental plate"

            feature["max depth"] = 200e3

            # Assign layered compositional structure to continental plate
            feature["composition models"] += [
                {
                    "model": "uniform",
                    "compositions": [
                        idx_upper + 1
                    ],
                    "min depth": 0,
                    "max depth": continent_depth_levels[0]
                },
                {
                    "model": "uniform",
                    "compositions": [
                        idx_lower + 1
                    ],
                    "min depth": continent_depth_levels[0],
                    "max depth": continent_depth_levels[1]
                }
            ]
            
            remove_composition_from_wb_recursive(wb_dict, [remove_idx])
            

            # Define depth-dependent thermal structure for continental layers
            temperature_models = []

            if chapman_model_type == "default":

                if not np.isclose(chapman_model_surface_heatflux, 0.055):
                    raise ValueError("For the default type of Chapman model, the surface heat flux must be 0.055 W/m^2")

                p_dict = {
                    'h': 120e3, 
                    'z1': continent_depth_levels[0], 
                    'z2': continent_depth_levels[1], 
                    'ts1': 273.0, 
                    'ts2': 633.0, 
                    'ts3': 893.0, 
                    'A1': 1e-6, 
                    'A2': 0.25e-6, 
                    'A3': 0.0, 
                    'k1': 2.5, 
                    'k2': 2.5, 
                    'k3': 4.0, 
                    'qs1': chapman_model_surface_heatflux, 
                    'qs2': 0.035, 
                    'qs3': 0.030
                    }
            
            elif chapman_model_type == "partition coefficient":

                partition_coefficient = 0.74

                conductivity = None, 
                if np.isclose(chapman_model_surface_heatflux, 0.04):
                    conductivity = [3.2, 3.2, 3.2]

                elif np.isclose(chapman_model_surface_heatflux, 0.08):
                    conductivity = 2.5
                
                else:
                    raise NotImplementedError("The required surface heat flux value is not implemented yet by \
                                              the partition coefficent approach.")

                geotherm = ContinentalThermChapmanPartition(chapman_model_surface_heatflux, partition_coefficient,
                                                            # conductivity=conductivity,
                                                            upper_crust_thickness=20e3,
                                                            lower_crust_thickness=20e3,
                                                            surface_temperature=273.0)
            
                p_dict = geotherm.derived_parameters()
            
            else:
                raise ValueError("The chapman_model_type must be either default or partition coefficient")
            
            upper_crust_temperature_model = {
                "model":"chapman", 
                "max depth":p_dict["z1"], 
                "top temperature": p_dict["ts1"], 
                "top heat flux":p_dict["qs1"], 
                "thermal conductivity":p_dict["k1"], 
                "heat generation per unit volume":p_dict["A1"]
                }

            temperature_models.append(upper_crust_temperature_model)

            lower_crust_temperature_model = {
                "model":"chapman", 
                "min depth":p_dict["z1"], 
                "max depth":p_dict["z2"], 
                "top temperature": p_dict["ts2"], 
                "top heat flux": p_dict["qs2"], 
                "thermal conductivity":p_dict["k2"], 
                "heat generation per unit volume":p_dict["A2"]
            }
            
            temperature_models.append(lower_crust_temperature_model)
            
            mantle_temperature_model = {
                "model":"chapman", 
                "min depth":p_dict["z2"], 
                "max depth":p_dict["h"], 
                "top temperature": p_dict["ts3"], 
                "top heat flux": p_dict["qs3"], 
                "thermal conductivity": p_dict["k3"], 
                "heat generation per unit volume":p_dict["A3"]
            }

            temperature_models.append(mantle_temperature_model)

            feature["temperature models"] = temperature_models

            if fix_surface_mesh_resolution:
                # fix max refinement in the crust upper layer
                # this is typically needed for running the fastscape coupled model
                isosurfaces = parse_isosurfaces_entry(prm_dict["Mesh refinement"]["Isosurfaces"]["Isosurfaces"])
                for isosurface in isosurfaces:
                    if isosurface["composition"] == "crust_upper":
                        isosurface["min"] = "max"
                        isosurface["max"] = "max"
                prm_dict["Mesh refinement"]["Isosurfaces"]["Isosurfaces"] = format_isosurfaces_entry(isosurfaces)


        # handle the subducting plate
        if config["add_continents"] == "both":

            # Assign a change at the end if tapering is applied
            taper_length_foo = 0.0
            if continent_taper_length > 0.0:
                taper_length_foo = continent_taper_length

            # Retrieve geometric parameters for constructing subducting continent
            subducting_continent_length = config["subducting_continent_length"]
            subducting_plate_length = context["slab_hinge_point"] - context["plate_start_point"]

            # Validate provided continental length
            if subducting_continent_length < 0:
                raise ValueError("Option set to create both continents, but trivial value is assigned to subducting_continent_length")
            if subducting_continent_length > subducting_plate_length:
                raise ValueError("Assigned length of the continent (%.2e) cannot be longer than the assigned length of the plate (%.2e)" % (subducting_continent_length, subducting_plate_length))
            
            # Compute endpoint of subducting continental block
            continent_end_point = context["plate_start_point"] + subducting_continent_length

            # Duplicate overriding plate feature to construct subducting continent
            idx_feature, feature = find_WB_feature_by_name(wb_dict, "Overriding Plate")
            new_feature = deepcopy(feature)

            new_feature["name"] = "Subducting Continent"
            new_feature["coordinates"] = [
                [
                    context["plate_start_point"],
                    -100000.0
                ],
                [
                    context["plate_start_point"],
                    100000.0
                ],
                [
                    continent_end_point - taper_length_foo,
                    100000.0
                ],
                [
                    continent_end_point - taper_length_foo,
                    -100000.0
                ]
            ]

            # Insert new continental feature immediately after overriding plate
            wb_dict["features"].insert(idx_feature+1, new_feature)
            idx_feature_c = idx_feature+1

            # Modify original subducting plate geometry to exclude continental segment
            idx_feature, feature = find_WB_feature_by_name(wb_dict, "Subducting Plate")

            feature["coordinates"][2][0] = continent_end_point
            feature["coordinates"][3][0] = continent_end_point

            # taper the margin
            if continent_taper_length > 0.0:
                new_feature_1 = deepcopy(new_feature)

                new_feature_1["name"] = "Subducting Continent Margin"

                new_feature_1["coordinates"] = [
                    [
                        continent_end_point - taper_length_foo,
                        -100000.0
                    ],
                    [
                        continent_end_point - taper_length_foo,
                        100000.0
                    ],
                    [
                        continent_end_point,
                        100000.0
                    ],
                    [
                        continent_end_point,
                        -100000.0
                    ]
                ]
                
                # Insert continental margin feature immediately after subducting continental platte
                compositional_field_names = parse_entry_as_list(prm_dict["Compositional fields"]["Names of fields"])
                index_sediment = compositional_field_names.index("sediment")

                wb_dict["features"].insert(idx_feature_c+1, new_feature_1)

                compo_dict_0, compo_dict_1 = new_feature_1["composition models"][0], new_feature_1["composition models"][1]
                max_depth_0, max_depth_1 = compo_dict_0["max depth"], compo_dict_1["max depth"]

                taper_line = [[continent_end_point - taper_length_foo,-100000.0],[continent_end_point - taper_length_foo,100000.0]]

                depth_entry_s = [[continent_taper_sediment_thickness],\
                 [0.0, taper_line]]
                depth_entry_0 = [[continent_taper_upper_crust_thickness+continent_taper_sediment_thickness],\
                 [max_depth_0, taper_line]]
                depth_entry_1 = [[continent_taper_upper_crust_thickness+continent_taper_lower_crust_thickness+continent_taper_sediment_thickness],\
                 [max_depth_1, taper_line]]
                
                compo_dict_0["min depth"] = deepcopy(depth_entry_s)
                compo_dict_0["max depth"] = deepcopy(depth_entry_0)
                compo_dict_1["min depth"] = deepcopy(depth_entry_0)
                compo_dict_1["max depth"] = deepcopy(depth_entry_1)

                compo_dict_s = deepcopy(compo_dict_0)
                compo_dict_s.pop("min depth")
                compo_dict_s["max depth"] = deepcopy(depth_entry_s)
                compo_dict_s["compositions"] = [index_sediment]
                new_feature_1["composition models"].insert(0, compo_dict_s)

                context["continent_taper_length"] = taper_length_foo
            else:
                context["continent_taper_length"] = 0.0

            context["continent_end_point"] = continent_end_point


        # Handle material properties: rheology and density
        rheology_continent_dict = None
        if config["add_continents"] == "both" or config["add_continents"] == "overriding":

            # get the rheology parameters for the continent
            diffusion_continent, dislocation_continent, plasticity_continent = get_continental_rheology(
                fix_continent_rheology_prefactor=fix_continent_rheology_prefactor,
                upper_crust_water_wt_percent=upper_crust_water_wt_percent,
                lower_crust_water_fugacity=lower_crust_water_fugacity,
                upper_crust_scaling_factor=upper_crust_scaling_factor)

            # Read and parse existing material model entries
            density_dict = parse_composition_entry(prm_dict["Material model"]["Visco Plastic"]["Densities"])
            disl_A_dict = parse_composition_entry(prm_dict["Material model"]["Visco Plastic"]["Prefactors for dislocation creep"])
            diff_A_dict = parse_composition_entry(prm_dict["Material model"]["Visco Plastic"]["Prefactors for diffusion creep"])

            # Ensure dislocation creep parameters are stored per-composition
            disl_n_dict = parse_composition_entry_with_phases(prm_dict["Material model"]["Visco Plastic"]["Stress exponents for dislocation creep"],
                                                              instance=disl_A_dict)
            
            disl_E_dict = parse_composition_entry_with_phases(prm_dict["Material model"]["Visco Plastic"]["Activation energies for dislocation creep"],
                                                              instance=disl_A_dict)
            
            disl_V_dict = parse_composition_entry_with_phases(prm_dict["Material model"]["Visco Plastic"]["Activation volumes for dislocation creep"],
                                                              instance=disl_A_dict)
            
            diff_E_dict = parse_composition_entry_with_phases(prm_dict["Material model"]["Visco Plastic"]["Activation energies for diffusion creep"],
                                                              instance=disl_A_dict)

            diff_V_dict = parse_composition_entry_with_phases(prm_dict["Material model"]["Visco Plastic"]["Activation volumes for diffusion creep"],
                                                              instance=disl_A_dict)
            
            diff_p_dict = parse_composition_entry_with_phases(prm_dict["Material model"]["Visco Plastic"]["Grain size exponents for diffusion creep"],
                                                              instance=disl_A_dict)
            
            angle_friction_dict = parse_composition_entry_with_phases(prm_dict["Material model"]["Visco Plastic"]["Angles of internal friction"],
                                                              instance=disl_A_dict)

            cohesion_dict = parse_composition_entry_with_phases(prm_dict["Material model"]["Visco Plastic"]["Cohesions"],
                                                                instance=disl_A_dict)
            

            # Assign rheological and density properties to continental compositions
            # todo_crust
            density_dict["crust_upper"] = 2700.0
            disl_A_dict["crust_upper"][0] = float(dislocation_continent["crust_upper"]['A'])
            disl_n_dict["crust_upper"][0] = float(dislocation_continent["crust_upper"]['n'])
            disl_E_dict["crust_upper"][0] = float(dislocation_continent["crust_upper"]['E'])
            disl_V_dict["crust_upper"][0] = float(dislocation_continent["crust_upper"]['V'])
            angle_friction_dict["crust_upper"][0] = float(plasticity_continent["friction_angle"])
            cohesion_dict["crust_upper"][0] = float(plasticity_continent["cohesion"])
            diff_A_dict["crust_upper"][0] = float(diffusion_continent["crust_upper"]['A'])
            diff_E_dict["crust_upper"][0] = float(diffusion_continent["crust_upper"]['E'])
            diff_V_dict["crust_upper"][0] = float(diffusion_continent["crust_upper"]['V'])
            diff_p_dict["crust_upper"][0] = float(diffusion_continent["crust_upper"]['p'])
            
            density_dict["crust_lower"] = 2900.0
            disl_A_dict["crust_lower"][0] = float(dislocation_continent["crust_lower"]['A'])
            disl_n_dict["crust_lower"][0] = float(dislocation_continent["crust_lower"]['n'])
            disl_E_dict["crust_lower"][0] = float(dislocation_continent["crust_lower"]['E'])
            disl_V_dict["crust_lower"][0] = float(dislocation_continent["crust_lower"]['V'])
            angle_friction_dict["crust_lower"][0] = float(plasticity_continent["friction_angle"])
            cohesion_dict["crust_lower"][0] = float(plasticity_continent["cohesion"])
            diff_A_dict["crust_lower"][0] = float(diffusion_continent["crust_lower"]['A'])
            diff_E_dict["crust_lower"][0] = float(diffusion_continent["crust_upper"]['E'])
            diff_V_dict["crust_lower"][0] = float(diffusion_continent["crust_upper"]['V'])
            diff_p_dict["crust_lower"][0] = float(diffusion_continent["crust_upper"]['p'])

            if fix_continent_rheology_with_phase_transition:
                # fix the parameters related to the phase transition

                assert(include_phase_transition)

                config_path = os.path.join(package_root, PT_config_file)
                assert(os.path.isfile(config_path)) 

                # read from the json file
                with open(config_path, 'r') as fin:
                    p_dict = json.load(fin)

                # configuration for phase transitions
                # the options for gabbro and sediments are copied from
                # the MORB composition
                p_depth_dict = p_dict["p_depth_dict"]
                p_width_dict = p_dict["p_width_dict"]
                p_temperature_dict = p_dict["p_temperature_dict"]
                p_slope_dict = p_dict["p_slope_dict"]
                p_density_dict = p_dict["p_density_dict"]

                p_depth_vp_dict = parse_composition_entry_with_phases(prm_dict["Material model"]["Visco Plastic"]["Phase transition depths"])
                p_width_vp_dict = parse_composition_entry_with_phases(prm_dict["Material model"]["Visco Plastic"]["Phase transition widths"])
                p_temperature_vp_dict = parse_composition_entry_with_phases(prm_dict["Material model"]["Visco Plastic"]["Phase transition temperatures"])
                p_slope_vp_dict = parse_composition_entry_with_phases(prm_dict["Material model"]["Visco Plastic"]["Phase transition Clapeyron slopes"])
                max_viscosity_dict = parse_composition_entry(prm_dict["Material model"]["Visco Plastic"]["Maximum viscosity"])
                min_viscosity_dict = parse_composition_entry(prm_dict["Material model"]["Visco Plastic"]["Minimum viscosity"])
                
                list_of_dict = [disl_A_dict, disl_n_dict, disl_E_dict, disl_V_dict,
                                diff_A_dict, diff_p_dict, diff_E_dict, diff_V_dict,
                                cohesion_dict, angle_friction_dict, max_viscosity_dict, min_viscosity_dict]

                for composition in ["crust_upper", "crust_lower"]:
                    p_depth_vp_dict[composition] = [p_depth_dict[composition][0], p_depth_dict[composition][1], p_depth_vp_dict[composition]]
                    p_width_vp_dict[composition] = [p_width_dict[composition][0], p_width_dict[composition][1], p_width_vp_dict[composition]]
                    p_temperature_vp_dict[composition] = [p_temperature_dict[composition][0], p_temperature_dict[composition][1], p_temperature_vp_dict[composition]]
                    p_slope_vp_dict[composition] = [p_slope_dict[composition][0], p_slope_dict[composition][1], p_slope_vp_dict[composition]]

                    for _dict in list_of_dict:
                        _dict[composition].insert(1, _dict[composition][0])
                        _dict[composition].insert(2, _dict[composition][-1])


                prm_dict["Material model"]["Visco Plastic"]["Phase transition depths"] = format_composition_entry(p_depth_vp_dict)
                prm_dict["Material model"]["Visco Plastic"]["Phase transition widths"] = format_composition_entry(p_width_vp_dict)
                prm_dict["Material model"]["Visco Plastic"]["Phase transition temperatures"] = format_composition_entry(p_temperature_vp_dict)
                prm_dict["Material model"]["Visco Plastic"]["Phase transition Clapeyron slopes"] = format_composition_entry(p_slope_vp_dict)
            
                prm_dict["Material model"]["Visco Plastic"]["Maximum viscosity"] = format_composition_entry(max_viscosity_dict)
                prm_dict["Material model"]["Visco Plastic"]["Minimum viscosity"] = format_composition_entry(min_viscosity_dict)

            # Write updated material properties back into prm_dict
            prm_dict["Material model"]["Visco Plastic"]["Densities"] = format_composition_entry(density_dict)
            prm_dict["Material model"]["Visco Plastic"]["Prefactors for dislocation creep"] = format_composition_entry(disl_A_dict)
            prm_dict["Material model"]["Visco Plastic"]["Stress exponents for dislocation creep"] = format_composition_entry(disl_n_dict)
            prm_dict["Material model"]["Visco Plastic"]["Activation energies for dislocation creep"] = format_composition_entry(disl_E_dict)
            prm_dict["Material model"]["Visco Plastic"]["Activation volumes for dislocation creep"] = format_composition_entry(disl_V_dict)
            prm_dict["Material model"]["Visco Plastic"]["Angles of internal friction"] = format_composition_entry(angle_friction_dict)
            prm_dict["Material model"]["Visco Plastic"]["Cohesions"] = format_composition_entry(cohesion_dict)
            prm_dict["Material model"]["Visco Plastic"]["Prefactors for diffusion creep"] = format_composition_entry(diff_A_dict)
            prm_dict["Material model"]["Visco Plastic"]["Activation energies for diffusion creep"] = format_composition_entry(diff_E_dict)
            prm_dict["Material model"]["Visco Plastic"]["Activation volumes for diffusion creep"] = format_composition_entry(diff_V_dict)
            prm_dict["Material model"]["Visco Plastic"]["Grain size exponents for diffusion creep"] = format_composition_entry(diff_p_dict)

            # Record continental rheology in structured dictionary for downstream usage
            rheology_continent_dict = {}
            for composition in ["crust_upper", "crust_lower"]:
                rheology_continent_dict[composition] = {"diffusion": None, "dislocation": None, "plastic": None}
                rheology_continent_dict[composition]["dislocation"] = \
                {
                    'A': disl_A_dict[composition][0],
                    'n': disl_n_dict[composition][0],
                    'E': disl_E_dict[composition][0],
                    'V': disl_V_dict[composition][0],
                    "m": 0.0
                }
                rheology_continent_dict[composition]["plastic"] = \
                {
                    "angle": angle_friction_dict[composition][0],
                    "cohesion": cohesion_dict[composition][0]
                }

            # Store rheology information in shared context
            context["continent_rheology"] = rheology_continent_dict

def get_continental_rheology(*,
                             fix_continent_rheology_prefactor=False,
                             upper_crust_water_wt_percent=0.15,
                             lower_crust_water_fugacity=1,
                             upper_crust_scaling_factor=1.0
                             ):
    """
    Return rheological parameters for continental upper and lower crust.

    Parameters
    ----------
    fix_continent_rheology_prefactor : bool, optional
        If True, use corrected dislocation-creep prefactors that are
        compatible with the flow-law formulation used in the model.
        If False, use the legacy prefactors that were previously adopted.
    
    upper_crust_water_wt_percent: float, optional
        water weight percent. The default value is 0.15 wt %. This value is used
        because the Gleason and Tullis 1995 reported value of 0.15 wt %.

    lower_crust_water_fugacity: float, optional
        lower mantle water fugacity value. The default value is 1 MPa. This value is used 
        because the Rybachi et al., 2006 uses water fugacity in their flow law.

    Returns
    -------
    diff_dict : dict
        Diffusion-creep flow-law parameters for each crustal layer.
        Diffusion creep is effectively disabled by assigning a very
        small prefactor (A = 1e-50).

    disl_dict : dict
        Dislocation-creep flow-law parameters for each crustal layer.

    plasticity_dict : dict
        Plastic yielding parameters shared by the continental crust.
    """

    # Initialize rheology dictionaries for the two continental layers.
    disl_dict = {}
    disl_dict["crust_upper"] = {}
    disl_dict["crust_lower"] = {}

    diff_dict = {}
    diff_dict["crust_upper"] = {}
    diff_dict["crust_lower"] = {}

    # Plasticity parameters (Mohr-Coulomb / Drucker-Prager style).
    plasticity_dict = {}
    plasticity_dict["friction_angle"] = 30.0  # degrees
    plasticity_dict["cohesion"] = 20e6        # Pa

    # ------------------------------------------------------------------
    # Upper crust: dislocation creep
    # ------------------------------------------------------------------
    # Two alternative prefactors are available:
    # - fixed/corrected prefactor
    # - legacy prefactor used in earlier model setups
    if fix_continent_rheology_prefactor:
        disl_dict["crust_upper"]["A"] = 8.57e-28
    else:
        disl_dict["crust_upper"]["A"] = 1.37e-26

    # Apply the scaling factor:
    # a value smaller than 1.0 will make the rheology weaker
    disl_dict["crust_upper"]["A"] /= upper_crust_scaling_factor

    disl_dict["crust_upper"]["n"] = 4.0       # stress exponent
    disl_dict["crust_upper"]["E"] = 223.e3    # activation energy (J/mol)
    disl_dict["crust_upper"]["V"] = 0.0       # activation volume (m^3/mol)

    # ------------------------------------------------------------------
    # Upper crust: diffusion creep
    # ------------------------------------------------------------------
    # Diffusion creep is disabled by using an extremely small prefactor.
    diff_dict["crust_upper"]["A"] = 1e-50
    diff_dict["crust_upper"]["E"] = 0.0
    diff_dict["crust_upper"]["V"] = 0.0
    diff_dict["crust_upper"]["p"] = 0.0       # grain-size exponent

    # ------------------------------------------------------------------
    # Lower crust: dislocation creep
    # ------------------------------------------------------------------
    # Lower crust is weaker than the upper crust and follows a different
    # flow law with n = 3 and a higher activation energy.
    if fix_continent_rheology_prefactor:
        disl_dict["crust_lower"]["A"] = 7.13e-18
    else:
        disl_dict["crust_lower"]["A"] = 5.71e-23

    disl_dict["crust_lower"]["n"] = 3.0
    disl_dict["crust_lower"]["E"] = 345.e3    # J/mol
    disl_dict["crust_lower"]["V"] = 0.0       # m^3/mol

    # ------------------------------------------------------------------
    # Lower crust: diffusion creep
    # ------------------------------------------------------------------
    # Diffusion creep is disabled for consistency with the adopted
    # continental rheology formulation.
    diff_dict["crust_lower"]["A"] = 1e-50
    diff_dict["crust_lower"]["E"] = 0.0
    diff_dict["crust_lower"]["V"] = 0.0
    diff_dict["crust_lower"]["p"] = 0.0

    return diff_dict, disl_dict, plasticity_dict


def parse_contiental_extension_density(prm_path):
    """
    Parse density values from the continental extension reference parameter file.

    This helper function reads an ASPECT parameter file associated with the
    continental extension cookbook and extracts density values defined in the
    Visco Plastic material model section. The densities are returned as a
    composition-indexed dictionary consistent with the internal parsing
    convention used elsewhere in the framework.

    Parameters
    ----------
    prm_path : pathlib.Path
        Path to the ASPECT parameter (.prm) file containing the reference
        continental extension setup. The file must exist.

    Returns
    -------
    dict
        Dictionary mapping composition names to their corresponding density
        values as parsed from the parameter file.
    """
    
    # Read the prm file from the original continental extension cookbook
    # Ensure the provided parameter file exists before parsing
    assert prm_path.exists(), f"Test file not found: {prm_path}"

    # Parse the parameter file into a nested dictionary structure
    with open(prm_path, "r") as fin:
        params_dict = parse_parameters_to_dict(fin)

    # Extract and parse the density entries from the Visco Plastic material model
    density_dict = parse_composition_entry(params_dict["Material model"]["Visco Plastic"]["Densities"])

    return density_dict


def parse_contiental_extension_rheology(prm_path):
    
    # Read the prm file from the original continental extension cookbook
    # Run parser
    assert prm_path.exists(), f"Test file not found: {prm_path}"

    with open(prm_path, "r") as fin:
        params_dict = parse_parameters_to_dict(fin)

    # Parse the compositions
    compositional_field_names = parse_entry_as_list(params_dict["Compositional fields"]["Names of fields"])
    compositional_field_types = parse_entry_as_list(params_dict["Compositional fields"]["Types of fields"])

    chemical_composition_list = []
    for i, type in enumerate(compositional_field_types):
        if type == "chemical composition":
            chemical_composition_list.append(compositional_field_names[i])

    # Parse the rheological parameters
    material_dict = params_dict["Material model"]["Visco Plastic"]

    disl_A_dict = parse_composition_entry(material_dict["Prefactors for dislocation creep"])
    disl_n_dict = parse_composition_entry(material_dict["Stress exponents for dislocation creep"])
    disl_E_dict = parse_composition_entry(material_dict["Activation energies for dislocation creep"])
    disl_V_dict = parse_composition_entry(material_dict["Activation volumes for dislocation creep"])

    dislocation_aspect = {}
    for composition in chemical_composition_list:
        dislocation_aspect_comp = {
            'A': float(disl_A_dict[composition]), 
            'd': float(material_dict.get("Grain size", 1e-3)), 
            'n': float(disl_n_dict[composition]), 
            'm': 0.0, 
            'E': float(disl_E_dict[composition]), 
            'V': float(disl_V_dict[composition])
        }
        dislocation_aspect[composition] = dislocation_aspect_comp
    
    friction_angle = float(material_dict["Angles of internal friction"])
    cohesion = float(material_dict["Cohesions"])

    return dislocation_aspect, friction_angle, cohesion 

def parse_fastscape_configuration(prm_path):

    # Read the prm file from the original continental extension cookbook
    # Run parser
    assert prm_path.exists(), f"Test file not found: {prm_path}"

    with open(prm_path, "r") as fin:
        params_dict = parse_parameters_to_dict(fin)

        return deepcopy(params_dict["Mesh deformation"]["Fastscape"])


class CornerRule(Rule):
    """
    This rule customizes model corner configuration

    Required configuration parameters:

    Provided configuration parameters:

    """
    requires = ["customize_corner", "customize_corner_width", "customize_corner_depth", "customize_corner_viscosity",
                "customize_corner_temperature", "customize_corner_temperature_width", "customize_corner_temperature_depth",
                "customize_ridge", "chapman_model_surface_heatflux",
                "customize_corner_temperature_fix", "customize_corner_temperature_fix_width", "customize_corner_temperature_fix_depth",
                "customize_corner_composition", "customize_corner_composition_width", "customize_corner_composition_depth",
                "customize_ridge_taper_length",
                "continent_taper_sediment_thickness", "continent_taper_upper_crust_thickness", "continent_taper_lower_crust_thickness",
                "include_boundary_flow", "customize_corner_viscosity_as_minimum"]
    
    defaults = {"customize_corner": False, 
                "customize_corner_width": 600e3, 
                "customize_corner_depth": 100e3,
                "customize_corner_viscosity": -1.0,
                "customize_corner_temperature": False,
                "customize_corner_temperature_width": 600e3,
                "customize_corner_temperature_depth": 100e3,
                "customize_ridge": False,
                "chapman_model_surface_heatflux": 0.055,
                "customize_corner_temperature_fix": False,
                "customize_corner_temperature_fix_width": 0.0,
                "customize_corner_temperature_fix_depth": 0.0,
                "customize_corner_composition": False,
                "customize_corner_composition_width": 600e3,
                "customize_corner_composition_depth": 100e3,
                "customize_ridge_taper_length": 0.0,
                "continent_taper_sediment_thickness": 4e3,
                "continent_taper_upper_crust_thickness": 3.5e3,
                "continent_taper_lower_crust_thickness": 3.5e3,
                "include_boundary_flow": False,
                "customize_corner_viscosity_as_minimum": False
                }

    requires_comments = {"customize_corner": "Allow user to customize corner property from prescribed conditions",
                         "customize_corner_width": "Width of the corner region",
                         "customize_corner_depth": "Depth of the corner region",
                         "customize_corner_viscosity": "Viscosity of the corner region. If a positive value is given, \
viscosity is being prescribed in the region",
                         "customize_corner_temperature": "Whether to customize the corner temperature",
                         "customize_corner_temperature_width": "Width of the prescribed corner temperature region",
                         "customize_corner_temperature_depth": "Depth of the prescribed corner temperature region",
                         "customize_corner_composition": "Whether to customize the corner composition to the initial composition",
                         "customize_corner_composition_width": "Width of the prescribed corner composition region",
                         "customize_corner_composition_depth": "Depth of the prescribed corner composition region",
                         "customize_ridge_taper_length": "Create tapering near the ridge region from the subduction continents.",
                         "continent_taper_sediment_thickness": "This value is reused to prescribe the tapered sediment thickness if that applies.",
                        "continent_taper_upper_crust_thickness": "This value is reused to prescribe tapered upper crust thickness if that applies",
                        "continent_taper_lower_crust_thickness": "This value is reused to prescribe tapered lower crust thickness if that applies",
                        "include_boundary_flow": "Whether Fastscape prescribes incoming sediment at the boundaries. Background remapping counts the sediment field added by Fastscape independently of this option.",
                         "customize_corner_viscosity_as_minimum": "Whether to treat the value the corner viscosity function as the minimum viscosity"
                        }
    
    provides = []

    def apply(self, config, prm_dict, wb_dict, context):

        # Read variables from the configuration
        customize_corner = config["customize_corner"]
        customize_corner_width = config["customize_corner_width"]
        customize_corner_depth = config["customize_corner_depth"]
        customize_corner_viscosity = config["customize_corner_viscosity"]
        customize_corner_temperature = config["customize_corner_temperature"]
        customize_corner_temperature_width = config["customize_corner_temperature_width"]
        customize_corner_temperature_depth = config["customize_corner_temperature_depth"]
        customize_ridge = config["customize_ridge"]
        chapman_model_surface_heatflux = config["chapman_model_surface_heatflux"]
        customize_corner_temperature_fix = config["customize_corner_temperature_fix"]
        customize_corner_temperature_fix_width = config["customize_corner_temperature_fix_width"]
        customize_corner_temperature_fix_depth = config["customize_corner_temperature_fix_depth"]
        customize_corner_composition = config["customize_corner_composition"]
        customize_corner_composition_width = config["customize_corner_composition_width"]
        customize_corner_composition_depth = config["customize_corner_composition_depth"]
        customize_ridge_taper_length = config["customize_ridge_taper_length"]
        continent_taper_sediment_thickness = config["continent_taper_sediment_thickness"]
        continent_taper_upper_crust_thickness = config["continent_taper_upper_crust_thickness"]
        continent_taper_lower_crust_thickness = config["continent_taper_lower_crust_thickness"]
        include_boundary_flow = config["include_boundary_flow"]
        customize_corner_viscosity_as_minimum = config["customize_corner_viscosity_as_minimum"]

        # Read variables from the context
        domain_length = context["domain_length"]
        domain_depth = context["domain_depth"]

        if customize_corner:
            
            # customize viscosity
            if customize_corner_viscosity > 0.0:
                # todo_visc
                if customize_ridge and (not customize_corner_viscosity_as_minimum):
                    raise RuleInternalError("Base on tests, customize_corner_viscosity and customize_ridge don't work together, except " +\
                                            "when the viscosity is treated as minimum")

                prm_dict["Material model"]["Visco Plastic"]["Reset viscosity"] = "true"

                if customize_corner_viscosity_as_minimum:
                    prm_dict["Material model"]["Visco Plastic"]["Reset viscosity as minimum"] = "true"

                viscosity_function = {
                    "Coordinate system": "cartesian",
                    "Variable names": "x, y",
                    "Function constants": "cwidth = %de3, cdepth = %de3, cvisc = %.2e, ymax = %de3, xmax = %de3" % \
                        (customize_corner_width/1e3, customize_corner_depth/1e3, customize_corner_viscosity, domain_depth/1e3, domain_length/1e3),
                    "Function expression": "(((y > ymax - cdepth) && ((x < cwidth)||(x > xmax - cwidth)))? cvisc: -1.0)"
                }

                prm_dict["Material model"]["Visco Plastic"]["Reset viscosity function"] = viscosity_function

            # customize temperature from prescribed conditions
            if customize_corner_temperature:

                indicator_function = {
                    "Variable names": "x, y",
                    "Function constants": "cwidth = %de3, cdepth = %de3, ymax = %de3, xmax = %de3" % \
                        (customize_corner_temperature_width/1e3, customize_corner_temperature_depth/1e3,
                         domain_depth/1e3, domain_length/1e3),
                    "Function expression": "(((y > ymax - cdepth) && ((x < cwidth)||(x > xmax - cwidth)))? 1.0: 0.0)"
                }

                model_name = "initial temperature"
                section_name = "Initial temperature"

                try:
                    prescribed_solution = prm_dict["Prescribed solution"]
                except KeyError:
                    # todo_rebase
                    prm_dict["Prescribed solution"] = {
                        "List of model names": model_name,
                        section_name:{
                            "Indicator function": indicator_function
                        }
                    }
                else:
                    foo_list = parse_entry_as_list(prescribed_solution["List of model names"])
                    if model_name not in foo_list:
                        prescribed_solution["List of model names"] += ", %s" % model_name

                    prescribed_solution[section_name] = {
                            "Indicator function": indicator_function
                    }

            # todo_corner
            if customize_corner_composition:

                indicator_function = {
                    "Variable names": "x, y",
                    "Function constants": "cwidth = %de3, cdepth = %de3, ymax = %de3, xmax = %de3" % \
                        (customize_corner_composition_width/1e3, customize_corner_composition_depth/1e3,
                         domain_depth/1e3, domain_length/1e3),
                    "Function expression": "(((y > ymax - cdepth) && ((x < cwidth)||(x > xmax - cwidth)))? 1.0: 0.0)"
                }

                model_name = "initial composition"
                section_name = "Initial composition"
                    
                try:
                    prescribed_solution = prm_dict["Prescribed solution"]
                except KeyError:
                    # todo_rebase
                    prm_dict["Prescribed solution"] = {
                        "List of model names": model_name,
                        section_name:{
                            "Indicator function": indicator_function
                        }
                    }
                else:
                    foo_list = parse_entry_as_list(prescribed_solution["List of model names"])
                    if model_name not in foo_list:
                        prescribed_solution["List of model names"] += ", %s" % model_name

                    prescribed_solution[section_name] = {
                            "Indicator function": indicator_function
                    }

            # todo_fix
            # further fix temperature in the solution
            # the first option tells the simulator to take value from the material model outputs
            # the second option tells the material model to generate these additional outputs
            # the third option tells the material model to take value from the initial temperature
            if customize_corner_temperature_fix:

                prm_dict["Temperature field"]["Interpolate temperature from material model"] = "true"

                prm_dict["Material model"]["Visco Plastic"]["Prescribe temperature value"] = "true"

                prm_dict["Material model"]["Visco Plastic"]["Prescribe temperature value from initial temperature"] = "true"

                
                indicator_function = {
                    "Variable names": "x, y",
                    "Function constants": "cwidth = %de3, cdepth = %de3, ymax = %de3, xmax = %de3" % \
                        ((customize_corner_temperature_width+customize_corner_temperature_fix_width)/1e3,
                         (customize_corner_temperature_depth+customize_corner_temperature_fix_depth)/1e3,
                         domain_depth/1e3, domain_length/1e3),
                    "Function expression": "(((y > ymax - cdepth) && ((x < cwidth)||(x > xmax - cwidth)))? 1.0: 0.0)"
                }
                
                prm_dict["Material model"]["Visco Plastic"]["Prescribe temperature value function"] = indicator_function

            # todo_corner
            if customize_ridge:
                
                ridge_plate_max_depth = 300e3 # maximum depth of the ridge feature
                
                plate_age = None # age of the ridge at the end
                if np.isclose(chapman_model_surface_heatflux, 0.055, rtol=1e-6):
                    plate_age = 75e6 # yr, note this is not an exact match of the continent
                else:
                    raise NotImplementedError("This surface heatflux value is not yet handled by %s" % func_name())
                

                # subducting side
                idx_c_feature, sb_continent_feature = find_WB_feature_by_name(wb_dict, "Subducting Continent")
                idx_o_feature, sb_ocean_feature = find_WB_feature_by_name(wb_dict, "Subducting Plate")
                sb_ridge_feature = deepcopy(sb_ocean_feature)

                # fix the subducting plate
                sb_continent_feature["coordinates"][0][0] = customize_corner_width
                sb_continent_feature["coordinates"][1][0] = customize_corner_width

                # fix the subducting ridge

                sb_ridge_feature["name"] = "Subducting ridge"
                sb_ridge_feature["max depth"] = ridge_plate_max_depth

                sb_ridge_feature["coordinates"] = [
                    [   
                        0.0,
                        -100000.0
                    ],
                    [
                        0.0,
                        100000.0
                    ],
                    [
                        customize_corner_width - customize_ridge_taper_length,
                        100000.0
                    ],
                    [
                        customize_corner_width - customize_ridge_taper_length,
                        -100000.0
                    ]]
                
                spreading_velocity = (customize_corner_width - customize_ridge_taper_length) / plate_age  # m/yr
                temperature_model =  {
                    "model": "plate model",
                    "min depth": -10000.0,
                    "max depth": ridge_plate_max_depth,
                    "spreading velocity": spreading_velocity,
                    "ridge coordinates": [[[
                            0,
                            -100000
                        ],
                        [
                            0,
                            100000
                        ]]]
                }
                
                sb_ridge_feature["temperature models"] = [temperature_model]
            
                wb_dict["features"].insert(idx_c_feature, sb_ridge_feature)

                # taper between the ridge and the subducting continents
                # similar to how we taper the continental margin
                if customize_ridge_taper_length > 0.0:
                    compositional_field_names = parse_entry_as_list(prm_dict["Compositional fields"]["Names of fields"])
                    index_sediment = compositional_field_names.index("sediment")
            
                    _, feature = find_WB_feature_by_name(wb_dict, "Subducting Continent")
                    idx_ridge_feature, _ = find_WB_feature_by_name(wb_dict, "Subducting ridge")
                    new_feature = deepcopy(feature)

                    new_feature["name"] = "Subducting ridge margin"

                    new_feature["coordinates"] = [
                        [
                            customize_corner_width - customize_ridge_taper_length,
                            -100000.0
                        ],
                        [
                            customize_corner_width - customize_ridge_taper_length,
                            100000.0
                        ],
                        [
                            customize_corner_width,
                            100000.0
                        ],
                        [
                            customize_corner_width,
                            -100000.0
                        ]
                    ]

                    compo_dict_0, compo_dict_1 = new_feature["composition models"][0], new_feature["composition models"][1]
                    max_depth_0, max_depth_1 = compo_dict_0["max depth"], compo_dict_1["max depth"]

                    taper_line = [[customize_corner_width,-100000.0],[customize_corner_width,100000.0]]

                    depth_entry_s = [[continent_taper_sediment_thickness],\
                    [0.0, taper_line]]
                    depth_entry_0 = [[continent_taper_upper_crust_thickness+continent_taper_sediment_thickness],\
                    [max_depth_0, taper_line]]
                    depth_entry_1 = [[continent_taper_upper_crust_thickness+continent_taper_lower_crust_thickness+continent_taper_sediment_thickness],\
                    [max_depth_1, taper_line]]
                    
                    compo_dict_0["min depth"] = deepcopy(depth_entry_s)
                    compo_dict_0["max depth"] = deepcopy(depth_entry_0)
                    compo_dict_1["min depth"] = deepcopy(depth_entry_0)
                    compo_dict_1["max depth"] = deepcopy(depth_entry_1)

                    compo_dict_s = deepcopy(compo_dict_0)
                    compo_dict_s.pop("min depth")
                    compo_dict_s["max depth"] = deepcopy(depth_entry_s)
                    compo_dict_s["compositions"] = [index_sediment]
                    new_feature["composition models"].insert(0, compo_dict_s)
                    
                    wb_dict["features"].insert(idx_ridge_feature+1, new_feature)
                
                # overriding side
                idx_c_feature, ov_continent_feature = find_WB_feature_by_name(wb_dict, "Overriding Plate")
                ov_ridge_feature = deepcopy(sb_ocean_feature)

                # fix the overidding plate
                ov_continent_feature["coordinates"][2][0] = context["domain_length"] - customize_corner_width
                ov_continent_feature["coordinates"][3][0] = context["domain_length"] - customize_corner_width

                # fix the overidding ridge
                ov_ridge_feature["name"] = "Overriding ridge"
                ov_ridge_feature["max depth"] = ridge_plate_max_depth

                ov_ridge_feature["coordinates"] = [
                    [   
                        context["domain_length"] - customize_corner_width + customize_ridge_taper_length,
                        -100000.0
                    ],
                    [
                        context["domain_length"] - customize_corner_width + customize_ridge_taper_length,
                        100000.0
                    ],
                    [
                        context["domain_length"],
                        100000.0
                    ],
                    [
                        context["domain_length"],
                        -100000.0
                    ]]
                
                spreading_velocity = (customize_corner_width - customize_ridge_taper_length) / plate_age  # m/yr
                temperature_model =  {
                    "model": "plate model",
                    "min depth": -10000.0,
                    "max depth": ridge_plate_max_depth,
                    "spreading velocity": spreading_velocity,
                    "ridge coordinates": [[[
                            context["domain_length"],
                            -100000
                        ],
                        [
                            context["domain_length"],
                            100000
                        ]]]
                }
                
                ov_ridge_feature["temperature models"] = [temperature_model]
            
                wb_dict["features"].insert(idx_c_feature, ov_ridge_feature)

                # taper between the ridge and the subducting continents
                # similar to how we taper the continental margin
                if customize_ridge_taper_length > 0.0:
                    compositional_field_names = parse_entry_as_list(prm_dict["Compositional fields"]["Names of fields"])
                    index_sediment = compositional_field_names.index("sediment")
            
                    _, feature = find_WB_feature_by_name(wb_dict, "Subducting Continent")
                    idx_ridge_feature, _ = find_WB_feature_by_name(wb_dict, "Overriding ridge")
                    new_feature = deepcopy(feature)

                    new_feature["name"] = "Overriding ridge margin"

                    new_feature["coordinates"] = [
                        [
                            context["domain_length"] - customize_corner_width,
                            -100000.0
                        ],
                        [
                            context["domain_length"] - customize_corner_width,
                            100000.0
                        ],
                        [
                            context["domain_length"] - customize_corner_width + customize_ridge_taper_length,
                            100000.0
                        ],
                        [
                            context["domain_length"] - customize_corner_width + customize_ridge_taper_length,
                            -100000.0
                        ]
                    ]

                    compo_dict_0, compo_dict_1 = new_feature["composition models"][0], new_feature["composition models"][1]
                    max_depth_0, max_depth_1 = compo_dict_0["max depth"], compo_dict_1["max depth"]

                    taper_line = [[context["domain_length"] - customize_corner_width,-100000.0],
                                  [context["domain_length"] - customize_corner_width,100000.0]]

                    depth_entry_s = [[continent_taper_sediment_thickness],\
                    [0.0, taper_line]]
                    depth_entry_0 = [[continent_taper_upper_crust_thickness+continent_taper_sediment_thickness],\
                    [max_depth_0, taper_line]]
                    depth_entry_1 = [[continent_taper_upper_crust_thickness+continent_taper_lower_crust_thickness+continent_taper_sediment_thickness],\
                    [max_depth_1, taper_line]]
                    
                    compo_dict_0["min depth"] = deepcopy(depth_entry_s)
                    compo_dict_0["max depth"] = deepcopy(depth_entry_0)
                    compo_dict_1["min depth"] = deepcopy(depth_entry_0)
                    compo_dict_1["max depth"] = deepcopy(depth_entry_1)

                    compo_dict_s = deepcopy(compo_dict_0)
                    compo_dict_s.pop("min depth")
                    compo_dict_s["max depth"] = deepcopy(depth_entry_s)
                    compo_dict_s["compositions"] = [index_sediment]
                    new_feature["composition models"].insert(0, compo_dict_s)
                    
                    wb_dict["features"].insert(idx_ridge_feature+1, new_feature)

                # todo_ridge
                # insert a composition remapping section
                # First, get the slab compositions, their depth
                # and indices in the compositons
                # Then use the functions in the "Initial composition" to assign
                # remapping from background composition to ocean lithosphere compositions
                slab_layer_compositions = context["slab_layer_compositions"]
                slab_layer_depths = context["slab_layer_depths"]
                names_of_fields = parse_entry_as_list(prm_dict["Compositional fields"]["Names of fields"])
                slab_composition_indices = [names_of_fields.index(composition) for composition in slab_layer_compositions]


                foo_expression = """
\t\t\t(y > ymax - Dharz)?\\
\t((y > ymax - Dgabbro)?\\
\t((y > ymax - Dmorb)?\\ 
\t((y > ymax - Dse)? %d: %d):\\
            \t\t\t%d):\\
        \t\t\t%d):\\
    \t\t\t-1\
"""% (slab_composition_indices[0], slab_composition_indices[1], slab_composition_indices[2], slab_composition_indices[3])
                
                background_idx = len(names_of_fields) + int(
                    config.get("include_fastscape", False)
                    and config.get("add_erosion_sediment", False)
                    and "sediment1" not in names_of_fields)
                
                prm_dict["Particles"]["Initial composition"] = {
                    "Selected compositional fields": "all",
                    "Remap composition": "true",
                    "From composition function": {
                        "Variable names": "x, y",
                        "Function constants": "ymax = %de3, Dharz = %.1fe3, xleft = %ge3, xright = %ge3" % \
                            (domain_depth/1e3, slab_layer_depths[4]/1e3,
                             customize_corner_width/1e3, (domain_length-customize_corner_width)/1e3),
                        "Function expression": "((y > ymax - Dharz) && ((x < xleft) || (x > xright)))? %d: -1" % (background_idx)
                    },
                    "To composition function": {
                        "Variable names": "x, y",
                        "Function constants": "ymax = %de3, Dse = %.1fe3, Dmorb= %.1fe3, Dgabbro = %.1fe3, Dharz = %.1fe3" % \
                            (context["domain_depth"]/1e3, slab_layer_depths[1]/1e3, slab_layer_depths[2]/1e3,\
                             slab_layer_depths[3]/1e3, slab_layer_depths[4]/1e3),
                        "Function expression": foo_expression 
                    }
                }

            # Modify the composition boundary condition
            # Here we assume that both cofntinents start from / end at the side boundary
            prm_dict["Boundary composition model"] = {
                "List of model names": "initial composition"
                }

            context["customize_corner_width"] = customize_corner_width
            context["customize_ridge_taper_length"] = customize_ridge_taper_length
            

class PhaseTransitionRule(Rule):
    """
    This rule customizes model phase transitions

    Required configuration parameters:

    Provided configuration parameters:

    """
    requires = ["include_phase_transition", "PT_config_file", "sediments_use_upper_crust_PT"]
    
    defaults = {"include_phase_transition": False,
                "sediments_use_upper_crust_PT": False,
                "PT_config_file": "hamageolib/research/haoyuan_collision0/files/HeFESTo/phases_fit_04242026.json"}

    requires_comments = {"sediments_use_upper_crust_PT":
                         "Use crust_upper phase transitions and thermodynamics for sediment and sediment1 in Multicomponent compressible; leave Visco Plastic unchanged."}
    
    provides = []

    def apply(self, config, prm_dict, wb_dict, context):

        include_phase_transition = config["include_phase_transition"]
        use_upper_crust = config["sediments_use_upper_crust_PT"]
        my_assert(isinstance(use_upper_crust, bool), ValueError,
                  "sediments_use_upper_crust_PT must be a boolean")
        my_assert(not use_upper_crust or include_phase_transition, ValueError,
                  "sediments_use_upper_crust_PT requires include_phase_transition")
        PT_config_file = config["PT_config_file"]
        config_path = os.path.join(package_root, PT_config_file)

        assert(os.path.isfile(config_path)) 

        # read from the json file
        with open(config_path, 'r') as fin:
            p_dict = json.load(fin)

        # configuration for linear compressibility
        beta_ref = p_dict["beta_ref"]
        Kp = p_dict["Kp"]  # the pressure derivative of the bulk modulus
        alpha_ref = p_dict["alpha_ref"]
        T_ref = p_dict["T_ref"] # same as the reference temperature values
        cp_ref = p_dict["cp_ref"]

        # configuration for phase transitions
        # Gabbro follows MORB; sediments optionally follow crust_upper.
        p_depth_dict = p_dict["p_depth_dict"]
        
        p_width_dict = p_dict["p_width_dict"]
        
        p_temperature_dict = p_dict["p_temperature_dict"]
        
        p_slope_dict = p_dict["p_slope_dict"]

        p_density_dict = p_dict["p_density_dict"]

        list_of_dict = [p_depth_dict, p_width_dict, p_temperature_dict, p_slope_dict, p_density_dict]
        if type(beta_ref) == dict:
            list_of_dict += [T_ref, alpha_ref, beta_ref, cp_ref, Kp]
        names = parse_entry_as_list(prm_dict.get("Compositional fields", {}).get("Names of fields", ""))
        for foo_dict in list_of_dict:
            foo_dict["gabbro"] = foo_dict["MORB"]
            foo_dict["sediment"] = deepcopy(foo_dict["crust_upper" if use_upper_crust else "MORB"])
            # FastScapeRule later duplicates sediment when creating sediment1.
            # Also handle templates that already contain the erosion composition.
            if use_upper_crust and "sediment1" in names:
                foo_dict["sediment1"] = deepcopy(foo_dict["crust_upper"])

        if include_phase_transition:

            # use the Multicomponent compressible to set density change
            material_dict_PT = prm_dict["Material model"]["Multicomponent compressible"]
            material_dict_PT["Enable phase transitions"] = "true"
            density_entry = "Reference densities"

            material_dict_PT["Phase transition depths"] = \
                format_composition_entry(p_depth_dict)
            
            material_dict_PT["Phase transition widths"] = \
                format_composition_entry(p_width_dict)
            
            material_dict_PT["Phase transition temperatures"] = \
                format_composition_entry(p_temperature_dict)
            
            material_dict_PT["Phase transition Clapeyron slopes"] = \
                format_composition_entry(p_slope_dict)
            
            material_dict_PT[density_entry] = \
                format_composition_entry(p_density_dict)
            
            # set linear compressibility
            # These values could be either a float for all phases or a dict that specifies the option
            # for each phase.
            if type(beta_ref) == dict:
                material_dict_PT["Reference temperatures"] = format_composition_entry(T_ref)
                material_dict_PT["Reference thermal expansivities"] = format_composition_entry(alpha_ref)
                material_dict_PT["Reference isothermal compressibilities"] = format_composition_entry(beta_ref)
                material_dict_PT["Isochoric specific heats"] = format_composition_entry(cp_ref)
                material_dict_PT["Isothermal bulk modulus pressure derivatives"] = format_composition_entry(Kp)
            elif type(beta_ref) == float:
                material_dict_PT["Reference temperatures"] = str(T_ref)
                material_dict_PT["Reference thermal expansivities"] = str(alpha_ref)
                material_dict_PT["Reference isothermal compressibilities"] = str(beta_ref)
                material_dict_PT["Isochoric specific heats"] = str(cp_ref)
                material_dict_PT["Isothermal bulk modulus pressure derivatives"] = str(Kp)
            else:
                raise ValueError("Wrong type of value of beta_ref.")

            # set composite material model
            for _name in ["Density", "Thermal expansion coefficient", "Specific heat",\
                        "Thermal conductivity", "Compressibility", "Entropy derivative pressure",\
                         "Entropy derivative temperature"]:
                prm_dict["Material model"]["Compositing"][_name] = "multicomponent compressible"

class StrainWeakeningRule(Rule):
    """
    This rule customizes strain weakening mechanisms

    Required configuration parameters:

    Provided configuration parameters:

    """
    requires = ["include_strain_weakening", "strain_weakening_start_interval", "strain_weakening_end_interval", "strain_weakening_factor", "weak_layer_compositions"]
    
    defaults = {"include_strain_weakening": False, 
                "strain_weakening_start_interval": 0.5, 
                "strain_weakening_end_interval": 1.5,
                "strain_weakening_factor": 0.25,
                "weak_layer_compositions": ["MORB", "sediment"]}

    requires_comments = {}
    
    provides = []

    def apply(self, config, prm_dict, wb_dict, context):

        include_strain_weakening = config["include_strain_weakening"]
        strain_weakening_start_interval = config["strain_weakening_start_interval"]
        strain_weakening_end_interval = config["strain_weakening_end_interval"]
        strain_weakening_factor = config["strain_weakening_factor"]
        weak_layer_compositions = config["weak_layer_compositions"]

        if include_strain_weakening:
            # Composition settings
            number_of_compositional_fields = int(prm_dict["Compositional fields"]["Number of fields"])
            names_of_fields = parse_entry_as_list(prm_dict["Compositional fields"]["Names of fields"])
            try:
                compositional_field_types = parse_entry_as_list(prm_dict["Compositional fields"]["Types of fields"])
            except KeyError:
                compositional_field_types = ["chemical composition" for i in range(number_of_compositional_fields)]
            compositional_field_methods = parse_entry_as_list(prm_dict["Compositional fields"]["Compositional field methods"])
            mapped_particle_properties = parse_entry_as_list(prm_dict["Compositional fields"]["Mapped particle properties"])

            number_of_compositional_fields += 2
            names_of_fields += ["noninitial_plastic_strain", "plastic_strain"]
            compositional_field_types += ["strain", "strain"]
            compositional_field_methods += ["particles", "particles"]
            mapped_particle_properties += ["noninitial_plastic_strain: noninitial_plastic_strain", "plastic_strain: plastic_strain"]


            prm_dict["Compositional fields"]["Number of fields"] = str(number_of_compositional_fields)
            prm_dict["Compositional fields"]["Names of fields"] = format_list_as_entry(names_of_fields)
            prm_dict["Compositional fields"]["Types of fields"] = format_list_as_entry(compositional_field_types)
            prm_dict["Compositional fields"]["Compositional field methods"] = format_list_as_entry(compositional_field_methods)
            prm_dict["Compositional fields"]["Mapped particle properties"] = format_list_as_entry(mapped_particle_properties)

            # Initial composition settings
            prm_dict["Initial composition model"]["List of model names"] += ", function"
            prm_dict["Initial composition model"]["List of model operators"] = "add"
            initial_plastic_strain_expr = "0"
            prm_dict["Initial composition model"]["Function"] = {
                "Variable names": "x,y",
                "Function expression": (number_of_compositional_fields-2) * "0; " + "0; " + initial_plastic_strain_expr
            }

            # Particle settings
            prm_dict["Particles"]["List of particle properties"] += ", viscoplastic strain invariants"

            # modify the material model
            material_model = prm_dict["Material model"]["Visco Plastic"]

            material_model["Strain weakening mechanism"] = "plastic weakening with plastic strain only"


            # list of entries, note the need to include the "background"
            start_inverval_list = ["%.2f" % strain_weakening_start_interval for i in range(number_of_compositional_fields+1)]
            end_inverval_list = ["%.2f" % strain_weakening_end_interval for i in range(number_of_compositional_fields+1)]
            weakening_factor_list = ["%.2f" % strain_weakening_factor for i in range(number_of_compositional_fields+1)]

            # exclude the weak layer compositions
            for composition in weak_layer_compositions:
                i = names_of_fields.index(composition) + 1 # need to include the background
                weakening_factor_list[i] = "1.00"

            # format options as entry into the prm file
            material_model["Start plasticity strain weakening intervals"] = format_list_as_entry(start_inverval_list)
            material_model["End plasticity strain weakening intervals"] = format_list_as_entry(end_inverval_list)
            material_model["Cohesion strain weakening factors"] = format_list_as_entry(weakening_factor_list)
            material_model["Friction strain weakening factors"] = format_list_as_entry(weakening_factor_list)


def _sediment_upper_crust_prefactor_entries(material):
    """Build creep-entry replacements without changing other sediment phases.

    Sediments and crust have different phase layouts. Copy only phase zero
    of each existing sediment composition, retaining its deeper prefactors.
    """
    entries = ("Prefactors for dislocation creep", "Prefactors for diffusion creep")
    parsed = {key: parse_composition_entry(material[key]) for key in entries}
    for key, values in parsed.items():
        my_assert("crust_upper" in values, ValueError,
                  f"Sediment prefactor copying requires crust_upper in {key}")
    targets = {name for values in parsed.values() for name in ("sediment", "sediment1") if name in values}
    updates = {}
    for key, values in parsed.items():
        source = values["crust_upper"]
        source = source[0] if isinstance(source, list) else source
        for name in targets:
            my_assert(name in values, ValueError,
                      f"Sediment prefactor copying requires {name} in {key}")
            if isinstance(values[name], list):
                values[name][0] = source
            else:
                values[name] = source
        updates[key] = format_composition_entry(values)
    return updates


class SedimentCreepPrefactorsRule(Rule):
    """Copy sediment creep prefactors after first-stage rheology and sediment creation.

    Register after ContinentRule, WeakLayerRule, and FastScapeRule so copying
    uses the final upper-crust values and includes erosion sediment when present.
    """
    requires = ["sediments_use_upper_crust_prefactors"]
    defaults = {"sediments_use_upper_crust_prefactors": False}
    requires_comments = {"sediments_use_upper_crust_prefactors":
                         "Copy upper-crust phase-zero dislocation and diffusion creep prefactors to sediment and sediment1 after all first-stage rheology adjustments. Preserve deeper phases and other parameters."}

    def apply(self, config, prm_dict, wb_dict, context):
        enabled = config["sediments_use_upper_crust_prefactors"]
        my_assert(isinstance(enabled, bool), ValueError,
                  "sediments_use_upper_crust_prefactors must be a boolean")
        if enabled:
            material = prm_dict["Material model"]["Visco Plastic"]
            material.update(_sediment_upper_crust_prefactor_entries(material))


class TwoStageRule(Rule):
    """
    Configure second-stage velocities, output_1, and the restart target time.

    Select exactly one time mode: search for convergence after an earliest
    time, or start directly at a requested time with prescribed plate speeds.

    Required configuration parameters:

    Provided configuration parameters:

    """

    requires = ["two_stage_base_case", "second_stage_convergence", "second_stage_earliest_time",
                "second_stage_convergence_tolerance", "second_stage_far_field_range",
                "second_stage_far_field_distance", "second_stage_prescribe_y_motion",
                "second_stage_start_time", "second_stage_sp_velocity",
                "second_stage_additional_upper_crust_scaling_factor",
                "second_stage_additional_lower_crust_scaling_factor",
                "second_stage_sediments_use_upper_crust_prefactors", "second_stage_sediment1_friction_factor",
                "second_stage_cheap_stokes_steps", "second_stage_fastscape_rate_factor"]

    defaults = {"two_stage_base_case": "",
                "second_stage_convergence": 0.04, 
                "second_stage_earliest_time": 5e6,
                "second_stage_start_time": None,
                "second_stage_sp_velocity": None,
                "second_stage_additional_upper_crust_scaling_factor": 1.0,
                "second_stage_additional_lower_crust_scaling_factor": 1.0,
                "second_stage_sediments_use_upper_crust_prefactors": False,
                "second_stage_sediment1_friction_factor": None,
                "second_stage_cheap_stokes_steps": None,
                "second_stage_fastscape_rate_factor": None,
                "second_stage_convergence_tolerance": 0.001,
                "second_stage_far_field_range": 500e3,
                "second_stage_far_field_distance": 1000e3,
                "second_stage_prescribe_y_motion": True}

    requires_comments = {"second_stage_sediment1_friction_factor": "Second stage only: set phase-zero sediment1 tan(friction angle) and cohesion to this factor times the background phase-zero values. Cap sediment1 cohesion at crust_upper phase-zero cohesion. None preserves inherited plasticity; zero disables friction and cohesion. Preserve deeper phases and creep laws.",
                         "second_stage_fastscape_rate_factor": "Multiply inherited Fastscape bedrock diffusivity and incision rate (including an active kf distribution function) by this nonnegative finite factor. None preserves inherited settings; 0.1 reduces both rates tenfold. Marine transport and other parameters are unchanged.",
                         "second_stage_cheap_stokes_steps": "Second-stage cheap Stokes iteration limit. A nonnegative integer overrides Number of cheap Stokes solver steps; zero skips the cheap solver. None preserves the inherited solver settings.",
                         "second_stage_convergence": "This is the constrained convergence for the second stage",
                         "second_stage_convergence_tolerance": "Looking for convergence value by this tolerance",
                         "second_stage_earliest_time": "Time to start the lookup of second stage point",
                         "second_stage_start_time": "Direct restart and activation time; earliest time must be None",
                         "second_stage_sp_velocity": "Subducting plate velocity in direct-time mode; overriding velocity is this minus convergence",
                         "second_stage_additional_upper_crust_scaling_factor": "Divide the inherited shallow upper-crust dislocation-creep prefactor, including matching leading phase copies, by this factor. Values below one weaken; one preserves first-stage rheology.",
                         "second_stage_additional_lower_crust_scaling_factor": "Divide the inherited shallow lower-crust dislocation-creep prefactor, including matching leading phase copies, by this factor. Values below one weaken; one preserves first-stage rheology.",
                         "second_stage_sediments_use_upper_crust_prefactors": "Copy phase-zero upper-crust dislocation and diffusion prefactors to sediment and sediment1 after second-stage scaling, independently of scaling factors. Preserve deeper phases and other parameters.",
                         "second_stage_prescribe_y_motion": "Whether to also prescribe the velocity in the y direction to 0.0."}
    
    provides = []

    def add_default(self, config):
        """Retain explicit None for the mutually exclusive time options.

        The generic Rule default handler treats None as missing. Here each
        input has a default, but nullable options retain an explicit None.
        """
        nullable = ("second_stage_start_time", "second_stage_earliest_time",
                    "second_stage_sp_velocity")
        for name in self.requires:
            if name in nullable:
                config.setdefault(name, self.defaults[name])
            elif config.get(name) is None:
                config[name] = self.defaults[name]
        return config

    def apply(self, config, prm_dict, wb_dict, context):

        two_stage_base_case = config["two_stage_base_case"]
        second_stage_convergence = config["second_stage_convergence"]
        second_stage_earliest_time = config["second_stage_earliest_time"]
        second_stage_start_time = config.get("second_stage_start_time")
        second_stage_convergence_tolerance = config["second_stage_convergence_tolerance"]
        second_stage_far_field_range = config["second_stage_far_field_range"]
        second_stage_far_field_distance = config["second_stage_far_field_distance"]
        second_stage_prescribe_y_motion = config["second_stage_prescribe_y_motion"]
        fastscape_rate_factor = config["second_stage_fastscape_rate_factor"]
        if fastscape_rate_factor is not None:
            my_assert(
                isinstance(fastscape_rate_factor, (int, float, np.integer, np.floating))
                and not isinstance(fastscape_rate_factor, (bool, np.bool_))
                and np.isfinite(fastscape_rate_factor) and fastscape_rate_factor >= 0.,
                ValueError, "second_stage_fastscape_rate_factor must be nonnegative and finite, or None")
        cheap_stokes_steps = config["second_stage_cheap_stokes_steps"]
        if cheap_stokes_steps is not None:
            my_assert(
                isinstance(cheap_stokes_steps, (int, np.integer))
                and not isinstance(cheap_stokes_steps, (bool, np.bool_))
                and cheap_stokes_steps >= 0,
                ValueError,
                "second_stage_cheap_stokes_steps must be a nonnegative integer or None")
        copy_sediment_prefactors = config["second_stage_sediments_use_upper_crust_prefactors"]
        my_assert(isinstance(copy_sediment_prefactors, bool), ValueError,
                  "second_stage_sediments_use_upper_crust_prefactors must be a boolean")
        second_stage_sediment1_friction_factor = config["second_stage_sediment1_friction_factor"]
        if second_stage_sediment1_friction_factor is not None:
            my_assert(
                isinstance(second_stage_sediment1_friction_factor, (int, float, np.integer, np.floating))
                and not isinstance(second_stage_sediment1_friction_factor, (bool, np.bool_))
                and np.isfinite(second_stage_sediment1_friction_factor) and second_stage_sediment1_friction_factor >= 0.,
                ValueError, "second_stage_sediment1_friction_factor must be nonnegative and finite, or None")
        crust_factors = {}
        for composition, layer in (("crust_upper", "upper"), ("crust_lower", "lower")):
            key = f"second_stage_additional_{layer}_crust_scaling_factor"
            factor = config[key]
            my_assert(np.isfinite(factor) and factor > 0., ValueError,
                      f"{key} must be positive and finite")
            crust_factors[composition] = factor
        
        if len(two_stage_base_case) > 0:

            scaled_prefactors = None
            if any(factor != 1.0 for factor in crust_factors.values()):
                # Scale each selected crustal flow law and its leading phase copies.
                # Preserve disabled/deeper phases, other compositions, and all other flow-law parameters.
                prefactors = parse_composition_entry(
                    prm_dict["Material model"]["Visco Plastic"]["Prefactors for dislocation creep"])
                for composition, factor in crust_factors.items():
                    if factor == 1.0:
                        continue
                    my_assert(composition in prefactors, ValueError,
                              f"Additional crustal scaling requires the {composition} composition")
                    if isinstance(prefactors[composition], list):
                        shallow_prefactor = prefactors[composition][0]
                        for i, value in enumerate(prefactors[composition]):
                            if value != shallow_prefactor:
                                break
                            prefactors[composition][i] /= factor
                    else:
                        prefactors[composition] /= factor
                scaled_prefactors = format_composition_entry(prefactors)

            sediment_prefactors = {}
            if copy_sediment_prefactors:
                material = prm_dict["Material model"]["Visco Plastic"].copy()
                if scaled_prefactors is not None:
                    material["Prefactors for dislocation creep"] = scaled_prefactors
                sediment_prefactors = _sediment_upper_crust_prefactor_entries(material)

            sediment1_plasticity = {}
            if second_stage_sediment1_friction_factor is not None:
                material = prm_dict["Material model"]["Visco Plastic"]
                phases = parse_composition_entry(material["Prefactors for dislocation creep"])
                my_assert("sediment1" in phases and "crust_upper" in phases, ValueError,
                          "second_stage_sediment1_friction_factor requires sediment1 and crust_upper compositions")
                for entry in ("Angles of internal friction", "Cohesions"):
                    values = parse_composition_entry_with_phases(material[entry], instance=phases)
                    reference = values["background"][0]
                    values["sediment1"][0] = (
                        np.degrees(np.arctan(second_stage_sediment1_friction_factor * np.tan(np.radians(reference))))
                        if entry == "Angles of internal friction"
                        else min(second_stage_sediment1_friction_factor * reference,
                                 values["crust_upper"][0]))
                    sediment1_plasticity[entry] = format_composition_entry(values)

            scaled_erosional_parameters = None
            if fastscape_rate_factor is not None:
                fastscape = prm_dict.get("Mesh deformation", {}).get("Fastscape", {})
                my_assert("Erosional parameters" in fastscape, ValueError,
                          "second_stage_fastscape_rate_factor requires Fastscape erosional parameters")
                if fastscape_rate_factor != 1.0:
                    erosion = deepcopy(fastscape["Erosional parameters"])
                    my_assert("Bedrock diffusivity" in erosion, ValueError,
                              "second_stage_fastscape_rate_factor requires Bedrock diffusivity")
                    erosion["Bedrock diffusivity"] = str(
                        float(erosion["Bedrock diffusivity"]) * fastscape_rate_factor)
                    if str(erosion.get("Use kf distribution function", "false")).lower() == "true":
                        function = erosion.get("kf distribution function", {})
                        my_assert("Function expression" in function, ValueError,
                                  "second_stage_fastscape_rate_factor requires the active kf function expression")
                        expression = function["Function expression"]
                        if "".join(expression.split()) == "(t>t0)?IR0:0.0":
                            constants = function.get("Function constants", "")
                            scaled_constants, replacements = re.subn(
                                r"(^|,)(\s*IR0\s*=\s*)([^,]+)",
                                lambda match: (match[1] + match[2]
                                               + str(float(match[3]) * fastscape_rate_factor)),
                                constants)
                            my_assert(replacements == 1, ValueError,
                                      "The delayed kf distribution function requires one IR0 constant")
                            function["Function constants"] = scaled_constants
                        else:
                            function["Function expression"] = (
                                f"({expression}) * {float(fastscape_rate_factor)}")
                    else:
                        my_assert("Bedrock river incision rate" in erosion, ValueError,
                                  "second_stage_fastscape_rate_factor requires Bedrock river incision rate")
                        erosion["Bedrock river incision rate"] = str(
                            float(erosion["Bedrock river incision rate"]) * fastscape_rate_factor)
                    scaled_erosional_parameters = erosion

            if (second_stage_start_time is None) == (second_stage_earliest_time is None):
                raise ValueError("Set exactly one of second_stage_start_time and second_stage_earliest_time; the other must be None")
            if second_stage_start_time is not None and config.get("second_stage_sp_velocity") is None:
                raise ValueError("second_stage_sp_velocity is required with second_stage_start_time")

            assert(os.path.isdir(two_stage_base_case))

            Case_Options_2d = CASE_OPTIONS_TWOD(two_stage_base_case)
            Case_Options_2d.Interpret()
            summary_file = os.path.join(two_stage_base_case, "summary.csv")

            my_assert(os.path.isfile(summary_file), FileExistsError, "%s doesn't exist." % summary_file)

            Case_Options_2d.SummaryCaseVtuStep(summary_file)

            times = Case_Options_2d.summary_df["Time"].to_numpy()
            trench_centers_2d = Case_Options_2d.summary_df["trench_center_50"].to_numpy()
            if second_stage_start_time is not None:
                if times.size == 0:
                    raise ValueError("No summary times available for second_stage_start_time")
                idx = np.abs(times - second_stage_start_time).argmin()
                start_time = second_stage_start_time
                sp_v = config["second_stage_sp_velocity"]
                ov_v = sp_v - second_stage_convergence
                # Preserve the requested activation time and plate velocities.
                time_constant = str(start_time)
                sp_constant, ov_constant = str(sp_v), str(ov_v)
            else:
                sp_velocities = Case_Options_2d.summary_df["sp_velocity"].to_numpy()
                ov_velocities = Case_Options_2d.summary_df["ov_velocity"].to_numpy()
                conv_velocities = sp_velocities - ov_velocities
                mask = (times > second_stage_earliest_time) &\
                    (np.abs(conv_velocities - second_stage_convergence) < second_stage_convergence_tolerance)
                indices = np.where(mask)[0]
                if len(indices) == 0:
                    raise ValueError("No matching value found.")
                idx = indices[0]
                start_time = times[idx]
                sp_v = sp_velocities[idx]
                ov_v = ov_velocities[idx]
                # Retain the existing formatting in convergence-search mode.
                time_constant = "%.2e" % start_time
                sp_constant, ov_constant = "%.2e" % sp_v, "%.2e" % ov_v
            trench_x = trench_centers_2d[idx]

            print("TwoStageRule:")
            print("\tIndex:", idx)
            print("\tTime:", start_time)
            print("\tSP velocity:", sp_v)
            print("\tOV velocity:", ov_v)
            print("\tConvergence velocity:", sp_v - ov_v)

            prm_dict["Prescribed solution"]["List of model names"] += ", velocity function"

            # prescrib y velocity if requried, otherwise only prescribe the velocity on the x direction
            function_expr = "(t>t0)&&(((x>x1)&&(x<x2)&&(y>y1)&&(y<y2))||((x>x3)&&(x<x4)&&(y>y1)&&(y<y2))) ? 1: 0; 0"
            if second_stage_prescribe_y_motion:
                function_expr = "(t>t0)&&(((x>x1)&&(x<x2)&&(y>y1)&&(y<y2))||((x>x3)&&(x<x4)&&(y>y1)&&(y<y2))) ? 1: 0; (t>t0)&&(((x>x1)&&(x<x2)&&(y>y1)&&(y<y2))||((x>x3)&&(x<x4)&&(y>y1)&&(y<y2))) ? 1:0"

            velocity_func_dict = {
                "Indicator function": {
                    "Variable names": "x, y, t",
                    "Function constants": "x1=%.2e, x2=%.2e, x3=%.2e, x4=%.2e, y1=%.4e, y2=%.4e, t0=%s" %\
                        (trench_x-second_stage_far_field_range-second_stage_far_field_distance, trench_x-second_stage_far_field_distance,\
                        trench_x+second_stage_far_field_distance, trench_x+second_stage_far_field_distance+second_stage_far_field_range,\
                        context["domain_depth"]-60e3, context["domain_depth"]-45e3,\
                          time_constant),
                    "Function expression": function_expr
                },
                "Function":{
                    "Variable names": "x, y",
                    "Function constants": "x1=%.2e, x2=%.2e, x3=%.2e, x4=%.2e, y1=%.4e, y2=%.4e, vx=%s, vy=0.0, vx_ov=%s, vy_ov=0.0" %\
                        (trench_x-second_stage_far_field_range-second_stage_far_field_distance, trench_x-second_stage_far_field_distance,\
                        trench_x+second_stage_far_field_distance, trench_x+second_stage_far_field_distance+second_stage_far_field_range,\
                        context["domain_depth"]-60e3, context["domain_depth"]-45e3,\
                        sp_constant, ov_constant),
                    "Function expression": "(x>x1)&&(x<x2)? vx: vx_ov; (x>x1)&&(x<x2)? vy:vy_ov"
                }
            }
            prm_dict["Prescribed solution"]["Velocity function"] = velocity_func_dict
            prm_dict["Output directory"] = "output_1"
            prm_dict.setdefault("Checkpointing", {})["Resume time"] = str(start_time)
            if scaled_prefactors is not None:
                prm_dict["Material model"]["Visco Plastic"]["Prefactors for dislocation creep"] = scaled_prefactors
            prm_dict["Material model"]["Visco Plastic"].update(sediment_prefactors)
            prm_dict["Material model"]["Visco Plastic"].update(sediment1_plasticity)
            if scaled_erosional_parameters is not None:
                prm_dict["Mesh deformation"]["Fastscape"]["Erosional parameters"] = scaled_erosional_parameters
            if cheap_stokes_steps is not None:
                stokes = prm_dict.setdefault("Solver parameters", {}).setdefault("Stokes solver parameters", {})
                stokes["Number of cheap Stokes solver steps"] = str(cheap_stokes_steps)
            _configure_current_aspect_parameters(prm_dict)

class FastScapeRule(Rule):
    """
    This rule customizes fast scape setup

    Required configuration parameters:

    Provided configuration parameters:

    """
    requires = ["include_fastscape", "topography_continent", "topography_different_ocean_continent", "include_initial_topography",
                "include_initial_topography_trench_continent_taper", "drainage_area_exponent", "bedrock_diffusivity",
                "bedrock_river_incision_rate", "slope_exponent", "bedrock_deposition_coefficient", "multi_direction_slope_exponent", 
                "customize_no_incision_width", "fastscape_2d_extent", "add_erosion_sediment", "include_boundary_flow", "boundary_flow_depth",
                "fastscape_timesteps", "erosional_base_level", "customize_ridge",
                "kf_start_time", "include_initial_isostacy", "include_initial_topograph_filepath", "initial_topograph_fileout_x_interval",
                "initial_topograph_fileout_migration", "include_initial_topography_mesh_deformation",
                "include_marine_component", "sand_transport_coefficient", "silt_transport_coefficient", "marine_transport_coefficient",
                "silt_fraction", "sea_level", "erosion_sediment_reference_density",
                "erosion_sediment_use_upper_crust_plasticity",
                "use_reflective_left_right", "use_ghost_nodes", "uplift_and_advect_with_fastscape"]

    defaults = {
        "include_fastscape": False, 
        "topography_continent": 940.0,
        "topography_different_ocean_continent": 4140.0,
        "include_initial_topography": False,
        "include_initial_topography_trench_continent_taper": 300e3,
        "drainage_area_exponent": 0.4,
        "bedrock_diffusivity": 31.54,
        "bedrock_river_incision_rate": 0.0,
        "slope_exponent": 1.0,
        "bedrock_deposition_coefficient": 1.0,
        "multi_direction_slope_exponent": -1.0,
        "customize_no_incision_width": 0.0,
        "fastscape_2d_extent": 100e3,
        "add_erosion_sediment": False,
        "include_boundary_flow": False,
        "boundary_flow_depth": 10e3,
        "fastscape_timesteps": 1,
        "erosional_base_level": -1.0,
        "customize_ridge": False,
        "kf_start_time": 0.0,
        "include_initial_isostacy": False,
        "include_initial_topograph_filepath": "",
        "initial_topograph_fileout_x_interval": 10e3,
        "initial_topograph_fileout_migration": 0.0,
        "include_initial_topography_mesh_deformation": False,
        "include_marine_component": False,
        "marine_transport_coefficient": None,
        "sand_transport_coefficient": 100.0,
        "silt_transport_coefficient": 500.0,
        "silt_fraction": 0.5,
        "sea_level": 0.0,
        "erosion_sediment_reference_density": -1.0,
        "erosion_sediment_use_upper_crust_plasticity": False,
        "use_reflective_left_right": False,
        "use_ghost_nodes": False,
        "uplift_and_advect_with_fastscape": True
    }

    requires_comments = {"customize_no_incision_width": "This set a region at both left and right of the model domain with 0.0 incision rate",
                         "fastscape_2d_extent": "The set the Y extent of Fastscape in 2d.",
                         "add_erosion_sediment": "Add sediment composition from erosion",
                         "include_boundary_flow": "include the flow of sediment into the model domain by setting the composition of erosional sediments",
                         "boundary_flow_depth": "Depth in meters below the model top assigned sediment1 by the boundary composition function when include_boundary_flow is enabled (default 10 km).",
                         "fastscape_timesteps": "Number of fastscape timesteps per aspect timestep",
                         "erosional_base_level": "If a positive value is given, then a fixed erosional base level is used.",
                         "customize_ridge": "Here this decide whether we want to specify the topography for the ridge in the corner",
                         "topography_continent": "Topography of the continent, if the option of initial topography is turned on.",
                         "topography_different_ocean_continent": "Positive topography difference from the continent down to the ocean, if the option of initial topography is turned on.",
                         "kf_start_time": "If a positive value is given, we use the kf function to turn on incision after a certain time.",
                         "include_initial_isostacy": "Whether to include initial isostatic topography",
                         "include_initial_topograph_filepath": "If a valid filepath is given, then we parse this topography to an input of initial topography to the model.",
                         "initial_topograph_fileout_x_interval": "Output interval along x, if include_initial_topograph_filepath is set to a valid path",
                         "initial_topograph_fileout_migration": "Migration of the topography before file outputs.",
                         "include_marine_component": "Enable the FastScape marine component.",
                         "marine_transport_coefficient": "Override both marine sand and silt transport coefficients in m^2/yr; None preserves their separate values.",
                         "sand_transport_coefficient": "FastScape marine transport coefficient for sand in m^2/yr.",
                         "silt_transport_coefficient": "FastScape marine transport coefficient for silt in m^2/yr.",
                         "silt_fraction": "Fraction of sediment leaving the continent that is silt.",
                         "sea_level": "Sea level in meters relative to the undeformed ASPECT surface; zero leaves the PRM unchanged.",
                         "erosion_sediment_reference_density": "Reference density of the first phase of erosion sediment. A negative value retains the sediment density. Automatically set to -1 when Fastscape is disabled.",
                         "erosion_sediment_use_upper_crust_plasticity": "Copy first-phase friction angle and cohesion from crust_upper to sediment1; retain sediment creep and deeper phases. Automatically disabled when Fastscape is disabled.",
                         "use_reflective_left_right": "Use reflective rather than fixed FastScape left and right boundaries.",
                         "uplift_and_advect_with_fastscape": "Use FastScape for uplift and horizontal advection; false refreshes topography from ASPECT instead.",
                         "use_ghost_nodes": "Use ghost nodes at the FastScape boundaries."
                         }
    
    def add_default(self, config):
        """Preserve the nullable shared coefficient alongside required defaults."""
        for name in self.requires:
            if config.get(name) is None:
                config[name] = self.defaults[name]
        if not config["include_fastscape"]:
            config["erosion_sediment_reference_density"] = -1.0
            config["erosion_sediment_use_upper_crust_plasticity"] = False
        return config

    def apply(self, config, prm_dict, wb_dict, context):

        include_fastscape = config["include_fastscape"]
        include_initial_topography = config["include_initial_topography"]
        topography_continent = config["topography_continent"]
        topography_different_ocean_continent = config["topography_different_ocean_continent"]
        my_assert(topography_different_ocean_continent > 0.0, ValueError,
                  "The ocean-continent topography difference has to be positive")
        topography_ocean = topography_continent - topography_different_ocean_continent
        include_initial_topography_trench_continent_taper = config["include_initial_topography_trench_continent_taper"]
        drainage_area_exponent = config["drainage_area_exponent"]
        bedrock_diffusivity = config["bedrock_diffusivity"]
        bedrock_river_incision_rate = config["bedrock_river_incision_rate"]
        bedrock_deposition_coefficient = config["bedrock_deposition_coefficient"]
        multi_direction_slope_exponent = config["multi_direction_slope_exponent"]
        slope_exponent = config["slope_exponent"]
        customize_no_incision_width = config["customize_no_incision_width"]
        fastscape_2d_extent = config["fastscape_2d_extent"]
        include_boundary_flow = config["include_boundary_flow"]
        boundary_flow_depth = config["boundary_flow_depth"]
        if include_fastscape and include_boundary_flow:
            my_assert(np.isfinite(boundary_flow_depth) and 0.0 < boundary_flow_depth <= context["domain_depth"],
                      ValueError, "boundary_flow_depth must be finite, positive, and no greater than domain_depth")
        add_erosion_sediment = config["add_erosion_sediment"]
        fastscape_timesteps = config["fastscape_timesteps"]
        erosional_base_level = config["erosional_base_level"]
        customize_ridge = config["customize_ridge"]
        kf_start_time = config["kf_start_time"]
        include_initial_isostacy = config["include_initial_isostacy"]
        include_initial_topograph_filepath = config["include_initial_topograph_filepath"]
        initial_topograph_fileout_migration = config["initial_topograph_fileout_migration"]
        initial_topograph_fileout_x_interval = config["initial_topograph_fileout_x_interval"]
        include_initial_topography_mesh_deformation = config["include_initial_topography_mesh_deformation"]
        include_marine_component = config["include_marine_component"]
        sand_transport_coefficient = config["sand_transport_coefficient"]
        silt_transport_coefficient = config["silt_transport_coefficient"]
        marine_transport_coefficient = config["marine_transport_coefficient"]
        if marine_transport_coefficient is not None:
            my_assert(np.isfinite(marine_transport_coefficient) and marine_transport_coefficient >= 0.0,
                      ValueError, "marine_transport_coefficient must be finite and nonnegative")
            sand_transport_coefficient = marine_transport_coefficient
            silt_transport_coefficient = marine_transport_coefficient
        silt_fraction = config["silt_fraction"]
        sea_level = config["sea_level"]
        erosion_sediment_reference_density = config["erosion_sediment_reference_density"]
        use_upper_crust_plasticity = config["erosion_sediment_use_upper_crust_plasticity"]
        use_reflective_left_right = config["use_reflective_left_right"]
        use_ghost_nodes = config["use_ghost_nodes"]
        uplift_and_advect_with_fastscape = config["uplift_and_advect_with_fastscape"]

        my_assert(
            not include_fastscape or erosional_base_level <= 0.0 or use_ghost_nodes,
            ValueError,
            "A positive erosional base level requires ghost nodes",
        )
        my_assert(
            0.0 <= silt_fraction <= 1.0,
            ValueError,
            "Silt fraction must be between 0 and 1",
        )
        my_assert(
            erosion_sediment_reference_density <= 0.0 or (include_fastscape and add_erosion_sediment),
            ValueError,
            "Erosion sediment reference density requires erosion sediment",
        )
        my_assert(
            not use_upper_crust_plasticity or (include_fastscape and add_erosion_sediment),
            ValueError,
            "Upper-crust plasticity requires FastScape and erosion sediment",
        )

        # First check only one of these options are selected.
        sum_options = sum((include_initial_topography, include_initial_isostacy, 
                           (len(include_initial_topograph_filepath) > 0)))
        my_assert(sum_options <= 1, ValueError, 
                  "Only one option for intial topography is accepted get %d" % sum_options)

        
        if include_fastscape:
            prm_path = package_root/"hamageolib/research/haoyuan_collision0/files/fastscape/fastscape_1.prm"

            fastscape_dict = parse_fastscape_configuration(prm_path)

            fastscape_dict["Maximum surface refinement level"] = str(context["total_refinement"])

            fastscape_dict["Number of fastscape timesteps per aspect timestep"] = str(fastscape_timesteps)

            fastscape_dict["Y extent in 2d"] = "%de3" % (fastscape_2d_extent/1e3)

            fastscape_dict["Use ghost nodes"] = str(use_ghost_nodes).lower()
            # True is ASPECT's default; emit the override only when disabled.
            if not uplift_and_advect_with_fastscape:
                fastscape_dict["Uplift and advect with fastscape"] = "false"

            fastscape_dict["Boundary conditions"] = {
                "Front": "0",
                "Back": "0",
                "Left": "0" if use_reflective_left_right else "1",
                "Right": "0" if use_reflective_left_right else "1"
            }

            fastscape_dict["Erosional parameters"] = {
                "Drainage area exponent": str(drainage_area_exponent),
                "Bedrock diffusivity": str(bedrock_diffusivity),
                "Bedrock river incision rate": str(bedrock_river_incision_rate),
                "Slope exponent": str(slope_exponent),
                "Bedrock deposition coefficient": str(bedrock_deposition_coefficient),
                "Multi-direction slope exponent": str(multi_direction_slope_exponent)
            }

            if include_marine_component:
                fastscape_dict["Use marine component"] = "true"
                fastscape_dict["Marine parameters"] = {
                    "Sand transport coefficient": str(sand_transport_coefficient),
                    "Silt transport coefficient": str(silt_transport_coefficient),
                    "Silt fraction": str(silt_fraction)
                }

            if sea_level != 0.0:
                fastscape_dict.setdefault("Marine parameters", {})["Sea level"] = str(sea_level)

            # Add fixed erosion baselevel
            if (erosional_base_level > 0):
                fastscape_dict["Erosional parameters"]["Use a fixed erosional base level"] = "true"
                fastscape_dict["Erosional parameters"]["Erosional base level"] = str(erosional_base_level)
                

            # Add incission-rate function 
            if (customize_no_incision_width > 0.0):
                fastscape_dict["Erosional parameters"]["Use kf distribution function"] = "true"
                fastscape_dict["Erosional parameters"].pop("Bedrock river incision rate")
                fastscape_dict["Erosional parameters"]["kf distribution function"] = {
                    "Variable names": "x, y",
                    "Function constants": "width = %de3, xmax = %de3" % (customize_no_incision_width/1e3, context["domain_length"]/1e3),
                    "Function expression": "(((x > width) && (x < xmax - width))? %.2e: 0.0)" % bedrock_river_incision_rate
                }

            # Add incision after model start
            if (kf_start_time > 0.0):
                fastscape_dict["Erosional parameters"]["Use kf distribution function"] = "true"
                fastscape_dict["Erosional parameters"].pop("Bedrock river incision rate")
                fastscape_dict["Erosional parameters"]["kf distribution function"] = {
                    "Variable names": "x, y, t",
                    "Function constants": "t0=%.2e, IR0=%.2e" % (kf_start_time, bedrock_river_incision_rate),
                    "Function expression": "(t>t0)? IR0: 0.0"
                }

            prm_dict["Mesh deformation"]["Mesh deformation boundary indicators"] = "top : fastscape"
            prm_dict["Mesh deformation"].pop("Free surface")
            prm_dict["Mesh deformation"].pop("Diffusion")
            prm_dict["Mesh deformation"]["Fastscape"] = fastscape_dict

            # To add a sediment composition from erosion, copy the setup of the sediment composition otherwise.
            if add_erosion_sediment:
                duplicate_composition_from_prm(prm_dict, "sediment", "sediment1")

                if use_upper_crust_plasticity:
                    plasticity = prm_dict["Material model"]["Visco Plastic"]
                    phases = parse_composition_entry(plasticity["Prefactors for dislocation creep"])
                    my_assert("crust_upper" in phases, ValueError,
                              "Upper-crust plasticity requires the crust_upper composition")
                    for entry in ("Angles of internal friction", "Cohesions"):
                        values = parse_composition_entry_with_phases(plasticity[entry], instance=phases)
                        values["sediment1"][0] = values["crust_upper"][0]
                        plasticity[entry] = format_composition_entry(values)

                if erosion_sediment_reference_density > 0.0:
                    material_dict = prm_dict["Material model"]["Multicomponent compressible"]
                    density_dict = parse_composition_entry(material_dict["Reference densities"])
                    density_dict["sediment1"][0] = erosion_sediment_reference_density
                    material_dict["Reference densities"] = format_composition_entry(density_dict)
                
            # todo_erosion
            if include_boundary_flow:

                names_of_fields = parse_entry_as_list(prm_dict["Compositional fields"]["Names of fields"])
                
                function_expr = ""
                for i, _name in enumerate(names_of_fields):
                    if _name == "sediment1":
                        function_expr += "((y > Ymax - bd)? 1.0: 0.0);"
                    else:
                        function_expr += "0.0;"

                foo_function = {
                    "Coordinate system": "cartesian",
                    "Variable names": "x, y",
                    "Function constants": "Ymax = %de3, bd = %.15ge3" % (context["domain_depth"]/1e3, boundary_flow_depth/1e3),
                    "Function expression": function_expr
                }
                prm_dict["Boundary composition model"] = {
                    "Allow fixed composition on outflow boundaries": "true",
                    "Fixed composition boundary indicators": "top, bottom",
                    "List of model names": "function",
                    "Function": foo_function
                }

        else:
            prm_dict["Mesh deformation"]["Diffusion"]["Hillslope transport coefficient"] = "%.3e" % (bedrock_diffusivity/year)

        # Initial topography section
        
        if include_initial_topography:

            # construct a initial topography function.
            # This considers where are the ocean and continent plates as well as handling
            # the tapering between them.
            # When initial topography is through the mesh deformation, this section is not needed
            if not include_initial_topography_mesh_deformation:
                initial_topography_model = {}
                initial_topography_model["Model name"] = "function"

                func_constant, func_expression = \
                    get_initial_topography_funcion(topography_continent, topography_ocean, customize_ridge, context["plate_start_point"], 
                                                context["plate_end_point"], context["continent_end_point"], context["slab_hinge_point"],
                                                context["continent_taper_length"], include_initial_topography_trench_continent_taper,
                                                context["customize_corner_width"], context["customize_ridge_taper_length"])

                initial_topography_model["Function"] = {"Function constants": func_constant,
                                                        "Function expression": func_expression}

                prm_dict["Geometry model"]["Initial topography model"] = initial_topography_model
            else:
                prm_dict["Mesh deformation"]["Mesh deformation boundary indicators"] = "top: ascii data & fastscape"
                prm_dict["Mesh deformation"]["Ascii data model"] = {
                    "Data directory": ".",
                    "Data file name": "inital_topography.txt"
                }

                get_initial_topography_funcion(topography_continent, topography_ocean, customize_ridge, context["plate_start_point"], 
                                                context["plate_end_point"], context["continent_end_point"], context["slab_hinge_point"],
                                                context["continent_taper_length"], include_initial_topography_trench_continent_taper,
                                                context["customize_corner_width"], context["customize_ridge_taper_length"],
                                                is_write_txt_file=True, txt_file_path=os.path.join(context["temporary_output_directory"], "inital_topography.txt"),
                                                x_min=0.0, x_max=context["domain_length"], spacing=0.5e3)


            # loop features and apply the configuration of topography
            # the min depth surely needs to be changed, so even if there missing one before,
            # we need to set to the negative topography value (because its depth).
            # Every composition model and temperature model need to be looped and changed by the min/max depth
            for feature in wb_dict["features"]:
                
                topography = None
                if feature["name"] in ["Subducting Plate", "Slab", "Overriding ridge", "Subducting ridge"]:
                    topography = topography_ocean
                elif feature["name"] in ["Subducting Continent", "Overriding Plate"]:
                    topography = topography_continent
                else:
                    continue

                try:
                    feature["min depth"] -= topography
                except KeyError:
                    feature["min depth"] = -topography
                try:
                    feature["max depth"] -= topography
                except KeyError:
                    pass
                
                try:
                    composition_models = feature["composition models"]
                except KeyError:
                    pass
                else:
                    for i, composition_model in enumerate(composition_models):
                        if ("min depth" in composition_model) or ("max depth" in composition_model):
                            try:
                                composition_model["min depth"] -= topography
                            except KeyError:
                                composition_model["min depth"] = -topography
                            try:
                                composition_model["max depth"] -= topography
                            except KeyError:
                                pass

                try:
                    temperature_models = feature["temperature models"]
                except KeyError:
                    pass
                else:
                    for temperature_model in temperature_models:
                        if ("min depth" in temperature_model) or ("max depth" in temperature_model):
                            try:
                                temperature_model["min depth"] -= topography
                            except KeyError:
                                temperature_model["min depth"] = -topography
                            try:
                                temperature_model["max depth"] -= topography
                            except KeyError:
                                pass
            
            # fix the passive margins separately if they present
            idx_feature, feature = find_WB_feature_by_name(wb_dict, "Subducting Continent Margin")
            if feature is not None:
                index_continent = 1
                index_ocean = 0
                taper_feature_topography(feature, topography_continent, topography_ocean, index_continent, index_ocean)

            idx_feature, feature = find_WB_feature_by_name(wb_dict, "Overriding ridge margin")
            if feature is not None:
                index_continent = 1
                index_ocean = 0
                taper_feature_topography(feature, topography_continent, topography_ocean, index_continent, index_ocean)

            idx_feature, feature = find_WB_feature_by_name(wb_dict, "Subducting ridge margin")
            if feature is not None:
                index_continent = 1
                index_ocean = 0
                taper_feature_topography(feature, topography_continent, topography_ocean, index_continent, index_ocean)

        if include_initial_isostacy:
            initial_topography_dict = {
                "Model name": "isostatic topography",
                "Isostatic topography":{
                    "Number of lateral points": "2000",
                    "Number of vertical points": "2000",
                    "Compensation depth": "500e3",
                    "Maximum isostatic topography": "10e3"
                }
            }

            prm_dict["Geometry model"]["Initial topography model"] = initial_topography_dict

        # Generate the initial topography file from existing outputs
        # if initial topography is prescribed through mesh deformation, this is achieve else where
        if len(include_initial_topograph_filepath) > 0 and (not include_initial_topography_mesh_deformation):
            my_assert(os.path.isfile(include_initial_topograph_filepath), 
                      FileExistsError,  "%s doesn't exist." % include_initial_topograph_filepath)

            # set the options in the prm file
            initial_topography_dict = {
                "Model name": "ascii data",
                "Ascii data model":{
                    "Data directory": ".",
                    "Data file name": "inital_topography.txt"
                }
            }
            prm_dict["Geometry model"]["Initial topography model"] = initial_topography_dict

            # read topography file
            topo_file_header = read_one_line_header(include_initial_topograph_filepath)

            topo_data = np.loadtxt(include_initial_topograph_filepath, comments="#")

            # read data of x and topography
            x_col_idx = topo_file_header["x"]
            Xs = topo_data[:, x_col_idx]

            topo_col_idx = topo_file_header["topography"]
            Topos = topo_data[:, topo_col_idx]

            # Build interpolation function
            topo_func = interp1d(Xs, Topos)

            # interpolate onto new grid
            # at this step, add a constant assigned migration
            X_new = np.arange(0.0, np.max(Xs) + initial_topograph_fileout_x_interval, initial_topograph_fileout_x_interval)
            topo_new = topo_func(X_new) + initial_topograph_fileout_migration

            # save to a new file
            o_data = np.column_stack((X_new, topo_new))

            header_lines = "Initial topography from original outputs of:\n"\
                            + "%s\n" % include_initial_topograph_filepath\
                            + "POINTS: %d 1\n" % (X_new.size)\
                            + "Columns: x[m] InitialTopography[m]"

            topo_file_outpath = os.path.join(context["temporary_output_directory"], "inital_topography.txt")
            np.savetxt(
                topo_file_outpath,
                o_data,
                header=header_lines
                )

            print("Saved initial topography file %s" % topo_file_outpath)


def get_initial_topography_funcion(
        topography_continent,
        topography_ocean,
        customize_ridge,
        plate_start_point,
        plate_end_point,
        continent_end_point,
        slab_hinge_point,
        continent_taper_length,
        include_initial_topography_trench_continent_taper,
        customize_corner_width,
        customize_ridge_taper_length,
        is_write_txt_file=False,
        txt_file_path=None,
        x_min=None,
        x_max=None,
        spacing=None):
    """
    Construct the function constants and expression for the initial
    topography profile, or write the profile to an ASPECT ASCII file.

    Parameters:
        topography_continent (float): Initial continental topography.
        topography_ocean (float): Initial oceanic topography.
        customize_ridge (bool): Whether to include customized ridge geometry.
        plate_start_point (float): Horizontal position of the plate start.
        plate_end_point (float): Horizontal position of the plate end.
        continent_end_point (float): Horizontal position of the continental edge.
        slab_hinge_point (float): Horizontal position of the slab hinge.
        continent_taper_length (float): Length of the continental taper.
        include_initial_topography_trench_continent_taper (float):
            Length of the trench-to-continent taper.
        customize_corner_width (float): Width of the customized ridge corner.
        customize_ridge_taper_length (float): Length of the ridge taper.
        is_write_txt_file (bool): Whether to write an ASCII topography file.
        txt_file_path (str, optional): Output ASCII file path.
        x_min (float, optional): Minimum horizontal coordinate.
        x_max (float, optional): Maximum horizontal coordinate.
        spacing (float, optional): Horizontal point spacing.

    Returns:
        tuple[str | None, str | None]:
            Function constants and expression. Both are None when the
            topography is written to a text file.
    """

    if customize_ridge:
        x0 = plate_start_point + customize_corner_width
        x1 = continent_end_point
        x2 = slab_hinge_point
        x3 = plate_end_point - customize_corner_width
        l0 = continent_taper_length
        l1 = include_initial_topography_trench_continent_taper
        l2 = customize_ridge_taper_length

        function_constants = (
            "x0 = %.2e, x1 = %.2e, x2 = %.2e, x3 = %.2e, "
            "l0 = %.2e, l1 = %.2e, l2 = %.2e, "
            "topoC = %.2e, topoO = %.2e"
            % (
                x0, x1, x2, x3, l0, l1, l2,
                topography_continent, topography_ocean
            )
        )

        function_expression = rf"""(x>x3+l2)? topoO:\
                            ((x>x3)? (x3+l2-x)/l2*topoC + (x-x3)/l2*topoO:\
                            ((x>x2+l1)? topoC:\
                            ((x>x2)? ((x2+l1-x)/l1*topoO + (x-x2)/l1*topoC):\
                            ((x>x1)? topoO:\
                            ((x>x1-l0)? ((x1-x)/l0*topoC + (x-x1+l0)/l0*topoO):\
                            ((x>x0)? topoC:\
                            ((x>x0-l2)? ((x-x0+l2)/l2*topoC + (x0-x)/l2*topoO):topoO)))))))"""

        def evaluate_topography(x):
            if x > x3 + l2:
                return topography_ocean
            if x > x3:
                return (
                    (x3 + l2 - x) / l2 * topography_continent
                    + (x - x3) / l2 * topography_ocean
                )
            if x > x2 + l1:
                return topography_continent
            if x > x2:
                return (
                    (x2 + l1 - x) / l1 * topography_ocean
                    + (x - x2) / l1 * topography_continent
                )
            if x > x1:
                return topography_ocean
            if x > x1 - l0:
                return (
                    (x1 - x) / l0 * topography_continent
                    + (x - x1 + l0) / l0 * topography_ocean
                )
            if x > x0:
                return topography_continent
            if x > x0 - l2:
                return (
                    (x - x0 + l2) / l2 * topography_continent
                    + (x0 - x) / l2 * topography_ocean
                )
            return topography_ocean

    else:
        x0 = plate_start_point
        x1 = continent_end_point
        x2 = slab_hinge_point
        l0 = continent_taper_length
        l1 = include_initial_topography_trench_continent_taper

        function_constants = (
            "x0 = %.2e, x1 = %.2e, x2 = %.2e, "
            "l0 = %.2e, l1 = %.2e, topoC = %.2e, topoO = %.2e"
            % (
                x0, x1, x2, l0, l1,
                topography_continent, topography_ocean
            )
        )

        function_expression = rf"""(x>x2+l1)? topoC:\
                            ((x>x2)? ((x2+l1-x)/l1*topoO + (x-x2)/l1*topoC):\
                            ((x>x1)? topoO:\
                            ((x>x1-l0)? ((x1-x)/l0*topoC + (x-x1+l0)/l0*topoO):\
                            ((x>x0)? topoC: 0.0))))"""

        def evaluate_topography(x):
            if x > x2 + l1:
                return topography_continent
            if x > x2:
                return (
                    (x2 + l1 - x) / l1 * topography_ocean
                    + (x - x2) / l1 * topography_continent
                )
            if x > x1:
                return topography_ocean
            if x > x1 - l0:
                return (
                    (x1 - x) / l0 * topography_continent
                    + (x - x1 + l0) / l0 * topography_ocean
                )
            if x > x0:
                return topography_continent
            return 0.0

    if is_write_txt_file:
        if txt_file_path is None:
            raise ValueError(
                "txt_file_path must be provided when "
                "is_write_txt_file is True."
            )

        if x_min is None or x_max is None or spacing is None:
            raise ValueError(
                "x_min, x_max, and spacing must be provided when "
                "is_write_txt_file is True."
            )

        if x_max <= x_min:
            raise ValueError("x_max must be greater than x_min.")

        if spacing <= 0.0:
            raise ValueError("spacing must be greater than zero.")

        number_of_intervals = round((x_max - x_min) / spacing)

        if number_of_intervals < 1:
            raise ValueError(
                "spacing must not be larger than x_max - x_min."
            )

        calculated_x_max = x_min + number_of_intervals * spacing
        tolerance = 1.0e-10 * max(
            1.0, abs(x_min), abs(x_max), abs(spacing)
        )

        if abs(calculated_x_max - x_max) > tolerance:
            raise ValueError(
                "x_max - x_min must be evenly divisible by spacing."
            )

        number_of_points = number_of_intervals + 1

        with open(txt_file_path, "w", encoding="utf-8") as output_file:
            output_file.write(f"# POINTS: {number_of_points}\n")

            for i in range(number_of_points):
                x = x_min + i * spacing
                topography = evaluate_topography(x)
                output_file.write(f"{x:.8e} {topography:.8e}\n")

        return None, None

    return function_constants, function_expression


def taper_feature_topography(feature, topography_continent, topography_ocean, index_continent, index_ocean):
    '''
    Apply continental and oceanic topography offsets to a GWB feature and its associated composition
    and temperature models.
    Parameters:
        feature (dict): GWB feature dictionary containing geometry, composition models, and optional
            temperature models.
        topography_continent (float): Topography offset applied to the continental side.
        topography_ocean (float): Topography offset applied to the oceanic side.
        index_continent (int): Index identifying the continental entry in composition model depth arrays.
        index_ocean (int): Index identifying the oceanic entry in composition model depth arrays.
    Returns:
        None: The input feature dictionary is modified in place.
    '''
    feature["min depth"] -= topography_continent
    feature["max depth"] -= topography_ocean

    composition_models = feature["composition models"]
    for composition_model in composition_models:
        try:
            composition_model["min depth"][index_ocean][0] -= topography_ocean
            composition_model["min depth"][index_continent][0] -= topography_continent
        except KeyError:
            # still, the "min depth" needs to present, if it doesn't, copy from the structure of "max depth"
            # and then assign it the negative of topography value
            composition_model["min depth"] = deepcopy(composition_model["max depth"])
            composition_model["min depth"][index_ocean][0] = -topography_ocean
            composition_model["min depth"][index_continent][0] = -topography_continent
        try:
            composition_model["max depth"][index_ocean][0] -= topography_ocean
            composition_model["max depth"][index_continent][0] -= topography_continent
            pass
        except KeyError:
            pass

    try:
        temperature_models = feature["temperature models"]
    except KeyError:
        pass
    else:
        for temperature_model in temperature_models:
            if ("min depth" in temperature_model) or ("max depth" in temperature_model):
                try:
                    temperature_model["min depth"] -= topography_continent
                except KeyError:
                    temperature_model["min depth"] = -topography_continent
                try:
                    temperature_model["max depth"] -= topography_continent
                except KeyError:
                    pass
