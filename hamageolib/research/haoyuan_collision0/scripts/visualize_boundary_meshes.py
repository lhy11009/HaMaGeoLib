"""Build a ParaView state containing chunk boundaries and radial spheres.

Run this file with ``pvpython`` after creating the four structured boundary
meshes with ``create_boundary_meshes.py``.  The configured copy embeds the
source mesh's radii and location.  Set ``LOAD_ORIGINAL_SOLUTION`` to ``True``
in that copy to load the original solution and create west/east slices.
The configured script saves PNG and PDF views beside itself. Set the optional
overlay directory to the folder containing the continent and plate boundary tables.
When supplied by the metadata, depth meshes are colored and glyphs show their velocities.
"""

import argparse
import json
import math
from pathlib import Path

# These placeholders are filled by generate_boundary_visualization.py.
LOAD_ORIGINAL_SOLUTION = False
SCRIPT_DIRECTORY = Path("__SCRIPT_DIRECTORY__")
OVERLAY_DIRECTORY = "__OVERLAY_DIRECTORY__"
SOLUTION_PATH = Path("__SOLUTION_PATH__")
BOUNDARY_DIRECTORY = Path("__BOUNDARY_DIRECTORY__")
BOUNDARY_MESHES = "__BOUNDARY_MESHES__"
DEPTH_MESHES = "__DEPTH_MESHES__"
STATE_FILE = Path("__STATE_FILE__")
VALIDATION_FILE = Path("__VALIDATION_FILE__")
RADIAL_BOUNDS = ("__INNER_RADIUS__", "__OUTER_RADIUS__")
LONGITUDE_BOUNDS = ("__LONGITUDE_MIN__", "__LONGITUDE_MAX__")
BOUNDARY_NAMES = ("west", "east", "north", "south")
SPHERE_RESOLUTION = 128
SPHERE_OPACITIES = {"inner": 1.0, "outer": 0.2}
VELOCITY_BOUNDARIES = ("north", "south")
VELOCITY_GLYPH_MODE = "Uniform Spatial Distribution (Surface Sampling)"
VELOCITY_GLYPH_SCALE_FACTOR = 1e6
VELOCITY_COLOR_RANGE = (0.0, 0.2)
# Samples from Matplotlib Viridis, independent of ParaView's preset library.
VIRIDIS_POINTS = (
    (0.000000000, 0.267004, 0.004874, 0.329415),
    (0.031372549, 0.277018, 0.050344, 0.375715),
    (0.062745098, 0.282327, 0.094955, 0.417331),
    (0.094117647, 0.282884, 0.135920, 0.453427),
    (0.125490196, 0.278826, 0.175490, 0.483397),
    (0.156862745, 0.270595, 0.214069, 0.507052),
    (0.188235294, 0.258965, 0.251537, 0.524736),
    (0.219607843, 0.244972, 0.287675, 0.537260),
    (0.250980392, 0.229739, 0.322361, 0.545706),
    (0.282352941, 0.214298, 0.355619, 0.551184),
    (0.313725490, 0.199430, 0.387607, 0.554642),
    (0.345098039, 0.185556, 0.418570, 0.556753),
    (0.376470588, 0.172719, 0.448791, 0.557885),
    (0.407843137, 0.160665, 0.478540, 0.558115),
    (0.439215686, 0.149039, 0.508051, 0.557250),
    (0.470588235, 0.137770, 0.537492, 0.554906),
    (0.501960784, 0.127568, 0.566949, 0.550556),
    (0.533333333, 0.120565, 0.596422, 0.543611),
    (0.564705882, 0.120638, 0.625828, 0.533488),
    (0.596078431, 0.132268, 0.655014, 0.519661),
    (0.627450980, 0.157851, 0.683765, 0.501686),
    (0.658823529, 0.196571, 0.711827, 0.479221),
    (0.690196078, 0.246070, 0.738910, 0.452024),
    (0.721568627, 0.304148, 0.764704, 0.419943),
    (0.752941176, 0.369214, 0.788888, 0.382914),
    (0.784313725, 0.440137, 0.811138, 0.340967),
    (0.815686275, 0.515992, 0.831158, 0.294279),
    (0.847058824, 0.595839, 0.848717, 0.243329),
    (0.878431373, 0.678489, 0.863742, 0.189503),
    (0.909803922, 0.762373, 0.876424, 0.137064),
    (0.941176471, 0.845561, 0.887322, 0.099702),
    (0.972549020, 0.926106, 0.897330, 0.104071),
    (1.000000000, 0.993248, 0.906157, 0.143936),
)
SOLID_WHITE = (1.0, 1.0, 1.0)


def boundary_longitude(boundary_name, longitude_bounds):
    """Return the longitude defining an east or west chunk boundary."""
    if boundary_name == "west":
        return min(longitude_bounds)
    if boundary_name == "east":
        return max(longitude_bounds)
    raise ValueError("boundary_name must be east or west")


def longitude_slice_normal(longitude):
    """Return a unit normal for the origin-crossing longitude plane."""
    longitude_radians = math.radians(longitude)
    return (
        -math.sin(longitude_radians),
        math.cos(longitude_radians),
        0.0,
    )


def maximum_plane_distance(points, normal, origin=(0.0, 0.0, 0.0)):
    """Return the greatest point-to-plane distance in a VTK point array."""
    if hasattr(points, "GetNumberOfTuples"):
        point_iterator = (
            points.GetTuple3(index) for index in range(points.GetNumberOfTuples())
        )
    else:
        point_iterator = points

    return max(
        abs(
            sum(
                (coordinate - origin_coordinate) * normal_component
                for coordinate, origin_coordinate, normal_component in zip(
                    point, origin, normal
                )
            )
        )
        for point in point_iterator
    )


def _number_of_points(dataset):
    """Return the total point count for a VTK dataset or composite dataset."""
    if hasattr(dataset, "GetNumberOfPoints"):
        return dataset.GetNumberOfPoints()

    point_count = 0
    iterator = dataset.NewIterator()
    iterator.InitTraversal()
    while not iterator.IsDoneWithTraversal():
        block = iterator.GetCurrentDataObject()
        if block is not None and hasattr(block, "GetNumberOfPoints"):
            point_count += block.GetNumberOfPoints()
        iterator.GoToNextItem()
    return point_count


def _parse_arguments():
    parser = argparse.ArgumentParser(
        description=(
            "Load chunk boundary meshes, create inner and outer radius "
            "spheres, and save the ParaView state."
        )
    )
    parser.add_argument(
        "--boundary-directory", type=Path,
        help="override the metadata paths for the four boundary meshes",
    )
    parser.add_argument("--state-file", type=Path, default=STATE_FILE)
    parser.add_argument(
        "--overlay-directory", type=Path, default=OVERLAY_DIRECTORY,
        help="folder containing coordinates_continents.txt and plate_boundaries_bird_paraview.txt",
    )
    parser.add_argument(
        "--validation-file",
        type=Path,
        default=VALIDATION_FILE,
        help="optional JSON file receiving pipeline validation details",
    )
    return parser.parse_args()


def create_radius_spheres(simple, radial_bounds):
    """Create smooth ParaView spheres at the inner and outer radii."""
    return {
        name: simple.Sphere(
            registrationName=f"{name.title()}RadiusSphere",
            Radius=float(radius),
            ThetaResolution=SPHERE_RESOLUTION,
            PhiResolution=SPHERE_RESOLUTION,
        )
        for name, radius in zip(("inner", "outer"), radial_bounds)
    }


def create_velocity_glyph(simple, source, name, *, sample_limit=None):
    """Create velocity-oriented arrows, optionally sampled across the surface."""
    glyph = simple.Glyph(registrationName=name, Input=source, GlyphType="Arrow")
    glyph.OrientationArray = ["POINTS", "velocity"]
    glyph.ScaleArray = ["POINTS", "velocity"]
    glyph.ScaleFactor = VELOCITY_GLYPH_SCALE_FACTOR
    if sample_limit is None:
        glyph.GlyphMode = "All Points"
    else:
        glyph.GlyphMode = VELOCITY_GLYPH_MODE
        glyph.MaximumNumberOfSamplePoints = sample_limit
        glyph.Seed = 10339
    return glyph


def create_velocity_glyphs(simple, boundaries):
    """Create arrow glyphs oriented and scaled by boundary velocity."""
    return {
        name: create_velocity_glyph(
            simple, boundary, f"{name.title()}VelocityGlyphs",
            sample_limit=40 if name in VELOCITY_BOUNDARIES else None,
        )
        for name, boundary in boundaries.items()
    }


def load_depth_surfaces(simple, depth_meshes, glyphs, validation):
    """Load the depth mesh readers and register a velocity glyph for each."""
    surfaces = {}
    reports = []
    for depth, path in depth_meshes:
        if not Path(path).is_file():
            raise FileNotFoundError(f"depth mesh at {depth:g} m does not exist: {path}")
        name = f"Depth {str(depth).removesuffix('.0')} m"
        surface = simple.OpenDataFile(path)
        simple.RenameSource(name, surface)
        surface.UpdatePipeline()
        surfaces[name] = surface
        glyphs[name] = create_velocity_glyph(
            simple, surface, f"{name} velocity glyphs", sample_limit=100
        )
        reports.append({
            "depth_m": depth, "path": path,
            "point_count": surface.GetDataInformation().GetNumberOfPoints(),
            "glyph_scale_factor": VELOCITY_GLYPH_SCALE_FACTOR,
            "glyph_maximum_sample_points": 100,
        })
    if reports:
        validation["depth_surfaces"] = reports
    return surfaces


def build_pipeline(
    boundary_directory,
    radial_bounds,
    load_original_solution=False,
    solution_path=None,
    longitude_bounds=None,
    *,
    configured_meshes=None,
):
    """Create and validate boundary readers and radial sphere sources."""
    from paraview import servermanager, simple

    boundary_directory = Path(boundary_directory).resolve()
    configured_meshes = configured_meshes or {}
    boundary_paths = {
        name: Path(configured_meshes.get(name, boundary_directory / f"chunk_3d_{name}_mesh.vts"))
        for name in BOUNDARY_NAMES
    }
    missing_paths = [path for path in boundary_paths.values() if not path.is_file()]
    if missing_paths:
        raise FileNotFoundError(
            "missing boundary mesh files: " + ", ".join(map(str, missing_paths))
        )

    simple._DisableFirstRenderCameraReset()
    boundaries = {}
    validation = {
        "boundary_directory": str(boundary_directory),
        "boundaries": {},
        "spheres": {},
        "glyphs": {},
        "velocity_coloring": {
            "array": "velocity",
            "component": "Magnitude",
            "range": list(VELOCITY_COLOR_RANGE),
        },
    }
    for boundary_name, boundary_path in boundary_paths.items():
        boundary = simple.OpenDataFile(str(boundary_path))
        simple.RenameSource(f"{boundary_name.title()}Boundary", boundary)
        boundary.UpdatePipeline()
        boundaries[boundary_name] = boundary
        boundary_data = servermanager.Fetch(boundary)
        validation["boundaries"][boundary_name] = {
            "path": str(boundary_path),
            "point_count": boundary_data.GetNumberOfPoints(),
        }

    spheres = create_radius_spheres(simple, radial_bounds)
    for sphere_name, sphere in spheres.items():
        validation["spheres"][sphere_name] = {
            "radius": sphere.Radius,
            "theta_resolution": sphere.ThetaResolution,
            "phi_resolution": sphere.PhiResolution,
            "opacity": SPHERE_OPACITIES[sphere_name],
            "visible": sphere_name == "inner",
        }

    glyphs = create_velocity_glyphs(simple, boundaries)
    for boundary_name, glyph in glyphs.items():
        validation["glyphs"][boundary_name] = {
            "orientation_array": "velocity",
            "scale_array": "velocity",
            "scale_factor": float(glyph.ScaleFactor),
            "glyph_mode": str(glyph.GlyphMode),
            "visible": boundary_name in VELOCITY_BOUNDARIES,
        }

    solution = None
    slices = {}
    if load_original_solution:
        solution_path = Path(solution_path).resolve()
        if not solution_path.is_file():
            raise FileNotFoundError(
                f"solution file does not exist: {solution_path}"
            )
        solution = simple.OpenDataFile(str(solution_path))
        simple.RenameSource("GlobalSolution", solution)
        solution.UpdatePipeline()
        validation["solution"] = str(solution_path)
        validation["slices"] = {}
        for boundary_name in ("west", "east"):
            longitude = boundary_longitude(boundary_name, longitude_bounds)
            normal = longitude_slice_normal(longitude)
            global_slice = simple.Slice(
                registrationName=f"{boundary_name.title()}GlobalSlice",
                Input=solution,
            )
            global_slice.SliceType = "Plane"
            global_slice.SliceType.Origin = (0.0, 0.0, 0.0)
            global_slice.SliceType.Normal = normal
            global_slice.UpdatePipeline()
            slices[boundary_name] = global_slice

            boundary_data = servermanager.Fetch(boundaries[boundary_name])
            slice_data = servermanager.Fetch(global_slice)
            maximum_distance = maximum_plane_distance(
                boundary_data.GetPoints().GetData(), normal
            )
            slice_point_count = _number_of_points(slice_data)
            if slice_point_count == 0:
                raise RuntimeError(f"{boundary_name} global slice is empty")
            if maximum_distance > 1e-6:
                raise RuntimeError(
                    f"{boundary_name} boundary is {maximum_distance} m "
                    "from its slice plane"
                )
            validation["boundaries"][boundary_name][
                "maximum_plane_distance"
            ] = maximum_distance
            validation["slices"][boundary_name] = {
                "longitude": longitude,
                "origin": [0.0, 0.0, 0.0],
                "normal": list(normal),
                "point_count": slice_point_count,
            }

    return solution, boundaries, spheres, glyphs, slices, validation


def show_pipeline(
    simple, boundaries, spheres, glyphs, solution=None, slices=None, *, depth_surfaces=None
):
    """Show the boundary and depth surfaces, velocity glyphs, and radial spheres."""
    render_view = simple.GetActiveViewOrCreate("RenderView")
    velocity_lookup_table = simple.GetColorTransferFunction("velocity")
    velocity_lookup_table.AutomaticRescaleRangeMode = "Never"

    depth_surfaces = depth_surfaces or {}
    velocity_surfaces = {*VELOCITY_BOUNDARIES, *depth_surfaces}
    for name, boundary in {**boundaries, **depth_surfaces}.items():
        boundary_display = simple.Show(boundary, render_view)
        boundary_display.Representation = "Surface"
        if name in velocity_surfaces:
            simple.ColorBy(boundary_display, ("POINTS", "velocity", "Magnitude"))
            if name in depth_surfaces:
                boundary_display.Visibility = 0
            else:
                boundary_display.SetScalarBarVisibility(render_view, True)
        else:
            boundary_display.ColorArrayName = [None, ""]
            boundary_display.DiffuseColor = SOLID_WHITE

    # ColorBy can initialize the range from the first visible dataset.
    minimum, maximum = VELOCITY_COLOR_RANGE
    velocity_lookup_table.ColorSpace = "RGB"
    velocity_lookup_table.RGBPoints = [
        value
        for position, red, green, blue in VIRIDIS_POINTS
        for value in (minimum + position * (maximum - minimum), red, green, blue)
    ]

    for sphere_name, sphere in spheres.items():
        sphere_display = simple.Show(sphere, render_view)
        sphere_display.ColorArrayName = [None, ""]
        sphere_display.Representation = "Surface"
        sphere_display.DiffuseColor = SOLID_WHITE
        sphere_display.Opacity = SPHERE_OPACITIES[sphere_name]
        sphere_display.Visibility = int(sphere_name == "inner")

    for name, glyph in glyphs.items():
        glyph_display = simple.Show(glyph, render_view)
        glyph_display.ColorArrayName = [None, ""]
        glyph_display.Representation = "Surface"
        glyph_display.DiffuseColor = SOLID_WHITE
        glyph_display.Visibility = int(name in VELOCITY_BOUNDARIES and name not in depth_surfaces)

    if solution is not None:
        solution_display = simple.Show(solution, render_view)
        solution_display.Representation = "Surface"
        solution_display.Opacity = 0.15

    if slices is not None:
        for boundary_name, global_slice in slices.items():
            slice_display = simple.Show(global_slice, render_view)
            slice_display.Representation = "Surface"
            slice_display.Opacity = 0.35
            slice_display.ColorArrayName = [None, ""]
            slice_display.DiffuseColor = SOLID_WHITE

    render_view.ResetCamera()
    return render_view


def show_geographic_overlays(simple, render_view, directory):
    """Load headerless Cartesian XYZ tables and show them as solid-color points."""
    directory = directory.expanduser().resolve()
    overlays = (
        ("Continents", directory / "coordinates_continents.txt", (0.0, 0.0, 0.0), 2),
        ("Plate boundaries", directory / "plate_boundaries_bird_paraview.txt", (0.0, 1.0, 1.0), 4),
    )
    for _, path, _, _ in overlays:
        if not path.is_file():
            raise FileNotFoundError(f"geographic overlay file does not exist: {path}")

    validation = {}
    for name, path, color, point_size in overlays:
        reader = simple.CSVReader(registrationName=path.name, FileName=[str(path)])
        reader.HaveHeaders = 0
        reader.FieldDelimiterCharacters = " \t"
        reader.MergeConsecutiveDelimiters = 1
        reader.DetectNumericColumns = 1
        reader.UpdatePipeline()
        points = simple.TableToPoints(registrationName=name, Input=reader)
        points.XColumn = "Field 0"
        points.YColumn = "Field 1"
        points.ZColumn = "Field 2"
        points.UpdatePipeline()
        point_count = points.GetDataInformation().GetNumberOfPoints()
        if not point_count:
            raise ValueError(f"geographic overlay contains no XYZ points: {path}")
        display = simple.Show(points, render_view)
        display.Representation = "Points"
        display.ColorArrayName = [None, ""]
        display.DiffuseColor = color
        display.AmbientColor = color
        display.PointSize = point_size
        display.Opacity = 0.3
        validation[name] = {"path": str(path), "point_count": point_count}
    return validation


def configure_saved_view(simple, render_view, outer_radius):
    """Match the reference state, scaling the camera distance to the mesh."""
    radius_scale = outer_radius / 6_374_982.485117048
    simple.GetLayout(render_view).SetSize(738, 782)
    render_view.CameraParallelProjection = 0
    render_view.CameraFocalPoint = [0, 0, 0]
    render_view.CameraPosition = [
        radius_scale * value for value in (2423598.25, 16004103.52, 6284981.22)
    ]
    render_view.CameraViewUp = [-0.02449427, -0.36220867, 0.93177514]
    render_view.CameraViewAngle = 30
    render_view.UseColorPaletteForBackground = 0
    render_view.Background = [0.384313725, 0.364705882, 0.352941176]

    lookup_table = simple.GetColorTransferFunction("velocity")
    color_bar = simple.GetScalarBar(lookup_table, render_view)
    color_bar.Orientation = "Vertical"
    color_bar.WindowLocation = "Lower Right Corner"
    color_bar.ScalarBarLength = 0.33
    color_bar.ScalarBarThickness = 16
    color_bar.TitleFontSize = 16
    color_bar.LabelFontSize = 16
    color_bar.TitleColor = SOLID_WHITE
    color_bar.LabelColor = SOLID_WHITE


def main():
    from paraview import simple

    args = _parse_arguments()
    radial_bounds = tuple(float(radius) for radius in RADIAL_BOUNDS)
    longitude_bounds = tuple(float(value) for value in LONGITUDE_BOUNDS)
    solution, boundaries, spheres, glyphs, slices, validation = build_pipeline(
        args.boundary_directory or BOUNDARY_DIRECTORY,
        radial_bounds,
        LOAD_ORIGINAL_SOLUTION,
        SOLUTION_PATH,
        longitude_bounds,
        configured_meshes=BOUNDARY_MESHES if args.boundary_directory is None else None,
    )
    depth_surfaces = load_depth_surfaces(simple, DEPTH_MESHES, glyphs, validation)
    render_view = show_pipeline(
        simple, boundaries, spheres, glyphs, solution, slices, depth_surfaces=depth_surfaces
    )
    if args.overlay_directory is not None:
        validation["geographic_overlays"] = show_geographic_overlays(
            simple, render_view, args.overlay_directory
        )

    configure_saved_view(simple, render_view, max(radial_bounds))

    args.state_file.parent.mkdir(parents=True, exist_ok=True)
    simple.SaveState(str(args.state_file.resolve()))
    validation["state_file"] = str(args.state_file.resolve())

    # The ParaView GUI executes --script without defining __file__.
    script_file = globals().get("__file__")
    script_directory = (
        Path(script_file).resolve().parent if script_file else SCRIPT_DIRECTORY
    )
    png_path = script_directory / "boundary_meshes.png"
    pdf_path = script_directory / "boundary_meshes.pdf"
    simple.Render(render_view)
    simple.SaveScreenshot(str(png_path), render_view)
    simple.ExportView(str(pdf_path), view=render_view)
    validation["png_file"] = str(png_path)
    validation["pdf_file"] = str(pdf_path)

    if args.validation_file is not None:
        args.validation_file.parent.mkdir(parents=True, exist_ok=True)
        args.validation_file.write_text(
            json.dumps(validation, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    print(json.dumps(validation, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
