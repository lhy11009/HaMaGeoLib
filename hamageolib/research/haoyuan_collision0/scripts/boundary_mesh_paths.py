"""Resolve mesh paths recorded in boundary mesh metadata."""

from pathlib import Path


def resolve_mesh_path(metadata_path, configured_path):
    """Resolve a relative path or recover a moved legacy mesh beside the JSON."""
    mesh_path = Path(configured_path).expanduser()
    if not mesh_path.is_absolute():
        mesh_path = metadata_path.parent / mesh_path
    elif not mesh_path.is_file():
        local_mesh = metadata_path.parent / mesh_path.name
        if local_mesh.is_file():
            mesh_path = local_mesh
    return mesh_path.resolve()
