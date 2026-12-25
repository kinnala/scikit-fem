"""Visualization using vedo (VTK)."""

import os
import tempfile

import numpy as np

from .data import VisData, sample


def draw(m, **kwargs):
    """Visualize meshes.

    Parameters
    ----------
    m
        A :class:`~skfem.mesh.Mesh` or :class:`~skfem.visuals.data.VisData`.
    kwargs
        Passed to :meth:`~skfem.mesh.Mesh.save_vtk`, e.g., ``point_data``.

    """
    from vedo import Plotter, UnstructuredGrid
    from ..io._common import MESH_TYPES
    if isinstance(m, VisData):
        kwargs = m._fields(kwargs)
        m = m.to_mesh()
    vp = Plotter()
    with tempfile.TemporaryDirectory() as tmp:
        filename = os.path.join(tmp, 'mesh.vtk')
        if type(m) in MESH_TYPES:
            # the tags are added below as point data
            m._replace(_boundaries=None,
                       _subdomains=None,
                       _paths=None).save_vtk(filename, **kwargs)
        else:
            # MeshWedge1 is written by meshio, both due for removal in 14.0.0
            m.save(filename, encode_cell_data=False, **kwargs)
        grid = UnstructuredGrid(filename)
    for name, values in m._encode_point_data().items():
        # high order meshes: the vertices are the first nodes
        padded = np.zeros(grid.npoints)
        padded[:len(values)] = values
        grid.pointdata[name] = padded
    vp += grid.tomesh()
    # save these for further use
    grid.show = lambda: vp.show()
    grid.plotter = vp
    return grid


def plot(basis, z, **kwargs):
    """Plot fields sampled by :func:`skfem.visuals.data.sample`."""
    data = sample(basis, z, nrefs=kwargs.get("nrefs", 1))
    point_data = {k: v for k, v in data.point_data.items()}
    if set(point_data) == {'u'}:
        point_data = {'z': point_data['u']}  # backwards compatibility
    return draw(data.to_mesh(), point_data=point_data)
