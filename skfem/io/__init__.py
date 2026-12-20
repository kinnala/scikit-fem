"""Mesh input and output.

:mod:`skfem.io.gmsh` and :mod:`skfem.io.vtk` read and write Gmsh and VTK
files without external dependencies; see :meth:`skfem.mesh.Mesh.load_gmsh`,
:meth:`skfem.mesh.Mesh.save_gmsh`, :meth:`skfem.mesh.Mesh.load_vtk` and
:meth:`skfem.mesh.Mesh.save_vtk`.  :mod:`skfem.io.meshio` is deprecated.

"""

from .meshio import from_meshio  # noqa
