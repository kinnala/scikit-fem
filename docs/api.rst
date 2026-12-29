==========================
 Detailed API description
==========================

This section contains API documentation for the most commonly used interfaces
of the library.

Module: skfem.mesh
==================

.. automodule:: skfem.mesh

Abstract class: Mesh
--------------------

.. autoclass:: skfem.mesh.Mesh
   :members: load_gmsh, save_gmsh, load_vtk, save_vtk, refined, facets_satisfying, nodes_satisfying, elements_satisfying, edges_satisfying, with_subdomains, with_boundaries, with_paths, boundary_tags, subdomain_tags, path_tags

Class: MeshTri
**************

.. autoclass:: skfem.mesh.MeshTri

.. autoclass:: skfem.mesh.MeshTri1
   :members: __init__, init_symmetric, init_sqsymmetric, init_refdom, init_tensor, init_lshaped, init_circle

.. autoclass:: skfem.mesh.MeshTri2
   :members: init_circle

Class: MeshQuad
***************

.. autoclass:: skfem.mesh.MeshQuad

.. autoclass:: skfem.mesh.MeshQuad1
   :members: __init__, init_refdom, init_tensor, to_meshtri

.. autoclass:: skfem.mesh.MeshQuad2

Class: MeshTet
**************

.. autoclass:: skfem.mesh.MeshTet

.. autoclass:: skfem.mesh.MeshTet1
   :members: __init__, init_refdom, init_tensor, init_ball

.. autoclass:: skfem.mesh.MeshTet2
   :members: init_ball

Class: MeshHex
**************

.. autoclass:: skfem.mesh.MeshHex

.. autoclass:: skfem.mesh.MeshHex1
   :members: __init__, init_tensor, to_meshtet

Class: MeshLine
***************

.. autoclass:: skfem.mesh.MeshLine

.. autoclass:: skfem.mesh.MeshLine1
   :members: __init__

Module: skfem.io
================

The physical groups of Gmsh files and the ``skfem:*`` cell data of VTK files
are the tags of the meshes; see the conventions below.

.. automodule:: skfem.io.gmsh
   :members: load, save

.. automodule:: skfem.io.vtk
   :members: load, save

.. automodule:: skfem.io._common

Module: skfem.assembly
======================

.. automodule:: skfem.assembly

.. autofunction:: skfem.assembly.asm

Abstract class: AbstractBasis
-----------------------------

Subclasses of :class:`~skfem.assembly.basis.AbstractBasis` represent a global
finite element basis evaluated at quadrature points.

.. autoclass:: skfem.assembly.basis.AbstractBasis
   :members: get_dofs, interpolate, interpolate_multiple, project

Class: CellBasis
****************

.. autoclass:: skfem.assembly.Basis

.. autoclass:: skfem.assembly.CellBasis
   :members: __init__, interpolate, interpolate_multiple, project, boundary


Class: FacetBasis
*****************

.. autoclass:: skfem.assembly.FacetBasis
   :members: __init__

Class: InteriorFacetBasis
*************************

.. autoclass:: skfem.assembly.InteriorFacetBasis
   :members: __init__

Class: EdgeBasis
****************

.. autoclass:: skfem.assembly.EdgeBasis
   :members: __init__


Abstract class: Form
--------------------

Class: BilinearForm
*******************

.. autoclass:: skfem.assembly.BilinearForm
   :members: assemble, assemble_blocks, elemental_blocks

Class: LinearForm
*****************

.. autoclass:: skfem.assembly.LinearForm
   :members: assemble, assemble_blocks

Class: Functional
*****************

.. autoclass:: skfem.assembly.Functional
   :members: assemble, elemental

Module: skfem.element
=====================

.. automodule:: skfem.element
   :show-inheritance:

.. autosummary::

    ElementH1
    ElementVector
    ElementHdiv
    ElementHcurl
    ElementGlobal
    ElementDG
    ElementComposite
    ElementTriP1
    ElementTriP2
    ElementTriP3
    ElementTriP4
    ElementTriP
    ElementTriP0
    ElementTriCR
    ElementTriP2B
    ElementTriRT1
    ElementTriRT
    ElementTriMorley
    ElementTri15ParamPlate
    ElementTriArgyris
    ElementTriP1B
    ElementTriHermite
    ElementTriSkeletonP0
    ElementTriSkeletonP1
    ElementTriBDM1
    ElementTriBDM
    ElementTriBubble
    ElementQuad0
    ElementQuad1
    ElementQuad2
    ElementQuadS2
    ElementQuadP
    ElementQuadBFS
    ElementQuadRT1
    ElementQuadDPC
    ElementTetP0
    ElementTetP1
    ElementTetP2
    ElementTetP
    ElementTetRT1
    ElementTetRT2
    ElementTetBDM1
    ElementTetN1
    ElementTetN2
    ElementTetMini
    ElementTetCR
    ElementTetCCR
    ElementTetBubble
    ElementTetMorley
    ElementTetMWX3
    ElementHex0
    ElementHex1
    ElementHex2
    ElementHexS2
    ElementHexDPC
    ElementHexN1
    ElementHexN2
    ElementLineP0
    ElementLineP1
    ElementLineP2
    ElementLinePp
    ElementLineHermite
    ElementLineMini
    ElementLineBubble
   

.. note::

   The element global basis is calculated at quadrature points and stored inside
   :class:`~skfem.element.DiscreteField` objects.
   The different element types precalculate different fields of
   :class:`~skfem.element.DiscreteField`.  E.g., for :math:`H(div)`
   finite elements it is natural to precalculate ``DiscreteField.div``.
   The high order derivatives are created only when using subclasses of
   :class:`~skfem.element.ElementGlobal`.
                 

.. autoclass:: skfem.element.DiscreteField

Module: skfem.utils
===================

Function: solve
---------------

.. autofunction:: skfem.utils.solve

Function: condense
------------------

.. autofunction:: skfem.utils.condense

Function: enforce
-----------------

.. autofunction:: skfem.utils.enforce

Function: solver_direct_fast
----------------------------

.. autofunction:: skfem.utils.solver_direct_fast

Function: solver_direct_scipy
-----------------------------

.. autofunction:: skfem.utils.solver_direct_scipy

Function: solver_petsc
----------------------

.. autofunction:: skfem.utils.solver_petsc

Module: skfem.distributed
=========================

.. automodule:: skfem.distributed

Function: distribute
--------------------

.. autofunction:: skfem.distributed.distribute

Function: allreduce
-------------------

.. autofunction:: skfem.distributed.allreduce

Module: skfem.ad
================

.. automodule:: skfem.ad

Class: NonlinearForm
--------------------

.. autoclass:: skfem.ad.NonlinearForm
   :members: assemble, elemental

Module: skfem.helpers
=====================

.. automodule:: skfem.helpers

.. autofunction:: skfem.helpers.grad

.. autofunction:: skfem.helpers.div

.. autofunction:: skfem.helpers.curl

.. autofunction:: skfem.helpers.d

.. autofunction:: skfem.helpers.dd

.. autofunction:: skfem.helpers.ddd

.. autofunction:: skfem.helpers.dddd

.. autofunction:: skfem.helpers.sym_grad

.. autofunction:: skfem.helpers.dot

.. autofunction:: skfem.helpers.ddot

.. autofunction:: skfem.helpers.dddot

.. autofunction:: skfem.helpers.mul

.. autofunction:: skfem.helpers.trace

.. autofunction:: skfem.helpers.transpose

.. autofunction:: skfem.helpers.prod

.. autofunction:: skfem.helpers.inv

Module: skfem.visuals
=====================

.. autofunction:: skfem.visuals.matplotlib.plot
