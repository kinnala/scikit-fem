r"""This module performs the finite element assembly. The basic workflow is the
following:

1. Initialize :class:`~skfem.mesh.Mesh` and :class:`~skfem.element.Element`.

>>> import skfem as fem
>>> m = fem.MeshTri()
>>> e = fem.ElementTriP1()
>>> m
<skfem MeshTri1 object>
  Number of elements: 2
  Number of vertices: 4
  Number of nodes: 4

2. Create :class:`~skfem.assembly.CellBasis` or
   :class:`~skfem.assembly.FacetBasis` objects.

>>> basis = fem.CellBasis(m, e)

3. Define the forms using :class:`~skfem.assembly.BilinearForm`,
   :class:`~skfem.assembly.LinearForm`, or
   :class:`~skfem.assembly.Functional`.

>>> form_a = fem.BilinearForm(lambda u, v, w: u * v)
>>> form_l = fem.LinearForm(lambda v, w: w.x[0] ** 2 * v)

Mathematically the above forms are

.. math::

    a(u,v) = \int_\Omega u v \,\mathrm{d}x
    \quad \mathrm{and} \quad
    l(v) = \int_\Omega x^2v \,\mathrm{d}x.

4. Create the matrices/vectors using
   :meth:`~skfem.assembly.BilinearForm.assemble`.

>>> A = form_a.assemble(basis)
>>> b = form_l.assemble(basis)
>>> A.toarray()
array([[0.08333333, 0.04166667, 0.04166667, 0.        ],
       [0.04166667, 0.16666667, 0.08333333, 0.04166667],
       [0.04166667, 0.08333333, 0.16666667, 0.04166667],
       [0.        , 0.04166667, 0.04166667, 0.08333333]])
>>> b
array([0.0162037 , 0.15046296, 0.06712963, 0.09953704])

"""
import logging
from typing import Any
from itertools import product

from .basis import (Basis, CellBasis, FacetBasis, InteriorFacetBasis,
                    EdgeBasis, SkeletonBasis)
# removed names, kept importable for their migration messages
from .basis import ExteriorFacetBasis  # noqa: F401
# deprecated aliases, warn on instantiation
from .basis import InteriorBasis, BoundaryFacetBasis
from .dofs import Dofs, DofsView
from .form import Form, TrilinearForm, BilinearForm, LinearForm, Functional


logger = logging.getLogger(__name__)


def _sum(blocks):
    out = sum(blocks)
    assert not isinstance(out, int)
    return out.todefault()


def asm(form: Form,
        *args,
        to=_sum,
        **kwargs) -> Any:
    """Perform finite element assembly.

    A shorthand for :meth:`skfem.assembly.Form.assemble` which, in addition,
    supports assembling multiple bases at once and summing the result.

    """
    if not isinstance(form, Form) and callable(form):
        # wrap the function
        nargs = form.__code__.co_argcount
        wrapper = [
            Functional,
            LinearForm,
            BilinearForm,
            TrilinearForm,
        ][nargs - 1]
        form = wrapper(form)

    assert form.form is not None
    logger.info("Assembling '{}'.".format(form.form.__name__))
    nargs = [[arg] if not isinstance(arg, list) else arg for arg in args]
    blocks = map(lambda a: form._coo_data(*a[1], idx=a[0], **kwargs),
                 zip(product(*(range(len(x)) for x in nargs)),
                     product(*nargs)))
    dofs = (form._distributed_dofs(*[b for arg in nargs for b in arg])
            if to is _sum else None)
    if dofs is not None:
        # basis on a distributed mesh, see skfem.distributed
        retval = sum(blocks)._todistributed(dofs)
    else:
        retval = to(blocks)
    logger.info("Assembling finished.")
    return retval


__all__ = [
    "asm",
    "Basis",
    "CellBasis",
    "FacetBasis",
    "InteriorFacetBasis",
    "EdgeBasis",
    "SkeletonBasis",
    "InteriorBasis",
    "BoundaryFacetBasis",
    "Dofs",
    "DofsView",
    "TrilinearForm",
    "BilinearForm",
    "LinearForm",
    "Functional",
]
