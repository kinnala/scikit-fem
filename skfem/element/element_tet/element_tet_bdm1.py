from .element_tet_rt2 import _ElementTetHdiv


class ElementTetBDM1(_ElementTetHdiv):
    """The lowest order Brezzi-Douglas-Marini element.

    The polynomial space is :math:`P_1^3`.  The DOFs are the moments of the
    normal component against the barycentric coordinates of the vertices on
    the facets.  The basis is computed from an L2 orthonormal basis of the
    polynomial space.

    """

    interior_dofs = 0
    maxdeg = 1
    dofnames = ['u^n', 'u^n', 'u^n']

    # P_1^3
    _deg = 1
    _rt = False

    _transform_params = ()
