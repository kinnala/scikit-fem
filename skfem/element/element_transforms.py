"""Orient the DOFs of the edges and the facets.

The DOFs of an edge or a facet may depend on the order of its vertices, e.g.,
the point values at several points or the moments against polynomials of a
parameter along the entity.  The global DOFs are defined using the vertices
ordered by their global indices.  For each order of the vertices, the basis
functions of the entity are transformed by a matrix ``T`` so that their DOFs
are those of the global order.

An element defines ``_entity_dof_matrix(kind, vertices, basis)`` which
evaluates the DOFs of an entity, given the order of its vertices, for the
given basis functions.  Then ``T = (A_s^{-1} G)^T`` where ``A_s`` are the
DOFs of the entity evaluated for its basis functions in the given order of
the vertices and ``G`` are the DOFs of the first entity of the same kind
evaluated for its basis functions in the reference order.  Hence, the DOFs
of the transformed basis functions are the same for all entities, e.g., the
normal fluxes are 1 although the normals given by the order of the vertices
point outwards on some facets of the reference element and inwards on the
others.  The DOFs of an entity must vanish for the other basis functions,
see ``check_transforms``.

The transformations of an entity are computed when they are first needed,
once per element or once per type and ``_transform_params``.  They are
classified: the transformations of a reversed edge which only change signs
or permute the basis functions are applied without combining several basis
functions.

"""
import itertools
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss, legval


def edge_moments(elem, vertices, basis, n, value, shift=0, evaluate=None):
    """Evaluate the moments of an edge.

    The moments are the integrals of ``value(phi, dphi, t)`` against the
    Legendre polynomials of degree ``shift, ..., shift + n - 1`` of the
    parameter from ``vertices[0]`` to ``vertices[1]`` where ``t`` is the
    corresponding tangent.  The functions are evaluated using
    ``evaluate(X, k)``, by default ``elem.lbasis``.

    """
    evaluate = elem.lbasis if evaluate is None else evaluate
    w0, w1 = (elem.refdom.p[:, v] for v in vertices)
    s, L = _gauss_legendre(elem.maxdeg + n + shift + 1, shift + n)
    X = w0[:, None] + (w1 - w0)[:, None] * s
    F = np.array([value(*evaluate(X, i)[:2], w1 - w0) for i in basis])
    return L[shift:] @ F.T


@lru_cache(maxsize=None)
def _gauss_legendre(npoints, n):
    """Gauss-Legendre points on [0, 1] and the Legendre polynomials of
    degree < n multiplied by the weights."""
    s, ws = leggauss(npoints)
    s, ws = (s + 1.) / 2., ws / 2.
    L = np.array([legval(2. * s - 1., np.eye(j + 1)[j]) * ws
                  for j in range(n)])
    s.flags.writeable = False
    L.flags.writeable = False
    return s, L


@lru_cache(maxsize=None)
def _entity_quadrature(nverts, order):
    """A quadrature rule on the reference segment, triangle or square with
    the weights summing to one."""
    from ..quadrature import get_quadrature
    from ..refdom import RefTri, RefQuad
    if nverts == 2:
        s, w = _gauss_legendre(order // 2 + 1, 1)
        Y, W = s[None, :], w[0]
    else:
        Y, W = get_quadrature(RefTri if nverts == 3 else RefQuad, order)
        W = W / np.sum(W)
    Y.flags.writeable = False
    W.flags.writeable = False
    return Y, W


def lattice_points(refdom, vertices, p):
    """The points of the equispaced lattice of order ``p`` in the interior of
    an edge, a triangle or a tetrahedron, ordered using the given order of
    its vertices."""
    w = [refdom.p[:, v] for v in vertices]
    if len(vertices) == 2:
        return [w[0] + k / p * (w[1] - w[0]) for k in range(1, p)]
    if len(vertices) == 3:
        return [w[0] + i / p * (w[1] - w[0]) + j / p * (w[2] - w[0])
                for i in range(1, p) for j in range(1, p - i)]
    return [w[0] + i / p * (w[1] - w[0]) + j / p * (w[2] - w[0])
            + k / p * (w[3] - w[0])
            for i in range(1, p) for j in range(1, p - i)
            for k in range(1, p - i - j)]


def point_values(elem, points, basis, evaluate=None):
    """Evaluate the values at the given points, shape (number of points,
    number of functions)."""
    evaluate = elem.lbasis if evaluate is None else evaluate
    X = np.array(points).T
    return np.array([evaluate(X, i)[0] for i in basis]).T


def lattice_values(elem, vertices, basis, p, evaluate=None):
    """Evaluate the values at the points of the equispaced lattice of order
    ``p`` in the interior of an entity, see ``lattice_points``."""
    return point_values(elem, lattice_points(elem.refdom, vertices, p),
                        basis, evaluate)


def face_tangential_moments(elem, vertices, basis, n, evaluate=None):
    """Evaluate the moments of the tangential components of a face.

    On a triangle, the DOFs are the means of the tangential components in
    the directions of the edges from ``vertices[0]``.  On a quadrilateral,
    the tangential component in the direction of each of the two edges from
    ``vertices[0]`` is tested against the Legendre polynomials of degree
    less than ``n / 2`` of the parameter in the same direction.

    """
    from ..quadrature import get_quadrature
    from ..refdom import RefTri
    evaluate = elem.lbasis if evaluate is None else evaluate
    w0 = elem.refdom.p[:, vertices[0]]
    T = entity_tangents(elem.refdom, vertices)
    if len(vertices) == 3:
        Y, W = get_quadrature(RefTri, 2 * elem.maxdeg + 2)
        W = W / np.sum(W)
        X = w0[:, None] + T @ Y
        F = np.array([evaluate(X, i)[0] for i in basis])
        return np.array([np.einsum('i,kiq->kq', t, F) @ W for t in T.T])
    s, L = _gauss_legendre(elem.maxdeg + 2, n // 2)
    s1, s2 = (a.flatten() for a in np.meshgrid(s, s))
    w = L[0].flatten()
    W = np.outer(w, w).flatten()
    X = w0[:, None] + T @ np.array([s1, s2])
    F = np.array([evaluate(X, i)[0] for i in basis])
    rows = []
    # the tangential component in the direction of each edge is tested
    # against polynomials of the coordinate in the same direction
    for t, coord in zip(T.T, (s1, s2)):
        ut = np.einsum('i,kiq->kq', t, F)
        for j in range(n // 2):
            rows.append(ut @ (legval(2. * coord - 1., np.eye(j + 1)[j])
                              * W))
    return np.array(rows)


def interior_moments(elem, tests, order, basis, evaluate=None):
    """Evaluate the moments against the vector valued test functions
    ``tests(X)`` in the interior."""
    from ..quadrature import get_quadrature
    evaluate = elem.lbasis if evaluate is None else evaluate
    X, W = get_quadrature(elem.refdom, order)
    F = np.array([evaluate(X, i)[0] for i in basis])
    return np.array([np.einsum('kiq,iq->kq', F, q) @ W for q in tests(X)])


def entity_tangents(refdom, vertices):
    """The tangents of an edge or a face given the order of its vertices,
    i.e. the columns of the Jacobian of the map from the reference segment,
    triangle or square."""
    w = refdom.p[:, list(vertices)]
    if len(vertices) == 4:
        # the vertices of a quadrilateral face are in a cycle
        return np.array([w[:, 1] - w[:, 0], w[:, 3] - w[:, 0]]).T
    return (w[:, 1:] - w[:, :1])


def entity_normal(refdom, vertices):
    """The normal of a facet given the order of its vertices; it changes
    sign with the orientation of the vertices."""
    t = entity_tangents(refdom, vertices)
    if t.shape[1] == 1:
        return np.array([t[1, 0], -t[0, 0]])
    return np.cross(t[:, 0], t[:, 1])


def entity_means(elem, vertices, basis, value):
    """Evaluate the means of ``value(phi)`` over an edge or a face, where
    ``phi`` is a basis function at the quadrature points."""
    Y, W = _entity_quadrature(len(vertices), 2 * elem.maxdeg + 2)
    w0 = elem.refdom.p[:, vertices[0]]
    X = w0[:, None] + entity_tangents(elem.refdom, vertices) @ Y
    return np.array([[value(elem.lbasis(X, i)[0]) @ W for i in basis]])


def _states(nverts):
    """Orientations of an entity as the orders of its vertices."""
    if nverts == 4:
        # the symmetries of a square, the vertices are in a cycle
        return [tuple((k0 + d * m) % 4 for m in range(4))
                for k0 in range(4) for d in (1, -1)]
    return list(itertools.permutations(range(nverts)))


def _is_odd(state):
    """Whether an orientation of an entity reverses it."""
    if len(state) == 4:
        return (state[1] - state[0]) % 4 != 1
    return sum(a > b for k, a in enumerate(state)
               for b in state[k + 1:]) % 2 == 1


def _global_state(g):
    """The orientation of an entity given the global indices of its
    vertices, shape (number of vertices, number of elements)."""
    if g.shape[0] == 4:
        k0 = np.argmin(g, axis=0)
        ix = np.arange(g.shape[1])
        d = np.where(g[(k0 + 1) % 4, ix] < g[(k0 - 1) % 4, ix], 1, -1)
        return np.array([(k0 + d * m) % 4 for m in range(4)])
    return np.argsort(g, axis=0)


def _entities(elem):
    """The edges and the facets with DOFs: (kind, index, vertices, local
    indices of the DOFs)."""
    refdom = elem.refdom
    offset = refdom.nnodes * elem.nodal_dofs
    lists = []
    if elem.dim == 3:
        lists.append(('edge', refdom.edges, elem.edge_dofs))
    if elem.dim in (2, 3):
        lists.append(('facet', refdom.facets, elem.facet_dofs))
    out = []
    for kind, entities, ndofs in lists:
        for e, vertices in enumerate(entities):
            if ndofs > 0:
                out.append((kind, e, tuple(vertices),
                            list(range(offset + e * ndofs,
                                       offset + (e + 1) * ndofs))))
        offset += len(entities) * ndofs
    return out


def _locate(elem, i):
    """The entity of the i'th DOF and the index of the DOF in the entity, or
    None if the DOF is not on an edge or a facet."""
    refdom = elem.refdom
    offset = refdom.nnodes * elem.nodal_dofs
    if i < offset:
        return None
    if elem.dim == 3:
        n = refdom.nedges * elem.edge_dofs
        if i < offset + n:
            e, j = divmod(i - offset, elem.edge_dofs)
            return ('edge', e), j
        offset += n
    if elem.dim in (2, 3):
        if i < offset + refdom.nfacets * elem.facet_dofs:
            e, j = divmod(i - offset, elem.facet_dofs)
            return ('facet', e), j
    return None


class _Entity:
    """The transformations of the DOFs of an entity."""

    def __init__(self, elem, kind, vertices, ix, G):
        self.vertices = np.array(vertices)
        self.ix = ix
        # the transformations other than the identity
        self.T = {}
        eye = np.eye(len(ix))
        for state in _states(len(vertices)):
            As = elem._entity_dof_matrix(kind, [vertices[k] for k in state],
                                         ix)
            T = np.linalg.solve(As, G).T
            R = np.round(T)
            if (np.abs(T - R).max() < 1e-10
                    and np.all(np.sum(R != 0, axis=1) == 1)):
                T = R
            if not np.array_equal(T, eye):
                self.T[state] = T
        self.trivial = len(self.T) == 0
        identity = tuple(range(len(vertices)))
        # the signs of each DOF in the orientations which preserve and
        # reverse the entity, if the DOF only changes sign depending on the
        # parity of the orientation
        self.parity = [None] * len(ix)
        for j in range(len(ix)):
            signs = {False: set(), True: set()}
            for state in _states(len(vertices)):
                T = self.T.get(state, eye)
                if np.sum(T[j] != 0) != 1 or abs(T[j, j]) != 1.:
                    break
                signs[_is_odd(state)].add(T[j, j])
            else:
                if len(signs[False]) == 1 and len(signs[True]) == 1:
                    self.parity[j] = (signs[False].pop(), signs[True].pop())
        # (local index, sign) of the basis function used for each DOF of a
        # reversed edge, or None if several basis functions are combined
        self.reversed = None
        if len(vertices) == 2 and identity not in self.T:
            T = self.T.get((1, 0), eye)
            self.reversed = [
                (ix[int(np.nonzero(row)[0][0])], float(row[row != 0][0]))
                if np.sum(row != 0) == 1 and np.all(np.abs(row) <= 1.)
                else None
                for row in T
            ]

    def reverse(self, t):
        """Which elements have the vertices of a 2-vertex entity in the
        reversed order."""
        a, b = self.vertices
        return t[a] > t[b]

    def odd(self, t):
        """Which elements have the vertices of the entity in an orientation
        reversing order."""
        g = t[self.vertices]
        if len(g) == 2:
            return g[0] > g[1]
        if len(g) == 3:
            return (g[0] > g[1]) ^ (g[0] > g[2]) ^ (g[1] > g[2])
        k0 = np.argmin(g, axis=0)
        ix = np.arange(g.shape[1])
        return g[(k0 + 1) % 4, ix] > g[(k0 - 1) % 4, ix]

    def masks(self, t):
        """The orientations of the entity other than the reference order and
        the elements where they appear."""
        if len(self.vertices) == 2:
            reverse = self.reverse(t)
            out = [((1, 0), reverse)] if reverse.any() else []
            if (0, 1) in self.T and not reverse.all():
                out.append(((0, 1), ~reverse))
            return out
        states = _global_state(t[self.vertices])
        out = []
        for state in self.T:
            mask = np.all(states == np.array(state)[:, None], axis=0)
            if mask.any():
                out.append((state, mask))
        return out


# the transformations shared by the elements of the same type and parameters
_shared = {}


def _cache(elem):
    """The transformations computed for the element.

    They are shared by the elements of the same type if the type lists the
    parameters defining the transformations in ``_transform_params``.

    """
    cache = elem.__dict__.get('_entity_transforms')
    if cache is None:
        params = type(elem).__dict__.get('_transform_params')
        if params is None:
            cache = {}
        else:
            key = (type(elem),) + tuple(getattr(elem, p) for p in params)
            cache = _shared.setdefault(key, {})
        elem._entity_transforms = cache
    return cache


def _entity(elem, kind, e):
    """The transformations of an entity, computed once per element."""
    cache = _cache(elem)
    try:
        return cache[(kind, e)]
    except KeyError:
        pass
    for k, f, vertices, ix in _entities(elem):
        if k == kind and kind not in cache:
            # the DOFs of the first entity in the reference order
            cache[kind] = elem._entity_dof_matrix(kind, list(vertices), ix)
        if (k, f) == (kind, e):
            cache[(kind, e)] = _Entity(elem, kind, vertices, ix, cache[kind])
            return cache[(kind, e)]
    raise KeyError((kind, e))


def check_transforms(elem, tol=1e-8):
    """Check that the DOFs of each entity, in any order of its vertices,
    vanish for the basis functions of the other DOFs."""
    nbfun = len(elem.doflocs)
    for kind, e, vertices, ix in _entities(elem):
        for state in _states(len(vertices)):
            A = elem._entity_dof_matrix(kind, [vertices[k] for k in state],
                                        list(range(nbfun)))
            if np.abs(np.delete(A, ix, axis=1)).max() > tol * np.abs(A).max():
                raise ValueError("The DOFs of the {} {} are not invariant "
                                 "under its symmetries.".format(kind, e))


_default = []


def has_transforms(elem):
    """Whether the element defines the DOFs of its entities."""
    if not _default:
        from .element import Element
        _default.append(Element._entity_dof_matrix)
    return type(elem)._entity_dof_matrix is not _default[0]


def oriented_lbasis(elem, mapping, X, i, tind, phi, dphi):
    """Transform the basis function of an edge or a facet so that its DOF
    is defined using the global vertex indices.

    Returns the basis function, its derivative and an optional array of
    signs for each element which must be applied after the mapping.

    """
    if not has_transforms(elem):
        return phi, dphi, None
    loc = _locate(elem, i)
    if loc is None:
        return phi, dphi, None
    (kind, e), j = loc
    t = mapping.mesh.t if tind is None else mapping.mesh.t[:, tind]
    cache = elem.__dict__.get('_entity_transforms')
    ent = None if cache is None else cache.get((kind, e))
    if ent is None:
        ent = _entity(elem, kind, e)
    if ent.trivial:
        return phi, dphi, None
    if ent.parity[j] is not None:
        # only the sign changes
        even, odd_sign = ent.parity[j]
        if even == odd_sign:
            if even == 1.:
                return phi, dphi, None
            return phi, dphi, np.full(t.shape[1], even)
        odd = ent.odd(t)
        if even == 1. and not odd.any():
            return phi, dphi, None
        return phi, dphi, np.where(odd, odd_sign, even)
    if ent.reversed is not None and ent.reversed[j] is not None:
        reverse = ent.reverse(t)
        if not reverse.any():
            return phi, dphi, None
        k, sign = ent.reversed[j]
        phi_r, dphi_r = elem.lbasis(X, k)

        def select(f, f_r):
            if f is None:
                return None
            if X.ndim == 2:
                # evaluate per element
                f, f_r = np.expand_dims(f, -2), np.expand_dims(f_r, -2)
            return np.where(reverse[:, None], sign * f_r, f)

        return select(phi, phi_r), select(dphi, dphi_r), None
    masks = ent.masks(t)
    if len(masks) == 0:
        return phi, dphi, None
    # the coefficients of the entity basis functions for each element
    W = np.zeros((t.shape[1], len(ent.ix)))
    W[:, j] = 1.
    for state, mask in masks:
        W[mask] = ent.T[state][j]
    fields = [elem.lbasis(X, k) for k in ent.ix]
    # with X shared by the elements, the result differs per element
    sub = 'em,m...q->...eq' if X.ndim == 2 else 'em,m...eq->...eq'
    return (np.einsum(sub, W, np.array([f[0] for f in fields])),
            np.einsum(sub, W, np.array([f[1] for f in fields])),
            None)


def signed_permutation(elem, t, i):
    """The basis function used for the i'th DOF in each element and its
    sign, or None if several basis functions are combined."""
    src = np.full(t.shape[1], i, dtype=np.int64)
    mult = np.ones(t.shape[1])
    if not has_transforms(elem):
        return src, mult
    loc = _locate(elem, i)
    if loc is None:
        return src, mult
    ent = _entity(elem, *loc[0])
    if ent.trivial:
        return src, mult
    j = loc[1]
    if ent.parity[j] is not None:
        even, odd_sign = ent.parity[j]
        return src, np.where(ent.odd(t), odd_sign, even)
    for state, mask in ent.masks(t):
        T = ent.T[state]
        nonzero = np.nonzero(T[j])[0]
        if len(nonzero) != 1 or abs(T[j, nonzero[0]]) != 1.:
            return None
        src[mask] = ent.ix[nonzero[0]]
        mult[mask] = T[j, nonzero[0]]
    return src, mult


def dof_sources(elem, mesh):
    """The local DOF of the reference element whose location corresponds to
    each local DOF in each element, or None if they are the same.

    Only the transformations which permute the DOFs, e.g., point values at
    several points, change the locations.

    """
    if not has_transforms(elem):
        return None
    src = None
    nbfun = len(elem.doflocs)
    for kind, e, vertices, ix in _entities(elem):
        ent = _entity(elem, kind, e)
        if ent.trivial or None not in ent.parity:
            # the DOFs only change sign
            continue
        for state, mask in ent.masks(mesh.t):
            T = ent.T[state]
            for j, row in enumerate(T):
                nonzero = np.nonzero(np.abs(row) > 1e-10)[0]
                if len(nonzero) != 1:
                    continue
                k = ix[nonzero[0]]
                if k == ix[j] or np.array_equal(elem.doflocs[ix[j]],
                                                elem.doflocs[k]):
                    continue
                if src is None:
                    src = np.tile(np.arange(nbfun)[:, None],
                                  (1, mesh.t.shape[1]))
                src[ix[j], mask] = k
    return src
