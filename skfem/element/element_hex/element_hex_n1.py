import numpy as np

from ..element_hcurl import ElementHcurl
from ...refdom import RefHex


class ElementHexN1(ElementHcurl):
    """The lowest order Nédélec element."""

    edge_dofs = 1
    maxdeg = 2
    dofnames = ['u^t']
    refdom = RefHex
    doflocs = np.array([RefHex.p[:, e].mean(axis=1) for e in RefHex.edges])

    _transform_params = ()

    def lbasis(self, X, i):
        if i < 0 or i >= 12:
            self._index_error()
        a, b = RefHex.edges[i]
        pa, pb = RefHex.p[:, a], RefHex.p[:, b]
        # the edge is parallel to the axis d
        d = int(np.nonzero(pa != pb)[0][0])
        sign = 1. if pb[d] > pa[d] else -1.
        # bilinear function in the other coordinates, one on the edge
        f, df = 1. + 0. * X[0], [0. * X[0]] * 3
        for c in range(3):
            if c == d:
                continue
            L = X[c] if pa[c] == 1. else 1. - X[c]
            dL = 1. if pa[c] == 1. else -1.
            df = [df[k] * L + (f * dL if k == c else 0.) for k in range(3)]
            f = f * L
        phi = np.zeros((3,) + X[0].shape)
        phi[d] = sign * f
        # curl of f e_d is grad f x e_d
        e = np.zeros(3)
        e[d] = sign
        grad = np.array(df)
        curl = np.array([grad[1] * e[2] - grad[2] * e[1],
                         grad[2] * e[0] - grad[0] * e[2],
                         grad[0] * e[1] - grad[1] * e[0]])
        return phi, curl
