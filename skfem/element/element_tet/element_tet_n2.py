import numpy as np

from ..element_hcurl_moments import ElementHcurlMoments
from ...refdom import RefTet


class ElementTetN2(ElementHcurlMoments):
    """The second order Nédélec element of the first kind.

    The DOFs are the moments of the tangential component against the
    Legendre polynomials of degree one on the edges and the mean values of
    the two tangential components on the faces.

    """

    edge_dofs = 2
    facet_dofs = 2
    maxdeg = 2
    dofnames = ['u^t', 'u^t', 'u^t', 'u^t']
    refdom = RefTet

    def __init__(self):
        self._init()

    def _space(self):
        ix = {m: k for k, m in enumerate(self._monomials)}
        nm = len(self._monomials)
        space = []
        # vector valued linear polynomials
        for m in self._monomials:
            if sum(m) <= 1:
                for c in range(3):
                    v = np.zeros((3, nm))
                    v[c, ix[m]] = 1.
                    space.append(v)
        # x times homogeneous linear vector fields
        cross = []
        for c in range(3):
            for d in range(3):
                q = np.zeros(3)
                q[c] = 1.
                v = np.zeros((3, nm))
                for i in range(3):
                    # (x x q)_i = x_j q_k - x_k q_j with (i, j, k) cyclic
                    j, k = (i + 1) % 3, (i + 2) % 3
                    for a, sign in [(j, q[k]), (k, -q[j])]:
                        if sign != 0.:
                            e = [0, 0, 0]
                            e[a] += 1
                            e[d] += 1
                            v[i, ix[tuple(e)]] += sign
                cross.append(v.flatten())
        # the fields are linearly dependent; take an orthonormal basis
        _, s, vh = np.linalg.svd(np.array(cross))
        rank = int(np.sum(s > 1e-10 * s[0]))
        space += list(vh[:rank].reshape(rank, 3, nm))
        return np.array(space)
