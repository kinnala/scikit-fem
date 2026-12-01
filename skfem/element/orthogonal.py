"""Orthogonal polynomials on the reference elements.

The polynomials are used for representing the polynomial spaces of the
elements whose basis is computed from the degrees-of-freedom.  They keep the
linear systems well-conditioned also for higher polynomial degrees.

"""
import numpy as np


def scaled_jacobi(n, a, s, t):
    """Evaluate t ** k P_k^(a, 0)(s / t) for k <= n.

    Returns the values and the derivatives with respect to s and t.  The
    scaled polynomials are polynomials in s and t, homogeneous of degree k.

    """
    P = np.zeros((n + 1,) + np.shape(s))
    Ps, Pt = np.zeros_like(P), np.zeros_like(P)
    P[0] = 1.
    if n > 0:
        P[1] = ((a + 2) * s + a * t) / 2.
        Ps[1] = (a + 2) / 2.
        Pt[1] = a / 2.
    for k in range(2, n + 1):
        # the three-term recurrence of the Jacobi polynomials with b = 0
        c = 2 * k * (k + a) * (2 * k + a - 2)
        c1 = (2 * k + a - 1) * (2 * k + a) * (2 * k + a - 2)
        c2 = (2 * k + a - 1) * a ** 2
        c3 = 2 * (k + a - 1) * (k - 1) * (2 * k + a)
        P[k] = ((c1 * s + c2 * t) * P[k - 1] - c3 * t ** 2 * P[k - 2]) / c
        Ps[k] = (c1 * P[k - 1] + (c1 * s + c2 * t) * Ps[k - 1]
                 - c3 * t ** 2 * Ps[k - 2]) / c
        Pt[k] = (c2 * P[k - 1] + (c1 * s + c2 * t) * Pt[k - 1]
                 - c3 * (2 * t * P[k - 2] + t ** 2 * Pt[k - 2])) / c
    return P, Ps, Pt


def legendre(n, x):
    """Evaluate the shifted Legendre polynomials of degree k <= n on [0, 1],
    normalized in L2(0, 1), and their derivatives."""
    P, Ps, _ = scaled_jacobi(n, 0, 2. * np.asarray(x) - 1., 1. + 0. * x)
    scale = np.sqrt(2. * np.arange(n + 1) + 1.)
    scale = scale.reshape((n + 1,) + (1,) * np.ndim(x))
    return scale * P, 2. * scale * Ps


def dubiner_tri(n, X):
    """Evaluate the Dubiner polynomials of degree at most n on the reference
    triangle.

    Returns the values, the gradients and the degrees.  The polynomials are
    orthogonal in L2 but not normalized.

    """
    x, y = X
    # the collapsed coordinates in the scaled form
    s, t = 2. * x + y - 1., 1. - y
    A, As, At = scaled_jacobi(n, 0, s, t)
    vals, grads, degs = [], [], []
    for d in range(n + 1):
        for i in range(d, -1, -1):
            j = d - i
            B, Bs, _ = scaled_jacobi(j, 2 * i + 1, 2. * y - 1., 1. + 0. * y)
            vals.append(A[i] * B[j])
            grads.append(np.array([2. * As[i] * B[j],
                                   (As[i] - At[i]) * B[j]
                                   + 2. * A[i] * Bs[j]]))
            degs.append(d)
    return np.array(vals), np.array(grads), np.array(degs)


def dubiner_tet(n, X):
    """Evaluate the Dubiner polynomials of degree at most n on the reference
    tetrahedron.

    Returns the values, the gradients and the degrees.  The polynomials are
    orthogonal in L2 but not normalized.

    """
    x, y, z = X
    l0 = 1. - x - y - z
    # the collapsed coordinates in the scaled form
    s1, t1 = x - l0, x + l0            # = 2 x + y + z - 1, 1 - y - z
    s2, t2 = y - (x + l0), 1. - z      # = 2 y + z - 1
    ds1 = np.array([2., 1., 1.])
    dt1 = np.array([0., -1., -1.])
    ds2 = np.array([0., 2., 1.])
    dt2 = np.array([0., 0., -1.])
    A, As, At = scaled_jacobi(n, 0, s1, t1)
    vals, grads, degs = [], [], []
    for d in range(n + 1):
        for i in range(d + 1):
            for j in range(d - i + 1):
                k = d - i - j
                B, Bs, Bt = scaled_jacobi(j, 2 * i + 1, s2, t2)
                C, Cs, _ = scaled_jacobi(k, 2 * i + 2 * j + 2,
                                         2. * z - 1., 1. + 0. * z)
                a, b, c = A[i], B[j], C[k]
                da = [As[i] * ds1[m] + At[i] * dt1[m] for m in range(3)]
                db = [Bs[j] * ds2[m] + Bt[j] * dt2[m] for m in range(3)]
                dc = [0. * z, 0. * z, 2. * Cs[k]]
                vals.append(a * b * c)
                grads.append(np.array([da[m] * b * c + a * db[m] * c
                                       + a * b * dc[m] for m in range(3)]))
                degs.append(d)
    return np.array(vals), np.array(grads), np.array(degs)
