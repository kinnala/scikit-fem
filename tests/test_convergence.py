import itertools
import unittest

import numpy as np
import pytest

from skfem import BilinearForm, LinearForm, asm, solve, condense
from skfem.models.poisson import laplace
from skfem.helpers import ddot, dd, div, dot
from skfem.element import (
    ElementHex1,
    ElementHex2,
    ElementHexS2,
    ElementLineP1,
    ElementLineP2,
    ElementLineMini,
    ElementTetCR,
    ElementQuad1,
    ElementQuad2,
    ElementQuadS2,
    ElementTetMini,
    ElementTetP1,
    ElementTetP2,
    ElementTriP1B,
    ElementTriP2B,
    ElementTriP1,
    ElementTriP2,
    ElementTriCR,
    ElementTriHermite,
    ElementTetCCR,
    ElementWedge1,
    ElementTriP3,
    ElementTriP4,
    ElementTriP1G,
    ElementTriP2G,
    ElementQuadDPC,
    ElementHexDPC,
    ElementTetMorley,
    ElementTetMWX3,
    ElementTriP,
    ElementTriRT,
    ElementTriBDM,
    ElementDG,
    ElementTetN1,
    ElementTetN2,
    ElementHexN1,
    ElementHexN2,
    ElementTetLagrange,
)
from skfem.assembly import FacetBasis, Basis
from skfem.mesh import (MeshHex, MeshLine, MeshQuad, MeshTet, MeshTri,
                        MeshQuad2, MeshTri2, MeshHex2)


class ConvergenceQ1(unittest.TestCase):

    rateL2 = 2.0
    rateH1 = 1.0
    eps = 0.1

    def do_refined(self, m, itr):
        return m.refined()

    def runTest(self):

        @LinearForm
        def load(v, w):
            x = w.x
            if x.shape[0] == 1:
                return (np.sin(np.pi * x[0]) * (np.pi ** 2) * v)
            elif x.shape[0] == 2:
                return (np.sin(np.pi * x[0]) *
                        np.sin(np.pi * x[1]) * (2.0 * np.pi ** 2) * v)
            elif x.shape[0] == 3:
                return (np.sin(np.pi * x[0]) *
                        np.sin(np.pi * x[1]) *
                        np.sin(np.pi * x[2]) * (3.0 * np.pi ** 2) * v)
            else:
                raise Exception("The dimension not supported")

        m = self.mesh
        Nitrs = 3
        L2s = np.zeros(Nitrs)
        H1s = np.zeros(Nitrs)
        hs = np.zeros(Nitrs)

        for itr in range(Nitrs):
            if itr > 0:
                m = self.do_refined(m, itr)
            ib = self.create_basis(m)

            A = asm(laplace, ib)
            b = asm(load, ib)

            D = self.get_bc_nodes(ib)
            x = solve(*condense(A, b, D=D))

            # calculate error
            L2s[itr], H1s[itr] = self.compute_error(m, ib, x)
            hs[itr] = m.param()

        rateL2 = np.polyfit(np.log(hs), np.log(L2s), 1)[0]
        rateH1 = np.polyfit(np.log(hs), np.log(H1s), 1)[0]

        self.assertLess(np.abs(rateL2 - self.rateL2),
                        self.eps,
                        msg='observed L2 rate: {}'.format(rateL2))
        self.assertLess(np.abs(rateH1 - self.rateH1),
                        self.eps,
                        msg='observed H1 rate: {}'.format(rateH1))
        self.assertLess(H1s[-1], 0.34)
        self.assertLess(L2s[-1], 0.0082)

    def get_bc_nodes(self, ib):
        return ib.get_dofs().all('u')

    def compute_error(self, m, basis, U):
        uh, duh, *_ = basis.interpolate(U).astuple
        dx = basis.dx
        x = basis.global_coordinates()

        def u(y):
            if y.shape[0] == 1:
                return np.sin(np.pi * y[0])
            elif y.shape[0] == 2:
                return (np.sin(np.pi * y[0]) *
                        np.sin(np.pi * y[1]))
            elif y.shape[0] == 3:
                return (np.sin(np.pi * y[0]) *
                        np.sin(np.pi * y[1]) *
                        np.sin(np.pi * y[2]))
            else:
                raise Exception("The dimension not supported")

        L2 = np.sqrt(np.sum(np.sum((uh - u(x)) ** 2 * dx, axis=1)))

        def ux(y):
            if y.shape[0] == 1:
                return np.pi * np.cos(np.pi * y[0])
            elif y.shape[0] == 2:
                return np.pi * (np.cos(np.pi * y[0]) *
                                np.sin(np.pi * y[1]))
            elif y.shape[0] == 3:
                return np.pi * (np.cos(np.pi * y[0]) *
                                np.sin(np.pi * y[1]) *
                                np.sin(np.pi * y[2]))
            else:
                raise Exception("The dimension not supported")

        if m.dim() >= 2:
            def uy(y):
                if y.shape[0] == 2:
                    return np.pi * (np.sin(np.pi * y[0]) *
                                    np.cos(np.pi * y[1]))
                elif y.shape[0] == 3:
                    return np.pi * (np.sin(np.pi * y[0]) *
                                    np.cos(np.pi * y[1]) *
                                    np.sin(np.pi * y[2]))
                else:
                    raise Exception("The dimension not supported")

        if m.dim() == 3:
            def uz(y):
                return np.pi * (np.sin(np.pi * y[0]) *
                                np.sin(np.pi * y[1]) *
                                np.cos(np.pi * y[2]))

        if m.dim() == 3:
            H1 = np.sqrt(np.sum(np.sum(((duh[0] - ux(x)) ** 2 +
                                        (duh[1] - uy(x)) ** 2 +
                                        (duh[2] - uz(x)) ** 2) * dx,
                                axis=1)))
        elif m.dim() == 2:
            H1 = np.sqrt(np.sum(np.sum(((duh[0] - ux(x)) ** 2 +
                                        (duh[1] - uy(x)) ** 2) * dx,
                                axis=1)))
        else:
            H1 = np.sqrt(np.sum(np.sum(((duh[0] - ux(x)) ** 2) * dx,
                                axis=1)))

        return L2, H1

    def create_basis(self, m):
        e = ElementQuad1()
        return Basis(m, e)

    def setUp(self):
        self.mesh = MeshQuad().refined(2)


class ConvergenceQ1QuadraticMesh(ConvergenceQ1):

    def setUp(self):
        self.mesh = MeshQuad2().refined(2)


class ConvergenceQ2(ConvergenceQ1):

    rateL2 = 3.0
    rateH1 = 2.0

    def create_basis(self, m):
        e = ElementQuad2()
        return Basis(m, e)

    def setUp(self):
        self.mesh = MeshQuad().refined(2)


class ConvergenceQuadS2(ConvergenceQ2):

    def create_basis(self, m):
        e = ElementQuadS2()
        return Basis(m, e)


class ConvergenceTriP1(ConvergenceQ1):

    def create_basis(self, m):
        e = ElementTriP1()
        return Basis(m, e)

    def setUp(self):
        self.mesh = MeshTri.init_sqsymmetric().refined(2)


class ConvergenceTriP1QuadraticMesh(ConvergenceTriP1):

    def setUp(self):
        self.mesh = MeshTri2.from_mesh(MeshTri.init_sqsymmetric().refined(2))


class ConvergenceTriP1G(ConvergenceTriP1):

    def create_basis(self, m):
        e = ElementTriP1G()
        return Basis(m, e)


class ConvergenceTriP2(ConvergenceTriP1):

    rateL2 = 3.0
    rateH1 = 2.0

    def create_basis(self, m):
        e = ElementTriP2()
        return Basis(m, e)


class ConvergenceTriP2B(ConvergenceTriP2):

    def create_basis(self, m):
        e = ElementTriP2B()
        return Basis(m, e)


class ConvergenceTriP2G(ConvergenceTriP2):

    def create_basis(self, m):
        e = ElementTriP2G()
        return Basis(m, e)


class ConvergenceTriP3(ConvergenceTriP1):

    rateL2 = 4.0
    rateH1 = 3.0

    def create_basis(self, m):
        e = ElementTriP3()
        return Basis(m, e)


class ConvergenceTriP4(ConvergenceTriP1):

    rateL2 = 5.0
    rateH1 = 4.0

    def create_basis(self, m):
        e = ElementTriP4()
        return Basis(m, e)


class ConvergenceTriHermite(ConvergenceTriP1):

    rateL2 = 4.0
    rateH1 = 3.0
    eps = 0.15

    def create_basis(self, m):
        e = ElementTriHermite()
        return Basis(m, e)

    def get_bc_nodes(self, ib):
        return np.concatenate((
            ib.get_dofs().all('u'),
            ib.get_dofs(lambda x: x[0] == 0).all('u_y'),
            ib.get_dofs(lambda x: x[0] == 1).all('u_y'),
            ib.get_dofs(lambda x: x[1] == 0).all('u_x'),
            ib.get_dofs(lambda x: x[1] == 1).all('u_x'),
        ))

    def setUp(self):
        self.mesh = MeshTri.init_symmetric().refined(2)


class ConvergenceTriCR(ConvergenceTriP1):

    rateL2 = 2.0
    rateH1 = 1.0

    def create_basis(self, m):
        e = ElementTriCR()
        return Basis(m, e)


class ConvergenceTriCCR(ConvergenceTriP1):

    rateL2 = 3.0
    rateH1 = 2.0

    def create_basis(self, m):
        e = ElementTriP2B()
        return Basis(m, e)


class ConvergenceWedge1(ConvergenceTriP1):

    rateL2 = 1.85
    rateH1 = 1.0

    def do_refined(self, m, itr):
        return (MeshLine(np.linspace(0, 1, 2 ** (itr + 2)))
                * MeshTri().refined(itr + 2))

    def create_basis(self, m):
        e = ElementWedge1()
        return Basis(m, e)

    def setUp(self):
        self.mesh = self.do_refined(None, -1)


class ConvergenceTriMini(ConvergenceTriP1):

    def create_basis(self, m):
        e = ElementTriP1B()
        return Basis(m, e)


class ConvergenceHex1(ConvergenceQ1):

    rateL2 = 2.0
    rateH1 = 1.0
    eps = 0.11

    def create_basis(self, m):
        e = ElementHex1()
        return Basis(m, e)

    def setUp(self):
        self.mesh = MeshHex().refined(2)


class ConvergenceHex1QuadraticMesh(ConvergenceHex1):

    def setUp(self):
        self.mesh = MeshHex2().refined(1)


class ConvergenceHexSplitTet1(ConvergenceQ1):

    rateL2 = 2.0
    rateH1 = 1.0
    eps = 0.18

    def create_basis(self, m):
        e = ElementTetP1()
        return Basis(m, e)

    def setUp(self):
        self.mesh = MeshHex().refined(2).to_meshtet()


class ConvergenceHexS2(ConvergenceQ1):

    rateL2 = 3.05
    rateH1 = 2.21
    eps = 0.02

    def create_basis(self, m):
        e = ElementHexS2()
        return Basis(m, e)

    def setUp(self):
        self.mesh = MeshHex().refined(1)


class ConvergenceHex2(ConvergenceHexS2):

    rateL2 = 2.92
    rateH1 = 2.01

    def create_basis(self, m):
        e = ElementHex2()
        return Basis(m, e)


class ConvergenceTetP1(ConvergenceQ1):

    rateL2 = 2.0
    rateH1 = 1.0
    eps = 0.13

    def create_basis(self, m):
        e = ElementTetP1()
        return Basis(m, e)

    def setUp(self):
        self.mesh = MeshTet().refined(2)


class ConvergenceTetCR(ConvergenceTetP1):

    rateL2 = 2.1
    rateH1 = 1.2

    def create_basis(self, m):
        e = ElementTetCR()
        return Basis(m, e)

    def setUp(self):
        self.mesh = MeshTet().refined()


class ConvergenceTetCCR(ConvergenceTetP1):

    rateL2 = 2.9
    rateH1 = 1.9

    def create_basis(self, m):
        e = ElementTetCCR()
        return Basis(m, e)

    def setUp(self):
        self.mesh = MeshTet().refined(1)


class ConvergenceTetP2(ConvergenceTetP1):

    rateL2 = 3.23
    rateH1 = 1.94
    eps = 0.01

    def create_basis(self, m):
        e = ElementTetP2()
        return Basis(m, e)

    def setUp(self):
        self.mesh = MeshTet().refined(1)


class ConvergenceTetMini(ConvergenceTetP1):

    def create_basis(self, m):
        e = ElementTetMini()
        return Basis(m, e, intorder=3)


class ConvergenceLineP1(ConvergenceQ1):

    def create_basis(self, m):
        e = ElementLineP1()
        return Basis(m, e)

    def setUp(self):
        self.mesh = MeshLine().refined(3)


class ConvergenceLineP2(ConvergenceQ1):

    rateL2 = 3.0
    rateH1 = 2.0

    def create_basis(self, m):
        e = ElementLineP2()
        return Basis(m, e)

    def setUp(self):
        self.mesh = MeshLine().refined(3)


class ConvergenceLineMini(ConvergenceLineP2):

    def create_basis(self, m):
        e = ElementLineMini()
        return Basis(m, e)


class FacetConvergenceTetP2(unittest.TestCase):
    """Test second order tetrahedral element and facet
    assembly."""
    case = (MeshTet, ElementTetP2)
    limits = (1.9, 2.2)
    preref = 1

    def runTest(self):

        dudv = laplace

        @BilinearForm
        def uv(u, v, w):
            return u * v

        def F(x, y, z):
            return 2 * x ** 2 + 2 * y ** 2 - 6 * x * y * z

        @LinearForm
        def fv(v, w):
            return F(*w.x) * v

        def G(x, y, z):
            eps = 1e-6

            def circa(a, b):
                return (a - b < eps) * (a - b > -eps)

            return (circa(x, 1) * (3 - 3 * y ** 2 + 2 * y * z ** 3) +
                    circa(x, 0) * (-y * z ** 3) +
                    circa(y, 1) * (1 + x - 3 * x ** 2 + 2 * x * z ** 3) +
                    circa(y, 0) * (1 + x - x * z ** 3) +
                    circa(z, 1) * (1 + x + 4 * x * y - x ** 2 * y ** 2) +
                    circa(z, 0) * (1 + x - x ** 2 * y ** 2))

        @LinearForm
        def gv(v, w):
            return G(*w.x) * v

        hs = np.array([])
        H1err = np.array([])
        L2err = np.array([])

        for itr in range(0, 3):
            m = self.case[0]().refined(self.preref + itr)

            ib = Basis(m, self.case[1]())
            fb = FacetBasis(m, self.case[1]())

            A = asm(dudv, ib)
            f = asm(fv, ib)

            B = asm(uv, fb)
            g = asm(gv, fb)

            u = solve(A + B, f + g)

            L2, H1 = self.compute_error(m, ib, u)
            hs = np.append(hs, m.param())
            L2err = np.append(L2err, L2)
            H1err = np.append(H1err, H1)

        pfit = np.polyfit(np.log10(hs),
                          np.log10(np.sqrt(L2err ** 2 + H1err ** 2)), 1)
        self.assertGreater(pfit[0], self.limits[0])
        self.assertLess(pfit[0], self.limits[1])
        self.assertLess(H1err[-1], 0.08)
        self.assertLess(L2err[-1], 0.005)

    def compute_error(self, m, basis, U):
        uh, duh, *_ = basis.interpolate(U).astuple
        dx = basis.dx
        x = np.asarray(basis.global_coordinates())

        def u(x):
            return 1 + x[0] - x[0] ** 2 * x[1] ** 2 + x[0] * x[1] * x[2] ** 3

        def ux(x):
            return 1 - 2 * x[0] * x[1] ** 2 + x[1] * x[2] ** 3

        def uy(x):
            return -2 * x[0] ** 2 * x[1] + x[0] * x[2] ** 3

        def uz(x):
            return 3 * x[0] * x[1] * x[2] ** 2

        L2 = np.sqrt(np.sum((uh - u(x)) ** 2 * dx))

        if x.shape[0] == 3:
            H1 = np.sqrt(np.sum(np.sum(((duh[0] - ux(x)) ** 2 +
                                        (duh[1] - uy(x)) ** 2 +
                                        (duh[2] - uz(x)) ** 2) * dx, axis=1)))
        elif x.shape[0] == 2:
            H1 = np.sqrt(np.sum(np.sum(((duh[0] - ux(x)) ** 2 +
                                        (duh[1] - uy(x)) ** 2) * dx, axis=1)))
        else:
            H1 = np.sqrt(np.sum(np.sum(((duh[0] - ux(x)) ** 2) * dx, axis=1)))

        return L2, H1


class FacetConvergenceHex1(FacetConvergenceTetP2):

    case = (MeshHex, ElementHex1)
    limits = (0.9, 1.1)
    preref = 2


class FacetConvergenceHexS2(FacetConvergenceTetP2):

    case = (MeshHex, ElementHexS2)
    limits = (1.9, 2.2)
    preref = 1


class FacetConvergenceTetP1(FacetConvergenceTetP2):

    case = (MeshTet, ElementTetP1)
    limits = (0.9, 1.1)
    preref = 2
    
   
@pytest.mark.parametrize(
    "mesh,e,rate",
    [
        (MeshQuad().refined(1), ElementQuadDPC(1), 2.),
        (MeshQuad().refined(1), ElementQuadDPC(2), 3.),
        (MeshHex().refined(1), ElementHexDPC(1), 2.),
    ]
)
def test_convergence_dpc_projection(mesh, e, rate):
    """L2 projection of a smooth function to dPc."""

    def fun(x):
        return np.prod(np.sin(np.pi * x), axis=0)

    hs, L2s = [], []
    m = mesh
    for itr in range(3):
        if itr > 0:
            m = m.refined()
        basis = Basis(m, e)
        y = basis.project(fun)
        X = np.asarray(basis.global_coordinates())
        L2s.append(np.sqrt(np.sum((np.asarray(basis.interpolate(y))
                                   - fun(X)) ** 2 * basis.dx)))
        hs.append(m.param())

    assert abs(np.polyfit(np.log(hs), np.log(L2s), 1)[0] - rate) < .1


def _dsines(x, alpha):
    """Derivative of the product of sin(pi x_i) with multi-index alpha."""
    return np.prod([np.pi ** a * np.sin(np.pi * x[i] + a * np.pi / 2)
                    for i, a in enumerate(alpha)], axis=0)


def _seminorm_error(basis, field, order):
    """Broken seminorm error against the product of sines."""
    X = np.asarray(basis.global_coordinates())
    err = 0.
    for ix in itertools.product(range(X.shape[0]), repeat=order):
        alpha = np.bincount(np.array(ix, dtype=int), minlength=X.shape[0])
        err = err + (np.asarray(field)[ix] - _dsines(X, alpha)) ** 2
    return np.sqrt(np.sum(err * basis.dx))


def test_convergence_tet_morley():
    """Simply supported biharmonic problem in the unit cube."""

    @BilinearForm
    def bilinf(u, v, w):
        return ddot(dd(u), dd(v))

    @LinearForm
    def linf(v, w):
        return 9. * np.pi ** 4 * _dsines(w.x, (0, 0, 0)) * v

    hs, L2s, H2s = [], [], []
    for n in [1, 2, 3]:
        m = MeshTet().refined(n)
        basis = Basis(m, ElementTetMorley())
        x = solve(*condense(bilinf.assemble(basis),
                            linf.assemble(basis),
                            D=basis.get_dofs().all('u')))
        u = basis.interpolate(x)
        L2s.append(_seminorm_error(basis, u, 0))
        H2s.append(_seminorm_error(basis, u.hess, 2))
        hs.append(m.param())

    # the meshes are coarse and the rates still slightly above asymptotic
    assert abs(np.polyfit(np.log(hs), np.log(H2s), 1)[0] - 1.) < .15
    assert abs(np.polyfit(np.log(hs), np.log(L2s), 1)[0] - 2.) < .15


def test_convergence_tet_mwx3():
    """Sixth order problem in the unit cube."""

    @BilinearForm
    def bilinf(u, v, w):
        return np.einsum('ijk...,ijk...', u.grad3, v.grad3)

    @LinearForm
    def linf(v, w):
        return 27. * np.pi ** 6 * _dsines(w.x, (0, 0, 0)) * v

    hs, H3s = [], []
    for n in [1, 2]:
        m = MeshTet().refined(n)
        basis = Basis(m, ElementTetMWX3())
        # the exact solution and its second normal derivative vanish on the
        # boundary
        x = solve(*condense(bilinf.assemble(basis),
                            linf.assemble(basis),
                            D=basis.get_dofs().all(['u', 'u_nn'])))
        H3s.append(_seminorm_error(basis, basis.interpolate(x).grad3, 3))
        hs.append(m.param())

    # only two meshes are used to keep the test fast
    assert abs(np.log(H3s[1] / H3s[0]) / np.log(hs[1] / hs[0]) - 1.) < .3


@pytest.mark.parametrize(
    "elem,p,nrefs,rates",
    [
        (ElementTriRT, 3, [1, 2, 3], (3, 3, 3)),
        (ElementTriRT, 4, [0, 1, 2], (4, 4, 4)),
        # the flux converges one order higher than with ElementTriRT
        (ElementTriBDM, 2, [1, 2, 3], (3, 2, 2)),
        (ElementTriBDM, 3, [1, 2, 3], (4, 3, 3)),
    ]
)
def test_convergence_tri_rt(elem, p, nrefs, rates):
    """Mixed Poisson with the H(div) elements of degree p."""

    def exact(x):
        return np.sin(np.pi * x[0]) * np.sin(np.pi * x[1])

    @BilinearForm
    def mixed(sig, u, tau, v, w):
        return dot(sig, tau) - div(tau) * u - div(sig) * v

    @LinearForm
    def load(tau, v, w):
        return -2. * np.pi ** 2 * exact(w.x) * v

    hs, errs = [], []
    for n in nrefs:
        m = MeshTri().refined(n)
        basis = Basis(m, elem(p) * ElementDG(ElementTriP(p - 1)),
                      intorder=2 * p + 2)
        x = solve(mixed.assemble(basis), load.assemble(basis))
        sig, u = basis.interpolate(x)
        X = np.asarray(basis.global_coordinates())
        # sigma = -grad u and div sigma = 2 pi^2 u
        gradu = np.pi * np.array([np.cos(np.pi * X[0]) * np.sin(np.pi * X[1]),
                                  np.sin(np.pi * X[0]) * np.cos(np.pi * X[1])])
        errs.append([
            np.sqrt(np.sum(np.sum((np.asarray(sig) + gradu) ** 2, axis=0)
                           * basis.dx)),
            np.sqrt(np.sum((np.asarray(u) - exact(X)) ** 2 * basis.dx)),
            np.sqrt(np.sum((np.asarray(sig.div)
                            - 2. * np.pi ** 2 * exact(X)) ** 2 * basis.dx)),
        ])
        hs.append(m.param())

    for err, rate in zip(np.array(errs).T, rates):
        assert abs(np.polyfit(np.log(hs), np.log(err), 1)[0] - rate) < .15


@pytest.mark.parametrize(
    "mesh,elem,nrefs,rates",
    [
        (MeshTet, ElementTetN1, [1, 2, 3], (1., 1.)),
        (MeshTet, ElementTetN2, [1, 2, 3], (2., 2.)),
        # the L2 error superconverges on uniform meshes of cubes
        (MeshHex, ElementHexN1, [1, 2, 3], (2., 1.)),
        (MeshHex, ElementHexN2, [1, 2], (3., 2.)),
    ]
)
def test_convergence_hcurl_3d(mesh, elem, nrefs, rates):
    """The problem curl curl u + u = f with zero tangential trace."""

    def exact(x):
        s = np.sin(np.pi * x)
        return np.array([s[1] * s[2], s[0] * s[2], s[0] * s[1]])

    def exact_curl(x):
        s, c = np.sin(np.pi * x), np.cos(np.pi * x)
        return np.pi * np.array([s[0] * c[1] - s[0] * c[2],
                                 s[1] * c[2] - c[0] * s[1],
                                 c[0] * s[2] - c[1] * s[2]])

    @BilinearForm
    def bilinf(u, v, w):
        return dot(u.curl, v.curl) + dot(u, v)

    @LinearForm
    def linf(v, w):
        # exact is divergence-free so that curl curl u = 2 pi^2 u
        return (2. * np.pi ** 2 + 1.) * dot(exact(w.x), v)

    hs, errs = [], []
    for n in nrefs:
        m = mesh().refined(n)
        basis = Basis(m, elem())
        x = solve(*condense(bilinf.assemble(basis),
                            linf.assemble(basis),
                            D=basis.get_dofs()))
        u = basis.interpolate(x)
        X = np.asarray(basis.global_coordinates())
        errs.append([
            np.sqrt(np.sum(np.sum((np.asarray(u) - exact(X)) ** 2, axis=0)
                           * basis.dx)),
            np.sqrt(np.sum(np.sum((np.asarray(u.curl) - exact_curl(X)) ** 2,
                                  axis=0) * basis.dx)),
        ])
        # the longest edge is not halved in the refinement of tetrahedra
        hs.append(np.mean(np.linalg.norm(m.p[:, m.edges[0]]
                                         - m.p[:, m.edges[1]], axis=0)))

    for err, rate in zip(np.array(errs).T, rates):
        assert abs(np.polyfit(np.log(hs), np.log(err), 1)[0] - rate) < .2


@pytest.mark.parametrize("p", [2, 3])
def test_convergence_tet_lagrange(p):
    """Poisson with the tetrahedral elements of degree p."""

    def exact(x):
        return np.prod(np.sin(np.pi * x), axis=0)

    @LinearForm
    def load(v, w):
        return 3. * np.pi ** 2 * exact(w.x) * v

    hs, L2s = [], []
    for n in [1, 2, 3]:
        m = MeshTet().refined(n)
        basis = Basis(m, ElementTetLagrange(p))
        x = solve(*condense(laplace.assemble(basis),
                            load.assemble(basis),
                            D=basis.get_dofs()))
        X = np.asarray(basis.global_coordinates())
        L2s.append(np.sqrt(np.sum((np.asarray(basis.interpolate(x))
                                   - exact(X)) ** 2 * basis.dx)))
        # the longest edge is not halved in the refinement of tetrahedra
        hs.append(np.mean(np.linalg.norm(m.p[:, m.edges[0]]
                                         - m.p[:, m.edges[1]], axis=0)))

    assert abs(np.polyfit(np.log(hs), np.log(L2s), 1)[0] - (p + 1)) < .3
