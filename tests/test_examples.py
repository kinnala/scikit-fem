from unittest import TestCase

import numpy as np


class TestEx01(TestCase):

    def runTest(self):
        import docs.examples.ex01 as ex01
        self.assertAlmostEqual(np.max(ex01.x), 0.073657185490792)


class TestEx02(TestCase):

    def runTest(self):
        import docs.examples.ex02 as ex02
        self.assertAlmostEqual(np.max(ex02.x[ex02.basis.nodal_dofs[0]]),
                               0.00033840961095522285)


class TestEx03(TestCase):

    def runTest(self):
        import docs.examples.ex03 as ex03
        self.assertAlmostEqual(ex03.L[0], 0.00418289)


class TestEx04(TestCase):

    def runTest(self):
        import docs.examples.ex04 as ex04
        self.assertAlmostEqual(np.max(ex04.mises1),
                               7.027723337951666)
        self.assertAlmostEqual(np.max(ex04.mises2),
                               6.534041991028261)


class TestEx05(TestCase):

    def runTest(self):
        import docs.examples.ex05 as ex05
        self.assertAlmostEqual(np.max(ex05.x), 0.93570751751091152)


class TestEx06(TestCase):

    def runTest(self):
        import docs.examples.ex06 as ex06
        self.assertAlmostEqual(np.max(ex06.x), 0.073651530833125131)


class TestEx07(TestCase):

    def runTest(self):
        import docs.examples.ex07 as ex07
        self.assertAlmostEqual(np.max(ex07.x), 0.07367139175949584)


class TestEx08(TestCase):

    def runTest(self):
        import docs.examples.ex08 as ex08  # noqa
        # only run the initialization, nothing to test


class TestEx09(TestCase):

    def runTest(self):
        import docs.examples.ex09 as ex09
        self.assertAlmostEqual(np.max(ex09.x), 0.05528520791811886, places=6)


class TestEx10(TestCase):

    def runTest(self):
        import docs.examples.ex10 as ex10
        self.assertAlmostEqual(np.mean(ex10.x), 0.277931521728906)


class TestEx11(TestCase):

    def runTest(self):
        import docs.examples.ex11 as ex11
        u = ex11.u
        ib = ex11.basis
        # since the mesh is symmetric, the mean values should equal to zero
        self.assertAlmostEqual(np.mean(u[ib.nodal_dofs[2, :]]), 0.0)
        self.assertAlmostEqual(np.mean(u[ib.nodal_dofs[1, :]]), 0.0)


class TestEx12(TestCase):

    def runTest(self):
        import docs.examples.ex12 as ex
        self.assertAlmostEqual(ex.area, np.pi, delta=1e-2)
        self.assertAlmostEqual(ex.k, 1 / 8 / np.pi, delta=1e-5)
        self.assertAlmostEqual(ex.k1, 1 / 4 / np.pi, delta=1e-5)


class TestEx13(TestCase):

    def runTest(self):
        import docs.examples.ex13 as ex
        u = ex.u
        A = ex.A
        current = ex.current
        self.assertAlmostEqual(current['ground'],
                               -2 * np.log(2) / np.pi,
                               delta=1e-3)
        self.assertAlmostEqual(u @ A @ u,
                               2 * np.log(2) / np.pi,
                               delta=1e-3)


class TestEx14(TestCase):

    def runTest(self):
        import docs.examples.ex14
        u = docs.examples.ex14.u
        A = docs.examples.ex14.A
        self.assertAlmostEqual(u @ A @ u, 8 / 3, delta=1e-2)


class TestEx15(TestCase):

    def runTest(self):
        import docs.examples.ex15 as ex15
        self.assertTrue(np.max(ex15.x) - 0.1234567 < 1e-5)


class TestEx16(TestCase):

    def runTest(self):
        import docs.examples.ex16 as ex16
        self.assertTrue(np.linalg.norm(np.array([0, 2, 6, 12, 20, 30])
                                       - ex16.ks) < 0.4)
        self.assertTrue(ex16.ks[-1], 30.309720458315521)


class TestEx17(TestCase):

    def runTest(self):
        from docs.examples.ex17 import T0
        self.assertAlmostEqual(*T0.values(), 2)


class TestEx18(TestCase):
    def runTest(self):
        import docs.examples.ex18 as ex  # noqa

        self.assertAlmostEqual(
            (ex.basis["psi"].probes(np.zeros((ex.mesh.dim(), 1))) @ ex.psi)[0],
            1 / 64,
            3,
        )

        self.assertLess(
            np.linalg.norm(
                ex.basis["p"].probes(np.array([[-0.5, 0.0, 0.5], [0.5, 0.5, 0.5]]))
                @ ex.pressure
                - [-1 / 8, 0, +1 / 8]
            ),
            1e-3,
        )


class TestEx19(TestCase):

    def runTest(self):
        import docs.examples.ex19 as ex  # noqa

        t, u = next(ex.evolve(0.0, ex.u_init))
        self.assertAlmostEqual(*[(ex.probe @ s)[0] for s in [ex.exact(t), u]], 4)


class TestEx20(TestCase):

    def runTest(self):
        import docs.examples.ex20 as ex
        psi0 = ex.psi0
        self.assertAlmostEqual(psi0, 1 / 64, delta=1e-3)


class TestEx21(TestCase):

    def runTest(self):
        import docs.examples.ex21 as ex
        x = ex.x
        K = ex.K
        L = ex.L[0]
        self.assertAlmostEqual(L, 50194.51136114997, delta=1)
        self.assertAlmostEqual(L, x[:, 0].T @ K @ x[:, 0], 4)


class TestEx22(TestCase):

    def runTest(self):
        import docs.examples.ex22 as ex
        u = ex.u
        K = ex.K
        self.assertAlmostEqual(u.T @ K @ u, 0.21120183153583372)


class TestEx24(TestCase):

    def runTest(self):
        import docs.examples.ex24 as ex24  # noqa

        self.assertAlmostEqual(min(ex24.vorticity), -0.05171085161096803)


class TestEx25(TestCase):

    def runTest(self):
        import docs.examples.ex25 as ex25
        mu = np.mean(ex25.t)
        self.assertAlmostEqual(mu, 0.4642600944590631, places=5)
        self.assertAlmostEqual(np.mean(ex25.t0), mu, places=2)


class TestEx26(TestCase):

    def runTest(self):
        from docs.examples.ex26 import T0
        self.assertAlmostEqual(*T0.values(), delta=2e-4)


class TestEx28(TestCase):

    def runTest(self):
        from docs.examples.ex28 import exit_interface_temperature as t
        self.assertAlmostEqual(*t.values(), delta=2e-4)


class TestEx29(TestCase):

    def runTest(self):
        from docs.examples.ex29 import c
        wavespeed = tuple(
            np.array(sorted(wavespeed, key=np.imag, reverse=True))
            for wavespeed in c.values())
        self.assertLess(np.linalg.norm(wavespeed[1] - wavespeed[0], np.inf),
                        5e-3)


class TestEx30(TestCase):

    def runTest(self):
        from docs.examples.ex30 import psi0
        self.assertAlmostEqual(psi0, 0.162/128, delta=1e-6)


class TestEx31(TestCase):

    def runTest(self):
        from docs.examples.ex31 import L
        self.assertAlmostEqual(L[0], 22.597202568397734, delta=1e-6)


class TestEx32(TestCase):

    def runTest(self):
        from docs.examples.ex32 import l2error_p
        self.assertLess(l2error_p, 1e-5)


class TestEx33(TestCase):

    def runTest(self):
        from docs.examples.ex33 import x
        self.assertAlmostEqual(np.max(x), 0.16891159246482887, delta=1e-8)


class TestEx34(TestCase):

    def runTest(self):
        from docs.examples.ex34 import err
        self.assertAlmostEqual(err, 0., delta=1e-13)


class TestEx35(TestCase):

    def runTest(self):
        from docs.examples.ex35 import Z
        # exact value depends also on mesh generation,
        # over which we don't have control.
        # tolerance is low, but might still break if mesh is slightly different
        self.assertAlmostEqual(Z, 52.563390368494424, delta=1e-1)


class TestEx36(TestCase):

    def runTest(self):
        from docs.examples.ex36 import du, dp, volume_deformed, norm_res
        self.assertAlmostEqual(np.linalg.norm(du),
                               16.530715141106377,
                               delta=1e-5)
        self.assertAlmostEqual(dp[0], -0.5, delta=1.e-8)
        self.assertAlmostEqual(volume_deformed, 1., delta=1.e-4)
        self.assertAlmostEqual(norm_res, 0., delta=1.e-8)



class TestEx37(TestCase):

    def runTest(self):
        from docs.examples.ex37 import u
        self.assertAlmostEqual(np.max(u), 0.8619044895314989)


class TestEx38(TestCase):

    def runTest(self):
        from docs.examples.ex38 import l2error
        self.assertLess(l2error, 3e-3)


class TestEx39(TestCase):

    def runTest(self):
        import docs.examples.ex39 as ex  # noqa

        t, u = next(ex.evolve(0.0, ex.u_init))
        self.assertAlmostEqual(*[(ex.probe @ s)[0] for s in [ex.exact(t), u]], 5)


class TestEx40(TestCase):

    def runTest(self):
        import docs.examples.ex40 as ex

        self.assertAlmostEqual(ex.u.max(), 0.0748, delta=1e-3)
        self.assertAlmostEqual(ex.ut.max(), 0.0748, delta=1e-3)
        self.assertAlmostEqual(ex.u.min(), 0.0, delta=3e-3)
        self.assertAlmostEqual(ex.ut.min(), 0.0, delta=3e-3)


class TestEx41(TestCase):

    def runTest(self):
        import docs.examples.ex41 as ex

        self.assertAlmostEqual(ex.y.max(), 0.025183404207706196)
        self.assertAlmostEqual(ex.y.min(), 0.0)


class TestEx42(TestCase):

    def runTest(self):
        import docs.examples.ex42 as ex

        self.assertAlmostEqual(ex.x.max(), 0.0009824131638261542, delta=1e-5)


class TestEx43(TestCase):

    def runTest(self):
        import docs.examples.ex43 as ex

        self.assertAlmostEqual(ex.u.max(), 0.2466622622014594, delta=1e-8)


class TestEx44(TestCase):

    def runTest(self):
        import docs.examples.ex44 as ex  # noqa

        stepper = ex.evolve(0., ex.U)
        for itr in range(10):
            t, u = next(stepper)
            self.assertAlmostEqual(np.sum(u), 11.34, 2)


class TestEx45(TestCase):

    def runTest(self):
        import docs.examples.ex45 as ex45
        self.assertAlmostEqual(np.mean(ex45.x), 0.277931521728906)


class TestEx46(TestCase):

    def runTest(self):
        import docs.examples.ex46 as ex46
        expected_errors = {
            '2nd Order Bilinear': np.float64(0.04566994505814903),
            '1st Order Nedelec': np.float64(0.012011070157753378),
            '2nd Order Nedelec': np.float64(0.0003138604984325166),
            '3rd Order Nedelec': np.float64(8.762305794274283e-07),
            '1st Order Nedelec (tetrahedra)': np.float64(0.12322686964443519),
            '2nd Order Nedelec (tetrahedra)': np.float64(0.052169511002578606),
            '1st Order Nedelec (hexahedra)': np.float64(0.27658776829974174),
            '2nd Order Nedelec (hexahedra)': np.float64(0.018976367778842818),
        }
        for name, error in ex46.errs.items():
            self.assertLess(error, 1.001 * expected_errors[name])


class TestEx47(TestCase):

    def runTest(self):
        import docs.examples.ex47 as ex47
        self.assertAlmostEqual(ex47.l2, 0, delta=1e-2)


class TestEx48(TestCase):

    def runTest(self):
        import docs.examples.ex48 as ex48
        self.assertAlmostEqual(np.max(ex48.u), 0.0012653264834919884)


class TestEx49(TestCase):

    def runTest(self):
        import docs.examples.ex49 as ex49
        self.assertLess(np.abs(ex49.L2s[0]), 0.0006)
        self.assertLess(np.abs(ex49.L2s[1]), 0.003)


class TestEx50(TestCase):

    def runTest(self):
        import docs.examples.ex50 as ex50
        self.assertAlmostEqual(ex50.u.max(),
                               1.0137997168505657)


class TestEx51(TestCase):

    def runTest(self):
        import docs.examples.ex51 as ex51
        self.assertAlmostEqual(ex51.x1.max(),
                               0.15983594379834365)
        self.assertAlmostEqual(ex51.x2.max(),
                               0.4062807345242069)
        
class TestEx55(TestCase):

    def runTest(self):
        import docs.examples.ex55 as ex

        self.assertAlmostEqual(ex.u.max(), 0.2466622622014594, delta=1e-8)


class TestEx56(TestCase):

    def runTest(self):
        import docs.examples.ex56 as ex

        self.assertAlmostEqual(ex.err, 0.03535851780, delta=1e-6)
        self.assertAlmostEqual(ex.var_ratio, 1.09800363220, delta=1e-6)
        self.assertGreater(ex.lopsided, 3.)
        self.assertLess(ex.blocked, 0.1)
        self.assertGreater(ex.routed, 2.)


class TestEx57(TestCase):

    def runTest(self):
        import docs.examples.ex57 as ex

        self.assertAlmostEqual(0, np.sum((ex.forces - ex.ref) ** 2))


class TestEx58(TestCase):

    def runTest(self):
        import docs.examples.ex58 as ex

        self.assertAlmostEqual(ex.x.max(), 6.198333345828766)


class TestEx59(TestCase):

    def runTest(self):
        import docs.examples.ex59 as ex

        # the bars stiffen the beam
        self.assertAlmostEqual(ex.deflection0, -0.51168, delta=1e-4)
        self.assertAlmostEqual(ex.deflection, -0.46733, delta=1e-4)
        # axial force of the bars versus beam theory away from the ends
        mid = (ex.x > 1.) & (ex.x < ex.L - 1.)
        self.assertLess(np.max(np.abs(ex.N[mid] - ex.N_beam(ex.x[mid]))
                               / ex.N_beam(ex.x[mid])), .03)


class TestEx60(TestCase):

    def runTest(self):
        import docs.examples.ex60 as ex

        # within 0.5 % of the certified 0.5912009869 <= K <= 0.5912009882
        self.assertAlmostEqual(ex.stiffness, .5912010, delta=.005 * .5912010)
