"""This module contains utility functions such as convenient access to
SciPy linear solvers."""

import logging
import warnings
from typing import Optional, Union, Tuple, Callable, Dict

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as spg
import scipy.sparse.linalg as spl
from numpy import ndarray
from scipy.sparse import spmatrix


from skfem.assembly import asm, BilinearForm, LinearForm, DofsView
from skfem.assembly.basis import AbstractBasis
from skfem.element import ElementVector
from skfem.generic_utils import Removed


logger = logging.getLogger(__name__)


# custom types for describing input and output values


Solution = Union[ndarray, Tuple[ndarray, ndarray]]
LinearSolver = Callable[..., ndarray]
EigenSolver = Callable[..., Tuple[ndarray, ndarray]]
LinearSystem = Union[spmatrix,
                     Tuple[spmatrix, ndarray],
                     Tuple[spmatrix, spmatrix]]
CondensedSystem = Union[LinearSystem,
                        Tuple[spmatrix, ndarray, ndarray],
                        Tuple[spmatrix, ndarray, ndarray, ndarray],
                        Tuple[spmatrix, spmatrix, ndarray, ndarray]]
DofsCollection = Union[ndarray, DofsView, Dict[str, DofsView]]


# preconditioners, e.g. for :func:`skfem.utils.solver_iter_krylov`


def build_pc_ilu(A: spmatrix,
                 drop_tol: Optional[float] = 1e-4,
                 fill_factor: Optional[float] = 20) -> spl.LinearOperator:
    """Incomplete LU preconditioner."""
    P = spl.spilu(A.tocsc(), drop_tol=drop_tol, fill_factor=fill_factor)
    M = spl.LinearOperator(A.shape, matvec=P.solve)
    return M


def build_pc_diag(A: spmatrix) -> spmatrix:
    """Diagonal preconditioner."""
    return sp.spdiags(1.0/A.diagonal(), 0, A.shape[0], A.shape[0])


# solvers for :func:`skfem.utils.solve`


def solver_eigen_scipy(**kwargs) -> EigenSolver:
    """Solve generalized eigenproblem using SciPy (ARPACK).

    Returns
    -------
    EigenSolver
        A solver function that can be passed to :func:`solve`.

    """
    params = {
        'sigma': 10,
        'k': 5,
    }
    params.update(kwargs)

    def solver(K, M, **solve_time_kwargs):
        from scipy.sparse.linalg import eigs
        return eigs(K, M=M, **{**params, **solve_time_kwargs})

    return solver


def solver_eigen_scipy_sym(**kwargs) -> EigenSolver:
    """Solve symmetric generalized eigenproblem using SciPy (ARPACK).

    Returns
    -------
    EigenSolver
        A solver function that can be passed to :func:`solve`.

    """
    params = {
        'sigma': 10,
        'k': 5,
        'mode': 'normal',
    }
    params.update(kwargs)

    def solver(K, M, **solve_time_kwargs):
        from scipy.sparse.linalg import eigsh
        return eigsh(K, M=M, **{**params, **solve_time_kwargs})

    return solver


def solver_direct_scipy(**kwargs) -> LinearSolver:
    """The default linear solver of SciPy."""

    def solver(A, b, **solve_time_kwargs):
        return spl.spsolve(A, b, **{**kwargs, **solve_time_kwargs})

    return solver


def solver_direct_fast(**kwargs) -> LinearSolver:
    """Multithreaded direct solver, requires fast-spsolve.

    Any keyword arguments are passed on to ``fast_spsolve.spsolve`` which
    supports the same arguments as :func:`scipy.sparse.linalg.spsolve`.

    Returns
    -------
    LinearSolver
        A solver function that can be passed to :func:`solve`.

    """
    from fast_spsolve import spsolve

    def solver(A, b, **solve_time_kwargs):
        return spsolve(A, b, **{**kwargs, **solve_time_kwargs})

    return solver


def _solver_direct_default(**kwargs) -> LinearSolver:
    """Use fast-spsolve if it is installed and SciPy otherwise."""
    try:
        solver = solver_direct_fast(**kwargs)
    except ImportError:
        logger.info("Using solver_direct_scipy.")
        return solver_direct_scipy(**kwargs)
    logger.info("Using solver_direct_fast.")
    return solver


def solver_iter_krylov(krylov: Optional[LinearSolver] = spl.cg,
                       verbose: Optional[bool] = False,
                       **kwargs) -> LinearSolver:
    """Krylov-subspace iterative linear solver.

    Parameters
    ----------
    krylov
        A Krylov iterative linear solver, like, and by default,
        :func:`scipy.sparse.linalg.cg`
    verbose
        If True, print the norm of the iterate.

    Any remaining keyword arguments are passed on to the solver, in particular
    rtol and atol, the tolerances, maxiter, and M, the preconditioner.  If the
    last is omitted, a diagonal preconditioner is supplied using
    :func:`skfem.utils.build_pc_diag`.

    Returns
    -------
    LinearSolver
        A solver function that can be passed to :func:`solve`.

    """
    def callback(x):
        if verbose:
            print(np.linalg.norm(x))

    def solver(A, b, **solve_time_kwargs):
        params = {**kwargs, **solve_time_kwargs}
        if 'M' not in params:
            params['M'] = build_pc_diag(A)
        sol, info = krylov(A, b, **{'callback': callback, **params})
        if info > 0:
            logger.warning("Iterative solver did not converge.")
        elif info == 0 and verbose:
            print(f"{krylov.__name__} converged to "
                  + f"rtol={params.get('rtol', 'default')} and "
                  + f"atol={params.get('atol', 'default')}")
        return sol

    return solver


def solver_iter_pcg(**kwargs) -> LinearSolver:
    """Conjugate gradient solver, specialized from solver_iter_krylov"""
    return solver_iter_krylov(**kwargs)


def solver_iter_cg(**kwargs):
    """Pure Python conjugate gradient solver (for old scipy versions)."""

    def solver(A, b, **solve_time_kwargs):
        params = {**kwargs, **solve_time_kwargs}
        maxiters = params.get('maxiters', 500)
        tol = params.get('tol', 1e-10)
        x = b
        r = b - A.dot(x)
        p = r
        rsold = np.dot(r, r)
        for k in range(maxiters):
            Ap = A.dot(p)
            alpha = rsold / np.dot(p, Ap)
            x = x + alpha * p
            r = r - alpha * Ap
            rsnew = np.dot(r, r)
            if np.sqrt(rsnew) < tol:
                break
            p = r + (rsnew / rsold) * p
            rsold = rsnew
        else:
            logger.warning("Iterative solver did not converge.")
        return x

    return solver


# solve and condense

def solver_petsc(ksp_type: Optional[str] = None,
                 pc_type: Optional[str] = None,
                 rtol: Optional[float] = None,
                 atol: Optional[float] = None,
                 maxiter: Optional[int] = None) -> LinearSolver:
    """Linear solver from PETSc, requires petsc4py.

    Accepts both SciPy matrices and PETSc matrices, e.g., from the
    assembly on a distributed mesh, see
    :func:`skfem.distributed.distribute`.  The settings can be
    overridden from the command line using the PETSc options, e.g.,
    ``python script.py -ksp_type cg -pc_type gamg -ksp_monitor``.

    Parameters
    ----------
    ksp_type
        The Krylov method, e.g., 'cg', 'gmres' or 'preonly'.  Default is
        the PETSc default.
    pc_type
        The preconditioner, e.g., 'gamg', 'hypre', 'ilu' or 'lu'.
        Default is the PETSc default.
    rtol
        Relative tolerance.
    atol
        Absolute tolerance.
    maxiter
        Maximum number of iterations.

    Returns
    -------
    LinearSolver
        A solver function that can be passed to :func:`solve`.

    """
    def solver(A, b, **solve_time_kwargs):
        import petsc4py.PETSc as petsc
        from skfem.distributed import is_petsc, to_local

        temporary = []
        if is_petsc(A):
            Ap, bp = A, b
        else:
            A = A.tocsr()
            Ap = petsc.Mat().createAIJ(size=A.shape,
                                       csr=(A.indptr, A.indices, A.data),
                                       comm=petsc.COMM_SELF)
            bp = petsc.Vec().createWithArray(np.asarray(b, dtype=A.dtype),
                                             comm=petsc.COMM_SELF)
            temporary += [Ap, bp]

        ksp = petsc.KSP().create(comm=Ap.getComm())
        ksp.setOperators(Ap)
        if ksp_type is not None:
            ksp.setType(ksp_type)
        if pc_type is not None:
            ksp.getPC().setType(pc_type)
        ksp.setTolerances(
            rtol=petsc.DEFAULT if rtol is None else rtol,
            atol=petsc.DEFAULT if atol is None else atol,
            max_it=petsc.DEFAULT if maxiter is None else maxiter,
        )
        ksp.setFromOptions()
        x = Ap.createVecRight()
        ksp.solve(bp, x)
        if ksp.getConvergedReason() < 0:
            logger.warning("PETSc solver did not converge, reason={}."
                           .format(ksp.getConvergedReason()))

        out = to_local(A, x) if is_petsc(A) else x.getArray().copy()
        for obj in [ksp, x] + temporary:
            obj.destroy()
        return out

    return solver


def solve_eigen(A: spmatrix,
                M: spmatrix,
                x: Optional[ndarray] = None,
                I: Optional[ndarray] = None,
                solver: Optional[EigenSolver] = None,
                **kwargs) -> Tuple[ndarray, ndarray]:

    if solver is None:
        solver = solver_eigen_scipy(**kwargs)

    if x is not None and I is not None:
        L, X = solver(A, M, **kwargs)
        if isinstance(I, tuple):
            X = np.array([I[1](x) for x in X.T]).T
        y = np.tile(x.astype(np.result_type(x.dtype, X.dtype))[:, None],
                    (1, X.shape[1]))
        if isinstance(I, tuple):
            np.add.at(y, I[0], X)
        else:
            y[I] = X
        return L, y
    return solver(A, M, **kwargs)


def solve_linear(A: spmatrix,
                 b: ndarray,
                 x: Optional[ndarray] = None,
                 I: Optional[ndarray] = None,
                 solver: Optional[LinearSolver] = None,
                 **kwargs) -> ndarray:

    if solver is None:
        # tight tolerance because the serial default is a direct solver
        solver = (solver_petsc(rtol=1e-10) if _is_petsc(A)
                  else _solver_direct_default(**kwargs))

    if x is not None and I is not None:
        solution = solver(A, b, **kwargs)
        if isinstance(I, tuple):
            solution = I[1](solution)
        y = x.astype(np.result_type(x.dtype, solution.dtype))
        if isinstance(I, tuple):
            np.add.at(y, I[0], solution)
        else:
            y[I] = solution
        return y
    return solver(A, b, **kwargs)


def solve(A: spmatrix,
          b: Union[ndarray, spmatrix],
          x: Optional[ndarray] = None,
          I: Optional[ndarray] = None,
          solver: Optional[Union[LinearSolver, EigenSolver]] = None,
          **kwargs) -> Solution:
    """Solve a linear system or a generalized eigenvalue problem.

    The remaining keyword arguments are passed to the solver.

    For PETSc matrices assembled on a distributed mesh, see
    :func:`skfem.distributed.distribute`, the local part of the solution
    is returned as a NumPy array.

    Parameters
    ----------
    A
        The system matrix
    b
        The right hand side vector or the mass matrix of a generalized
        eigenvalue problem.
    solver
        Choose one of the following solvers:
        :func:`skfem.utils.solver_direct_fast` (default, linear, if
        fast-spsolve is installed),
        :func:`skfem.utils.solver_direct_scipy` (default, linear, otherwise),
        :func:`skfem.utils.solver_eigen_scipy` (default, eigen),
        :func:`skfem.utils.solver_iter_pcg`,
        :func:`skfem.utils.solver_iter_krylov`,
        :func:`skfem.utils.solver_petsc` (default for PETSc matrices,
        with ``rtol=1e-10``).

    """
    logger.info("Solving linear system, shape={}.".format(
        A.getSize() if _is_petsc(A) else A.shape))
    if _is_petsc(A):
        # distributed system from skfem.distributed, solution is local
        if not _is_petsc(b):
            raise NotImplementedError("Eigenvalue problems are not "
                                      "supported for PETSc matrices.")
        out = solve_linear(A, b, None, None, solver, **kwargs)
    elif isinstance(b, spmatrix):
        out = solve_eigen(A, b, x, I, solver, **kwargs)  # type: ignore
    elif isinstance(b, ndarray):
        out = solve_linear(A, b, x, I, solver, **kwargs)  # type: ignore
    else:
        raise NotImplementedError("Provided argument types not supported")
    logger.info("Solving done.")
    return out


def _is_petsc(A) -> bool:
    return type(A).__module__.startswith('petsc4py')


def _enforce_petsc(A, b, x, I, D, diag, overwrite):
    """Enforce DOFs of a distributed PETSc system, see :func:`enforce`.

    The DOF indices and the values ``x`` are local, i.e. relative to the
    basis on the local part of the distributed mesh.

    """
    from skfem.distributed import global_indices, to_petsc_vec

    if b is not None and not _is_petsc(b):
        raise NotImplementedError("Eigenvalue problems are not supported "
                                  "for PETSc matrices.")
    glob = global_indices(A)
    D = _flatten_dofs(D)
    I = _flatten_dofs(I)
    if (I is None) == (D is None):
        raise Exception("Give either I or D!")
    if D is None:
        D = np.setdiff1d(np.arange(len(glob), dtype=np.int32), I)

    Aout = A if overwrite else A.copy()
    # only the values of the enforced DOFs are used; other values in the
    # local array are possibly inconsistent between the processes
    xvec = to_petsc_vec(A, None if x is None else x[D], ix=D)
    bout = None
    if b is not None:
        bout = b if overwrite else b.copy()
    Aout.zeroRowsColumns(glob[D], diag=diag, x=xvec, b=bout)
    xvec.destroy()
    return Aout if bout is None else (Aout, bout)


def _flatten_dofs(S: Optional[DofsCollection]) -> Optional[ndarray]:
    if S is None:
        return None
    if isinstance(S, ndarray):
        return S
    elif isinstance(S, DofsView):
        return S.flatten()
    elif isinstance(S, dict):
        def _flatten_helper(S, key):
            if key in S and isinstance(S[key], DofsView):
                return S[key].flatten()
            raise NotImplementedError
        return np.unique(
            np.concatenate([_flatten_helper(S, key) for key in S])
        )
    raise NotImplementedError("Unable to flatten the given set of DOFs.")


def _init_bc(A: spmatrix,
             b: Optional[Union[ndarray, spmatrix]] = None,
             x: Optional[ndarray] = None,
             I: Optional[DofsCollection] = None,
             D: Optional[DofsCollection] = None) -> Tuple[Optional[ndarray],
                                                          ndarray,
                                                          ndarray,
                                                          ndarray]:

    D = _flatten_dofs(D)
    I = _flatten_dofs(I)

    if I is None and D is None:
        raise Exception("Either I or D must be given!")
    elif I is None and D is not None:
        I = np.setdiff1d(np.arange(A.shape[0], dtype=np.int32), D)
    elif D is None and I is not None:
        D = np.setdiff1d(np.arange(A.shape[0], dtype=np.int32), I)
    else:
        raise Exception("Give only I or only D!")

    assert isinstance(I, ndarray)
    assert isinstance(D, ndarray)

    if x is None:
        x = np.zeros(A.shape[0], dtype=A.dtype)
    elif b is None:
        b = np.zeros_like(x)

    return b, x, I, D


def enforce(A: spmatrix,
            b: Optional[Union[ndarray, spmatrix]] = None,
            x: Optional[ndarray] = None,
            I: Optional[DofsCollection] = None,
            D: Optional[DofsCollection] = None,
            diag: float = 1.,
            overwrite: bool = False) -> LinearSystem:
    r"""Enforce degrees-of-freedom of a linear system.

    An alternative to :func:`~skfem.utils.condense` which sets the matrix
    diagonals to ``diag`` and right-hand side entries to ``diag`` times
    the enforced degree-of-freedom value.

    .. note::

        The original system is both returned
        (for compatibility with :func:`skfem.utils.solve`) and optionally (if
        `overwrite`) modified (for performance).

    Parameters
    ----------
    A
        The system matrix
    b
        Optionally, the right hand side vector.  Unless ``overwrite`` is
        enabled, its dtype is promoted to accommodate the values in ``x``.
    x
        The values of the enforced degrees-of-freedom. If not given, assumed
        to be zero.
    I
        Specify either this or ``D``: The set of degree-of-freedom indices to
        solve for.
    D
        Specify either this or ``I``: The set of degree-of-freedom indices to
        enforce (rows set to zero and diagonal set to ``diag``).
    diag
        The diagonal value to use for enforced degrees-of-freedom.
    overwrite
        Optionally, the original system is both modified (for performance) and
        returned (for compatibility with :func:`skfem.utils.solve`).  By
        default, ``False``.  Nonzero imaginary boundary values require a
        complex right hand side when overwriting; otherwise, ``ValueError``
        is raised before either input is modified.

    Returns
    -------
    LinearSystem
        A linear system with the enforced rows/diagonals set to zero/one.

    """
    if _is_petsc(A):
        # the columns are also zeroed to preserve symmetry
        return _enforce_petsc(A, b, x, I, D, diag, overwrite)

    b, x, I, D = _init_bc(A, b, x, I, D)

    if (overwrite and b is not None and not isinstance(b, spmatrix)
            and np.iscomplexobj(x) and not np.iscomplexobj(b)):
        if np.any(x[D].imag != 0):
            raise ValueError("Complex boundary values require a complex "
                             "right hand side when overwrite=True.")
        x = x.real

    Aout = A if overwrite else A.copy()

    # Zero the rows of `Aout` whose indices are in `D`. Each such row
    # contributes ``count[i]`` data entries to ``Aout.data``, starting at
    # ``Aout.indptr[D[i]]``. We build the flat list of data positions to
    # zero by repeating each row's start and adding the within-row offset
    # ``0 .. count[i] - 1``.
    #
    # The previous incremental construction (cumsum/subtract) silently
    # produced out-of-range indices when any row in ``D`` had no nonzeros
    # (e.g. an element with only Dirichlet dofs); see issue #1195. The
    # form below handles ``count[i] == 0`` correctly because both
    # ``np.repeat`` and the ``np.arange`` subtraction contribute nothing
    # for an empty row.
    start = Aout.indptr[D]
    count = Aout.indptr[D + 1] - start
    if count.sum() > 0:
        offsets = (np.arange(count.sum())
                   - np.repeat(np.cumsum(count) - count, count))
        idx = np.repeat(start, count) + offsets
        Aout.data[idx] = 0.

    # set diagonal value
    d = Aout.diagonal()
    d[D] = diag
    Aout.setdiag(d)

    if b is not None:
        if isinstance(b, spmatrix):
            # mass matrix (eigen- or initial value problem)
            bout = enforce(b, D=D, diag=0., overwrite=overwrite)
        else:
            # set rhs to the given value
            bout = b if overwrite else b.astype(
                np.result_type(b.dtype, x.dtype))
            bout[D] = x[D] * diag
        return Aout, bout

    return Aout


def penalize(A: spmatrix,
             b: Optional[Union[ndarray, spmatrix]] = None,
             x: Optional[ndarray] = None,
             I: Optional[DofsCollection] = None,
             D: Optional[DofsCollection] = None,
             epsilon: Optional[float] = None,
             overwrite: bool = False) -> LinearSystem:
    r"""Penalize degrees-of-freedom of a linear system.

    Parameters
    ----------
    A
        The system matrix
    b
        Optionally, the right hand side vector or mass matrix.  A copied
        vector is promoted to accommodate the penalized values.
    x
        The values of the penalized degrees-of-freedom. If not given, assumed
        to be zero.
    I
        Specify either this or ``D``: The set of degree-of-freedom indices to
        solve for.
    D
        Specify either this or ``I``: The set of degree-of-freedom indices to
        enforce (rows/diagonal set to zero/one).
    epsilon
        Very small value, the reciprocal of which penalizes deviations from
        the Dirichlet condition
    overwrite
        Optionally, the original system is both modified (for performance) and
        returned (for compatibility with :func:`skfem.utils.solve`).  By
        default, ``False``.  Nonzero imaginary boundary values require a
        complex right hand side when overwriting; otherwise, ``ValueError``
        is raised before either input is modified.

    Returns
    -------
    LinearSystem
        A linear system with the penalized diagonal and RHS entries set to
        very large values, 1/epsilon and x/epsilon, respectively.

    """
    if _is_petsc(A):
        raise NotImplementedError("penalize() is not supported for PETSc "
                                  "matrices; use enforce() or condense().")
    b, x, I, D = _init_bc(A, b, x, I, D)

    Aout = A if overwrite else A.copy()

    d = Aout.diagonal()
    if epsilon is None:
        epsilon = 1e-10 / np.linalg.norm(d[D], np.inf).astype(float)
    if b is not None and not isinstance(b, spmatrix):
        values = x[D] / epsilon
        if np.iscomplexobj(values) and not np.iscomplexobj(b):
            if np.all(values.imag == 0):
                values = values.real
            elif overwrite:
                raise ValueError("Complex boundary values require a complex "
                                 "right hand side when overwrite=True.")
    d[D] = 1. / epsilon
    Aout.setdiag(d)

    if b is None:
        return Aout

    # Nothing needs doing for mass matrix, but RHS vector needs penalty factor
    if isinstance(b, spmatrix):
        bout = b if overwrite else b.copy()
    else:
        bout = b if overwrite else b.astype(
            np.result_type(b.dtype, values.dtype))
        bout[D] = values
    return Aout, bout


def condense(A: spmatrix,
             b: Optional[Union[ndarray, spmatrix]] = None,
             x: Optional[ndarray] = None,
             I: Optional[DofsCollection] = None,
             D: Optional[DofsCollection] = None,
             expand: bool = True) -> CondensedSystem:
    r"""Eliminate degrees-of-freedom from a linear system.

    The user should provide the linear system ``A`` and ``b``
    and either the set of DOFs to eliminate (``D``) or the set
    of DOFs to keep (``I``).  Optionally, nonzero values for
    the eliminated DOFs can be supplied via ``x``.

    .. note::

        Supports also generalized eigenvalue problems
        where ``b`` is a matrix.

    Example
    -------

    Suppose that the solution vector :math:`x` can be
    split as

    .. math::

       x = \begin{bmatrix}
           x_I\\
           x_D
       \end{bmatrix}

    where :math:`x_D` are known and :math:`x_I` are unknown.  This allows
    splitting the linear system as

    .. math::

       \begin{bmatrix}
           A_{II} & A_{ID}\\
           A_{DI} & A_{DD}
       \end{bmatrix}
       \begin{bmatrix}
           x_I\\
           x_D
       \end{bmatrix}
       =
       \begin{bmatrix}
           b_I\\
           b_D
       \end{bmatrix}

    which leads to the condensed system

    .. math::

       A_{II} x_I = b_I - A_{ID} x_D.


    As an example, let us assemble the matrix :math:`A` and the vector
    :math:`b` corresponding to the Poisson equation :math:`-\Delta u = 1`.

    .. doctest::

       >>> import skfem as fem
       >>> from skfem.models.poisson import laplace, unit_load
       >>> m = fem.MeshTri().refined(2)
       >>> basis = fem.CellBasis(m, fem.ElementTriP1())
       >>> A = laplace.assemble(basis)
       >>> b = unit_load.assemble(basis)

    The condensed system is obtained with :func:`skfem.utils.condense`.  Below
    we provide the DOFs to eliminate via the keyword argument
    ``D``.

    .. doctest::

       >>> AII, bI, xI, I = fem.condense(A, b, D=m.boundary_nodes())
       >>> AII.toarray()
       array([[ 4.,  0.,  0.,  0., -1., -1., -1., -1.,  0.],
              [ 0.,  4.,  0.,  0., -1.,  0., -1.,  0.,  0.],
              [ 0.,  0.,  4.,  0.,  0., -1.,  0., -1.,  0.],
              [ 0.,  0.,  0.,  4., -1., -1.,  0.,  0.,  0.],
              [-1., -1.,  0., -1.,  4.,  0.,  0.,  0.,  0.],
              [-1.,  0., -1., -1.,  0.,  4.,  0.,  0.,  0.],
              [-1., -1.,  0.,  0.,  0.,  0.,  4.,  0., -1.],
              [-1.,  0., -1.,  0.,  0.,  0.,  0.,  4., -1.],
              [ 0.,  0.,  0.,  0.,  0.,  0., -1., -1.,  4.]])
        >>> bI
        array([0.0625, 0.0625, 0.0625, 0.0625, 0.0625, 0.0625, 0.0625, 0.0625,
               0.0625])

    By default, the eliminated DOFs are set to zero.
    Different values can be provided through the keyword argument ``x``;
    see :ref:`ex14`.

    Parameters
    ----------
    A
        The system matrix
    b
        The right hand side vector, or zero if x is given, or the mass matrix
        for generalized eigenvalue problems.
    x
        The values of the condensed degrees-of-freedom. If not given, assumed
        to be zero.
    I
        The set of degree-of-freedom indices to include.
    D
        The set of degree-of-freedom indices to dismiss.
    expand
        If ``True`` (default), returns also `x` and `I`. As a consequence,
        :func:`skfem.utils.solve` will expand the solution vector
        automatically.

    Returns
    -------
    CondensedSystem
        The condensed linear system and (optionally) information about
        the boundary values.

    """
    if _is_petsc(A):
        # distributed matrices are not condensed; the DOFs are enforced
        # instead which leads to the same solution
        if b is None:
            raise NotImplementedError("Condensing a PETSc matrix without "
                                      "the right hand side.")
        return _enforce_petsc(A, b, x, I, D, 1., False)

    b, x, I, D = _init_bc(A, b, x, I, D)

    ret_value: CondensedSystem = (None,)

    if b is None:
        ret_value = (A[I][:, I],)
    else:
        if isinstance(b, spmatrix):
            # generalized eigenvalue problem: don't modify rhs
            Aout = A[I][:, I]
            bout = b[I][:, I]
        elif isinstance(b, ndarray):
            Aout = A[I][:, I]
            bout = b[I] - A[I][:, D] @ x[D]
        else:
            raise Exception("Type of second arg not supported.")
        ret_value = (Aout, bout)

    if expand:
        ret_value += (x, I)

    return ret_value if len(ret_value) > 1 else ret_value[0]


def mpc(A: spmatrix,
        b: ndarray,
        S: Optional[ndarray] = None,
        M: Optional[ndarray] = None,
        T: Optional[spmatrix] = None,
        g: Optional[ndarray] = None) -> CondensedSystem:
    """Apply a multipoint constraint on the linear system.

    Parameters
    ----------
    A
    b
        The linear system to constrain.
    S
    M
    T
    g
        The constraint is of the form `x[S] = T @ x[M] + g`.

    """
    if _is_petsc(A):
        raise NotImplementedError("mpc() is not supported for PETSc "
                                  "matrices; use enforce() or condense().")
    if M is None:
        M = np.array([], dtype=np.int32)
    if S is None:
        S = np.array([], dtype=np.int32)

    U = np.setdiff1d(np.arange(A.shape[0], dtype=np.int32),
                     np.concatenate((M, S)))

    if T is None:
        T = sp.eye(len(S), len(M))
    if g is None:
        g = np.zeros(len(S))

    if T.shape[0] != len(S) or T.shape[1] != len(M) or len(g) != len(S):
        raise ValueError("Inputs to mpc have incompatible shapes.")

    B = bmat([
        [
            A[U][:, U],
            A[U][:, M] + A[U][:, S] @ T,
        ],
        [
            A[M][:, U],
            A[M][:, M] + A[M][:, S] @ T,
        ]], 'csr')
    y = np.concatenate((b[U] - A[U][:, S] @ g,
                        b[M] - A[M][:, S] @ g))

    return (
        B,
        y,
        np.zeros_like(b, dtype=B.dtype),
        (
            np.concatenate((U, M, S)),
            lambda x: np.concatenate((x, T @ x[len(U):] + g)),
        )
    )


# additional utilities


def bmat(blocks, *args, **kwargs):
    """A variant of scipy bmat which adds block indices to out.blocks."""
    m = len(blocks)
    n = len(blocks[0])

    # turn COOData into scipy/numpy
    blocks = [[coo.todefault() if hasattr(coo, 'todefault') else coo
               for coo in row] for row in blocks]

    sizes = []
    diff = 0

    for j in range(n - 1):
        for i in range(m):
            if blocks[i][j] is None:
                continue
            else:
                if len(blocks[i][j].shape) == 1:
                    sizes.append(blocks[i][j].shape[0] + diff)
                else:
                    sizes.append(blocks[i][j].shape[1] + diff)
                diff = sizes[-1]
                break

    mat = sp.bmat(blocks, *args, **kwargs)
    mat.blocks = sizes  # add block sizes as an attribute

    return mat


def rcm(A: spmatrix,
        b: ndarray) -> Tuple[spmatrix, ndarray, ndarray]:
    """Reverse Cuthill-McKee ordering."""
    p = spg.reverse_cuthill_mckee(A, symmetric_mode=False)
    return A[p].T[p].T, b[p], p


def adaptive_theta(est, theta=0.5, max=None):
    """For choosing which elements to refine in an adaptive strategy."""
    if max is None:
        return np.nonzero(theta * np.max(est) < est)[0].astype(np.int32)
    else:
        return np.nonzero(theta * max < est)[0].astype(np.int32)


project = Removed(
    "skfem.utils.project", version="13.0.0", era="pre-4.0",
    message=("L2 projection is now a method on the basis:\n"
             "    x = basis.project(lambda x: x[0] ** 2)\n"
             "Basis.project is bound — write basis.project(f), "
             "not Basis.project(f, basis)."))


def projection(fun,
               basis_to: Optional[AbstractBasis] = None,
               basis_from: Optional[AbstractBasis] = None,
               diff: Optional[int] = None,
               I: Optional[ndarray] = None,
               expand: bool = False) -> ndarray:
    """Perform an L2 projection (deprecated).

    .. deprecated::
        Will be removed in scikit-fem 14.0.0.  Use
        :meth:`~skfem.assembly.CellBasis.project` instead.

    """
    warnings.warn("skfem.projection is deprecated and will be removed in "
                  "scikit-fem 14.0.0. Use Basis.project instead, e.g., "
                  "basis.project(lambda x: x[0] ** 2).",
                  DeprecationWarning,
                  stacklevel=2)

    @BilinearForm
    def mass(u, v, w):
        from skfem.helpers import dot, ddot
        p = 0
        if len(u.shape) == 2:
            p = u * v
        elif len(u.shape) == 3:
            p = dot(u, v)
        elif len(u.shape) == 4:
            p = ddot(u, v)
        return p

    if isinstance(fun, LinearForm):
        funv = fun
    else:
        @LinearForm
        def funv(v, w):
            p = fun(w.x) * v
            return sum(p) if isinstance(basis_to.elem, ElementVector) else p

    @BilinearForm
    def deriv(u, v, w):
        from skfem.helpers import grad
        du = grad(u)
        return du[diff] * v

    M = asm(mass, basis_to)

    if not isinstance(fun, ndarray):
        f = asm(funv, basis_to)
    else:
        if diff is not None:
            f = asm(deriv, basis_from, basis_to) @ fun
        else:
            f = asm(mass, basis_from, basis_to) @ fun

    if I is not None:
        return solve_linear(*condense(M, f, I=I, expand=expand))

    return solve_linear(M, f)
