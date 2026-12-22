"""Multithreaded sparse Cholesky factorization in C (experimental).

:func:`solver_cholesky` is a drop-in solver for symmetric positive definite
systems:

>>> from skfem import MeshTri, Basis, ElementTriP1, condense, solve
>>> from skfem.models.poisson import laplace, unit_load
>>> from skfem.experimental.csolvers import solver_cholesky
>>> basis = Basis(MeshTri().refined(4), ElementTriP1())
>>> A, b = laplace.assemble(basis), unit_load.assemble(basis)
>>> x = solve(*condense(A, b, D=basis.get_dofs()), solver=solver_cholesky())

:class:`Cholesky` keeps the factorization for several right-hand sides, and
the analysis of the sparsity pattern for several matrices.

The C source is in ``csolvers.c``.  It needs nothing but the standard C
library and POSIX threads, and it is compiled, cached and loaded as the kernels
of :mod:`skfem.experimental.cforms`, i.e., with the system C compiler (``CC``
environment variable, defaults to ``cc``) when it is used for the first time.

How it works:

1. *Ordering.*  The unknowns with the same neighbors are merged, e.g., the
   components of a vector field.  The graph is ordered by approximate minimum
   degree.  If the factorization would be expensive, also nested dissection
   (multilevel vertex separators) is tried and the better one is used.

2. *Analysis.*  The elimination tree and the sizes of the columns of the
   factor are computed without forming the factor.  Columns with (nearly) the
   same sparsity pattern become dense blocks, supernodes.

3. *Factorization.*  The method is multifrontal: each supernode is a dense
   matrix, whose partial factorization is done by cache-blocked kernels for
   AVX-512, AVX2 or NEON.  The threads process independent subtrees of the
   elimination tree first and then share the large dense matrices.

"""

import ctypes
import os
import warnings
from pathlib import Path
from typing import Optional, Union

import numpy as np
from numpy import ndarray
from scipy.sparse import csc_matrix, issparse, spmatrix

from ..utils import LinearSolver, solver_direct_scipy
from .cforms import _compiler_available, compile_source


# fused multiply-adds; -std=c99 turns them off in GCC
_CFLAGS = ('-ffp-contract=fast',)

_ORDERINGS = {'natural': 0, 'amd': 1, 'nd': 2, 'auto': 3}

#: kernels: 0 = SSE2 or NEON, 1 = at most AVX2, 2 = the best supported
_LEVEL = 2

_NO_MEMORY = -1
_NOT_POSDEF = -2

_lib: Optional[ctypes.CDLL] = None


def _library() -> ctypes.CDLL:
    """Compile and load the solver."""
    global _lib
    if _lib is not None:
        return _lib
    source = Path(__file__).with_name('csolvers.c').read_text('utf-8')
    lib = compile_source(source, cflags=_CFLAGS)
    i64 = ctypes.c_int64
    vptr = ctypes.c_void_p
    dptr = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
    iptr = np.ctypeslib.ndpointer(np.int64, flags='C_CONTIGUOUS')
    xptr = np.ctypeslib.ndpointer(np.int32, flags='C_CONTIGUOUS')
    lib.csolvers_symmetry.argtypes = (i64, iptr, xptr, dptr, ctypes.c_double)
    lib.csolvers_symmetry.restype = i64
    lib.csolvers_analyze.argtypes = (i64, iptr, xptr, i64, vptr, i64,
                                     ctypes.POINTER(vptr))
    lib.csolvers_analyze.restype = i64
    lib.csolvers_factor.argtypes = (vptr, iptr, xptr, dptr, vptr, i64, i64,
                                    ctypes.POINTER(i64))
    lib.csolvers_factor.restype = i64
    lib.csolvers_solve.argtypes = (vptr, vptr, dptr, dptr, i64, i64, i64)
    lib.csolvers_solve.restype = i64
    lib.csolvers_info.argtypes = (vptr, i64)
    lib.csolvers_info.restype = ctypes.c_double
    lib.csolvers_perm.argtypes = (vptr, xptr)
    lib.csolvers_perm.restype = None
    lib.csolvers_symbolic_free.argtypes = (vptr,)
    lib.csolvers_symbolic_free.restype = None
    _lib = lib
    return lib


class Cholesky:
    """Factorization of a sparse symmetric positive definite matrix.

    >>> import numpy as np
    >>> from scipy.sparse import csr_matrix
    >>> from skfem.experimental.csolvers import Cholesky
    >>> A = csr_matrix([[4., 1.], [1., 3.]])
    >>> chol = Cholesky(A)
    >>> x = chol.solve(np.array([1., 2.]))
    >>> y = chol.factor(2. * A).solve(np.array([1., 2.]))  # same pattern

    Parameters
    ----------
    A
        The matrix; both triangles have to be stored.
    nthreads
        Number of threads.  Zero (default) means all cores.
    ordering
        ``'amd'`` (approximate minimum degree), ``'nd'`` (nested dissection),
        ``'auto'`` (default, try both if the factorization is expensive),
        ``'natural'`` or a permutation ``p`` such that ``A[p][:, p]`` is
        factored.  In 2D, ``'nd'`` takes longer than ``'amd'`` but the factor
        has less entries, which pays off if the factorization is repeated.

    Raises
    ------
    numpy.linalg.LinAlgError
        If the matrix is not positive definite.
    ValueError
        If the matrix is not symmetric.

    """

    def __init__(self,
                 A: spmatrix,
                 nthreads: int = 0,
                 ordering: Union[str, ndarray] = 'auto'):
        self.nthreads = int(nthreads)
        self.ordering = ordering
        self._symbolic: Optional[ctypes.c_void_p] = None
        self._panels: Optional[ndarray] = None
        self._indptr: Optional[ndarray] = None
        self._indices: Optional[ndarray] = None
        self._lib = _library()
        self.factor(A)

    def __del__(self):
        if getattr(self, '_symbolic', None) is not None:
            self._lib.csolvers_symbolic_free(self._symbolic)
            self._symbolic = None

    def _threads(self) -> int:
        return self.nthreads if self.nthreads > 0 else os.cpu_count() or 1

    def _prepare(self, A):
        """Arrays of the symmetric matrix in the format used by C."""
        if not issparse(A):
            raise ValueError("The matrix must be sparse.")
        if A.shape[0] != A.shape[1]:
            raise ValueError("The matrix must be square.")
        if np.iscomplexobj(A):
            raise ValueError("Complex matrices are not supported.")
        n = A.shape[0]
        if n >= np.iinfo(np.int32).max:
            raise ValueError("The matrix is too large.")
        if A.format not in ('csr', 'csc'):
            A = csc_matrix(A)
        if not A.has_canonical_format:
            A = A.copy()
            A.sum_duplicates()

        def arrays(A):
            return (np.ascontiguousarray(A.indptr, dtype=np.int64),
                    np.ascontiguousarray(A.indices, dtype=np.int32),
                    np.ascontiguousarray(A.data, dtype=np.float64))

        indptr, indices, data = arrays(A)
        scale = np.abs(data).max() if len(data) > 0 else 0.
        if not np.isfinite(scale):
            raise ValueError("The matrix must be finite.")
        code = self._lib.csolvers_symmetry(n, indptr, indices, data,
                                           1e-12 * scale)
        if code == _NO_MEMORY:
            raise MemoryError("Out of memory.")
        if code == 2:
            raise ValueError("The matrix must be symmetric.")
        if code == 1:  # up to negligible entries without a counterpart
            A = csc_matrix(A)
            A = csc_matrix(.5 * (A + A.T))
            A.sort_indices()
            indptr, indices, data = arrays(A)
        return n, indptr, indices, data

    def _analyze(self, n, indptr, indices):
        if self._symbolic is not None:
            self._lib.csolvers_symbolic_free(self._symbolic)
            self._symbolic = None
        perm = None
        if isinstance(self.ordering, str):
            if self.ordering not in _ORDERINGS:
                raise ValueError("Unknown ordering '{}', use one of {}."
                                 .format(self.ordering, list(_ORDERINGS)))
            method = _ORDERINGS[self.ordering]
        else:
            method = -1
            perm = np.ascontiguousarray(self.ordering, dtype=np.int32)
            if not np.array_equal(np.sort(perm), np.arange(n)):
                raise ValueError("The ordering must be a permutation.")
        symbolic = ctypes.c_void_p()
        if self._lib.csolvers_analyze(
                n, indptr, indices, method,
                None if perm is None else perm.ctypes.data,
                self._threads(), ctypes.byref(symbolic)) != 0:
            raise MemoryError("Out of memory.")
        self._symbolic = symbolic
        self._indptr, self._indices = indptr.copy(), indices.copy()

    def factor(self, A: spmatrix) -> 'Cholesky':
        """Factor another matrix.

        The analysis is reused if the sparsity pattern is the same as in the
        previous matrix.

        """
        n, indptr, indices, data = self._prepare(A)
        if (self._symbolic is None
                or self._indptr is None
                or self._indices is None
                or not np.array_equal(indptr, self._indptr)
                or not np.array_equal(indices, self._indices)):
            self._panels = None
            self._analyze(n, indptr, indices)
        panels = self._panels
        self._panels = None  # stays None if the factorization fails
        if panels is None:
            panels = np.empty(int(self._lib.csolvers_info(self._symbolic, 2)))
        bad = ctypes.c_int64()
        status = self._lib.csolvers_factor(
            self._symbolic, indptr, indices, data, panels.ctypes.data,
            self._threads(), _LEVEL, ctypes.byref(bad))
        if status == _NOT_POSDEF:
            raise np.linalg.LinAlgError(
                "The matrix is not positive definite (detected at row {})."
                .format(bad.value))
        if status != 0:
            raise MemoryError("Out of memory.")
        self._panels = panels
        return self

    def solve(self, b: ndarray) -> ndarray:
        """Solve for one (``n``) or more (``n x k``) right-hand sides."""
        if self._panels is None:
            raise RuntimeError("The matrix has not been factored.")
        assert self._indptr is not None
        n = len(self._indptr) - 1
        b = np.asarray(b)
        if b.ndim not in (1, 2) or b.shape[0] != n:
            raise ValueError("The right-hand side has a wrong shape.")
        if np.iscomplexobj(b):
            return self.solve(b.real) + 1j * self.solve(b.imag)
        # C order of the transpose is column-major
        rhs = np.ascontiguousarray(b.T, dtype=np.float64)
        out = np.empty_like(rhs)
        if self._lib.csolvers_solve(self._symbolic, self._panels.ctypes.data,
                                    rhs, out, 1 if b.ndim == 1 else b.shape[1],
                                    self._threads(), _LEVEL) != 0:
            raise MemoryError("Out of memory.")
        return out if b.ndim == 1 else np.ascontiguousarray(out.T)

    @property
    def nnz(self) -> int:
        """Number of entries in the factor, including zeros of supernodes."""
        return int(self._lib.csolvers_info(self._symbolic, 1))

    @property
    def flops(self) -> float:
        """Number of floating point operations in the factorization."""
        return self._lib.csolvers_info(self._symbolic, 3)

    @property
    def perm(self) -> ndarray:
        """The ordering: ``A[p][:, p]`` is factored."""
        assert self._indptr is not None
        perm = np.empty(len(self._indptr) - 1, dtype=np.int32)
        self._lib.csolvers_perm(self._symbolic, perm)
        return perm

    def __repr__(self) -> str:
        if self._symbolic is None or self._indptr is None:
            return "<skfem Cholesky object, not factored>"
        return ("<skfem Cholesky object, {} rows, {} entries in the factor>"
                .format(len(self._indptr) - 1, self.nnz))


def _identical(A, B) -> bool:
    """Whether two CSR or CSC matrices have the same arrays."""
    return (issparse(A)
            and A.format == B.format
            and A.shape == B.shape
            and np.array_equal(A.indptr, B.indptr)
            and np.array_equal(A.indices, B.indices)
            and np.array_equal(A.data, B.data))


def solver_cholesky(nthreads: int = 0,
                    ordering: Union[str, ndarray] = 'auto',
                    cache_factor: bool = False) -> LinearSolver:
    """Multithreaded sparse Cholesky solver for :func:`skfem.utils.solve`.

    The matrix must be symmetric and positive definite.  If the same solver is
    used again, e.g., in a time stepping loop, the analysis is reused for
    matrices with the same sparsity pattern.  Without a C compiler, e.g., in
    Pyodide, the solver of SciPy is used instead.

    Parameters
    ----------
    nthreads
        Number of threads.  Zero (default) means all cores.
    ordering
        See :class:`Cholesky`.
    cache_factor
        If True, also the factorization is reused when the matrix is equal to
        the previous one, e.g., in a time stepping loop with a constant
        matrix.  The entries are compared, so a modified matrix is always
        factored again; this requires storing a copy of the matrix.  Create the
        solver outside of the loop:

        >>> from skfem.experimental.csolvers import solver_cholesky
        >>> solver = solver_cholesky(cache_factor=True)

    Returns
    -------
    LinearSolver
        A solver function that can be passed to :func:`solve`.  The number of
        threads can be changed by ``solve(..., nthreads=...)``.

    """
    chol: Optional[Cholesky] = None
    cached = None  # the matrix whose factorization is in 'chol'

    def solver(A, b, nthreads=nthreads):
        nonlocal chol, cached
        if not _compiler_available():
            warnings.warn("No C compiler was found, solver_cholesky falls "
                          "back to SciPy.")
            return solver_direct_scipy()(A, b)
        if chol is not None:
            chol.nthreads = int(nthreads)
        if cache_factor and issparse(A) and A.format not in ('csr', 'csc'):
            A = csc_matrix(A)
        if chol is None or cached is None or not _identical(A, cached):
            cached = None  # stays None if the factorization fails
            if chol is None:
                chol = Cholesky(A, nthreads=nthreads, ordering=ordering)
            else:
                chol.factor(A)
            if cache_factor:
                cached = A.copy()  # A can be modified in place
        return chol.solve(b)

    return solver
