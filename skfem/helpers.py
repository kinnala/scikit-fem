"""Helper functions for defining forms.

The helpers work for :class:`~skfem.element.DiscreteField`, plain arrays and
the dual numbers used by :class:`skfem.ad.NonlinearForm`.

"""

from typing import Union, Optional
import numpy as np
from numpy import ndarray
from skfem.element import DiscreteField
from skfem.element.block_array import BlockArray
from skfem.assembly.form.form import FormExtraParams
from skfem.ad.dual import Dual, stack


FieldOrArray = Union[DiscreteField, ndarray, Dual]


def jump(w: FormExtraParams, *args):
    if not hasattr(w, 'idx'):
        return args
    out = []
    for i, arg in enumerate(args):
        out.append((-1.) ** w.idx[i] * arg)
    return out[0] if len(out) == 1 else tuple(out)


def grad(u: DiscreteField):
    """Gradient."""
    return u.grad


def div(u: DiscreteField):
    """Divergence."""
    if u.div is not None:
        return u.div
    elif u.grad is not None:
        try:
            return np.einsum('ii...', u.grad)
        except ValueError:  # one-dimensional u?
            return u.grad[0]
    raise NotImplementedError


def curl(u: DiscreteField):
    """Curl."""
    if u.curl is not None:
        return u.curl
    elif u.grad is not None:
        if len(u.grad.shape) == 3 and u.grad.shape[0] == 2:
            # curl of scalar field
            return stack([u.grad[1], -u.grad[0]])
        elif len(u.grad.shape) == 4 and u.grad.shape[0] == 2:
            # 2d-curl of vector field
            return u.grad[1, 0] - u.grad[0, 1]
        elif len(u.grad.shape) == 4 and u.grad.shape[0] == 3:
            # full 3d curl
            return stack([
                u.grad[2, 1] - u.grad[1, 2],
                u.grad[0, 2] - u.grad[2, 0],
                u.grad[1, 0] - u.grad[0, 1],
            ])
    raise NotImplementedError


def d(u: DiscreteField):
    """Gradient, divergence or curl."""
    if u.grad is not None:
        return u.grad
    elif u.div is not None:
        return u.div
    elif u.curl is not None:
        return u.curl
    raise NotImplementedError


def sym_grad(u: DiscreteField):
    """Symmetric gradient."""
    return .5 * (u.grad + transpose(u.grad))


def dd(u: DiscreteField):
    """Hessian (for :class:`~skfem.element.ElementGlobal`)."""
    return u.hess


def ddd(u: DiscreteField):
    """Third derivative (for :class:`~skfem.element.ElementGlobal`)."""
    return u.grad3


def dddd(u: DiscreteField):
    """Fourth derivative (for :class:`~skfem.element.ElementGlobal`)."""
    return u.grad4


def inner(u: FieldOrArray, v: FieldOrArray):
    """Inner product between any matching tensors."""
    if isinstance(u, tuple) and isinstance(v, tuple):
        # support for ElementComposite
        out = []
        for i in range(len(v)):
            out.append(inner(u[i], v[i]))
        return sum(out)
    if len(u.shape) == 2:
        return u * v
    elif len(u.shape) == 3:
        return dot(u, v)
    elif len(u.shape) == 4:
        return ddot(u, v)
    raise NotImplementedError


def dot(u: FieldOrArray, v: FieldOrArray):
    """Dot product."""
    return np.einsum('i...,i...', u, v)


def ddot(u: FieldOrArray, v: FieldOrArray):
    """Double dot product."""
    return np.einsum('ij...,ij...', u, v)


def dddot(u: FieldOrArray, v: FieldOrArray):
    """Triple dot product."""
    return np.einsum('ijk...,ijk...', u, v)


def prod(u: FieldOrArray,
         v: FieldOrArray,
         w: Optional[FieldOrArray] = None):
    """Tensor product."""
    if w is None:
        return np.einsum('i...,j...->ij...', u, v)
    return np.einsum('i...,j...,k...->ijk...', u, v, w)


def mul(A: FieldOrArray, x: FieldOrArray):
    """Matrix-matrix or matrix-vector product."""
    if len(A.shape) == len(x.shape) == 4:
        return np.einsum('ij...,jk...->ik...', A, x)
    return np.einsum('ij...,j...->i...', A, x)


def trace(T):
    """Trace of matrix."""
    return np.einsum('ii...', T)


def transpose(T):
    """Transpose of matrix."""
    return np.einsum('ij...->ji...', T)


def eye(w, n):
    """Create diagonal matrix with w on diagonal."""
    if isinstance(w, BlockArray) and len(w.blocks) == 0:
        return BlockArray.zeros((n, n) + w.shape, w.dtype)
    if isinstance(w, Dual):
        zero = np.zeros_like(w.val)
        return stack([stack([w if i == j else zero for j in range(n)])
                      for i in range(n)])
    w = np.asarray(w)
    # off-diagonal zeros are not stored
    return BlockArray((n, n) + w.shape,
                      2,
                      {(i, i): w for i in range(n)},
                      w.dtype)


def identity(w, N=None):
    """Create identity matrix."""
    if N is None:
        if len(w.shape) > 2:
            N = w.shape[-3]
        else:
            raise ValueError("Cannot deduce the size of the identity matrix. "
                             "Give an explicit keyword argument N.")
    return eye(np.ones(w.shape[-2:]), N)


def det(A):
    """Determinant of matrix."""
    if A.shape[0] == 3:
        return (A[0, 0] * (A[1, 1] * A[2, 2] - A[1, 2] * A[2, 1])
                - A[0, 1] * (A[1, 0] * A[2, 2] - A[1, 2] * A[2, 0])
                + A[0, 2] * (A[1, 0] * A[2, 1] - A[1, 1] * A[2, 0]))
    elif A.shape[0] == 2:
        return A[0, 0] * A[1, 1] - A[1, 0] * A[0, 1]
    elif A.shape[0] == 1:
        return A[0, 0]
    raise NotImplementedError


def inv(A):
    """Inverse of matrix."""
    detA = det(A)
    if A.shape[0] == 3:
        return stack([
            stack([A[1, 1] * A[2, 2] - A[1, 2] * A[2, 1],
                   A[0, 2] * A[2, 1] - A[0, 1] * A[2, 2],
                   A[0, 1] * A[1, 2] - A[0, 2] * A[1, 1]]),
            stack([A[1, 2] * A[2, 0] - A[1, 0] * A[2, 2],
                   A[0, 0] * A[2, 2] - A[0, 2] * A[2, 0],
                   A[0, 2] * A[1, 0] - A[0, 0] * A[1, 2]]),
            stack([A[1, 0] * A[2, 1] - A[1, 1] * A[2, 0],
                   A[0, 1] * A[2, 0] - A[0, 0] * A[2, 1],
                   A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]]),
        ]) / detA
    elif A.shape[0] == 2:
        return stack([stack([A[1, 1], -A[0, 1]]),
                      stack([-A[1, 0], A[0, 0]])]) / detA
    elif A.shape[0] == 1:
        return stack([stack([1. / A[0, 0]])])
    raise NotImplementedError


def cross(A, B):
    """Cross product."""
    if A.shape[0] == 2:
        return A[0] * B[1] - A[1] * B[0]
    if A.shape[0] == 3:
        return stack([
            A[1] * B[2] - A[2] * B[1],
            A[2] * B[0] - A[0] * B[2],
            A[0] * B[1] - A[1] * B[0],
        ])
    raise NotImplementedError
