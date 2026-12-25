"""Second-order forward-mode dual numbers for linearizing variational forms.

The seed groups are the scalar entries of the trial (A) and test (B)
fields at the quadrature points, e.g., the value and the gradient
components, so that the result of a form evaluation contains the
pointwise coefficients of the linearized form.

A :class:`Dual` holds a value array ``val`` together with

- ``ga``, the first derivatives with respect to the seed group A,
- ``gb``, the first derivatives with respect to the seed group B,
- ``hab``, the mixed second derivatives with respect to A and B.

The derivative axes are leading, i.e. if ``val`` has the shape ``S`` then
``ga`` has the shape ``(Ka,) + S``, ``gb`` has the shape ``(Kb,) + S``, and
``hab`` has the shape ``(Ka, Kb) + S``.  Derivative arrays may contain
singleton axes that broadcast against ``S``, and ``None`` stands for an
identically zero derivative.  If the two seed groups coincide (``gb is ga``)
then ``hab`` is the full Hessian.

The derivatives are usually sparse: a seed is a single scalar entry of a
field and, e.g., the derivative of ``grad(u)[i, j]`` with respect to the
other entries is zero.  Therefore the derivatives are stored, when possible,
as :class:`~skfem.element.block_array.BlockArray` whose sparse axes are the
derivative axes and the component axes of the value, i.e. all axes except the
last two (the elements and the quadrature points).  The operations fall back
to dense arrays if a sparse implementation is not available.

"""
from collections import defaultdict
from itertools import product
from string import ascii_lowercase

import numpy as np
from numpy import ndarray

from skfem.element.block_array import BlockArray


FIELD_ATTRS = (
    'grad',
    'div',
    'curl',
    'hess',
    'grad3',
    'grad4',
    'grad5',
    'grad6',
)


def _const(x):
    """Convert a non-dual operand into a plain ndarray."""
    if isinstance(x, ndarray):
        # e.g. DiscreteField; drop the subclass
        return x.view(ndarray)
    return np.asarray(x)


def _val(x):
    return x.val if isinstance(x, Dual) else _const(x)


def _sparse(*ds):
    """True if all derivatives are sparse."""
    return all(isinstance(d, BlockArray) for d in ds if d is not None)


def _expand_sym(d):
    """Expand an upper-triangular symmetric BlockArray to full form."""
    if not isinstance(d, BlockArray):
        return d
    blocks = dict(d.blocks)
    for k, b in d.blocks.items():
        if k[0] != k[1]:
            blocks[(k[1], k[0]) + k[2:]] = b
    return BlockArray(d.shape, d.r, blocks, d.dtype)


def _fold_sym(d):
    """Fold ``d[a, b] + d[b, a]`` into upper-triangular form (``a <= b``)."""
    if isinstance(d, BlockArray):
        blocks = {}
        for k, b in d.blocks.items():
            if k[0] == k[1]:
                key, val = k, b + b
            elif k[0] < k[1]:
                key, val = k, b
            else:
                key, val = (k[1], k[0]) + k[2:], b
            blocks[key] = blocks[key] + val if key in blocks else val
        return BlockArray(d.shape, d.r, blocks, d.dtype)
    return d + np.swapaxes(d, 0, 1)


def _dense(d, sym=False):
    if isinstance(d, BlockArray):
        if sym:
            d = _expand_sym(d)
        return np.asarray(d)
    return d


def _sp_new(lead, cshape, trailing, blocks, dtype=np.float64):
    return BlockArray(tuple(lead) + tuple(cshape) + tuple(trailing),
                      len(lead) + len(cshape),
                      blocks,
                      dtype)


def _sp_parts(d, nlead):
    """Split the shape into the derivative, component and trailing parts."""
    return d.shape[:nlead], d.shape[nlead:d.r], d.shape[d.r:]


def _sp_pad(d, nlead, ndim):
    """Insert singleton component axes, cf. :func:`_pad`."""
    extra = ndim - (d.ndim - nlead)
    if extra <= 0:
        return d
    lead, cshape, trailing = _sp_parts(d, nlead)
    zeros = (0,) * extra
    return _sp_new(lead,
                   (1,) * extra + cshape,
                   trailing,
                   {k[:nlead] + zeros + k[nlead:]: b
                    for k, b in d.blocks.items()},
                   d.dtype)


def _sp_bcast(d, nlead, cshape, trailing=None):
    """Broadcast the component axes to ``cshape`` by repeating blocks."""
    lead, old, oldtrailing = _sp_parts(d, nlead)
    trailing = (oldtrailing if trailing is None
                else np.broadcast_shapes(oldtrailing, trailing))
    if old == tuple(cshape):
        if trailing == oldtrailing:
            return d
        return _sp_new(lead, cshape, trailing, d.blocks, d.dtype)
    blocks = {}
    for k, b in d.blocks.items():
        for c in product(*(range(n) if o == 1 else (i,)
                           for o, n, i in zip(old, cshape, k[nlead:]))):
            blocks[k[:nlead] + c] = b
    return _sp_new(lead, cshape, trailing, blocks, d.dtype)


def _sp_normalize(d, nlead, ndim, sym=False):
    """Make all but the trailing two axes sparse, or else densify."""
    if not isinstance(d, BlockArray):
        return d
    if ndim < 2 or d.ndim != nlead + ndim:
        return _dense(d, sym=sym)
    return d.promote(nlead + ndim - 2)


def _pad(d, nlead, ndim):
    """Insert singleton axes after the derivative axes of ``d``."""
    if isinstance(d, BlockArray):
        return _sp_pad(d, nlead, ndim)
    extra = ndim - (d.ndim - nlead)
    if extra <= 0:
        return d
    return d.reshape(d.shape[:nlead] + (1,) * extra + d.shape[nlead:])


def _full(d, nlead, shape):
    """Broadcast the value part of ``d`` to ``shape`` without copying."""
    d = _pad(d, nlead, len(shape))
    if isinstance(d, BlockArray):
        return _sp_bcast(d,
                         nlead,
                         np.broadcast_shapes(d.shape[nlead:d.r],
                                             shape[:-2]),
                         shape[-2:])
    return np.broadcast_to(d, d.shape[:nlead]
                           + np.broadcast_shapes(d.shape[nlead:], shape))


def _scale(c, d, nlead, ndim, sym=False):
    if d is None:
        return None
    if isinstance(d, BlockArray):
        c = np.asarray(c)
        if c.ndim == 0:
            return BlockArray(d.shape,
                              d.r,
                              {k: c * b for k, b in d.blocks.items()},
                              np.result_type(c, d.dtype))
        ndim = max(ndim, c.ndim)
        if ndim < 2:
            return c * _dense(_pad(d, nlead, ndim), sym=sym)
        d = _sp_pad(d, nlead, ndim)
        c = c.reshape((1,) * (ndim - c.ndim) + c.shape)
        d = _sp_bcast(d,
                      nlead,
                      np.broadcast_shapes(d.shape[nlead:d.r], c.shape[:-2]),
                      c.shape[-2:])
        return BlockArray(d.shape,
                          d.r,
                          {k: b * c[tuple(i if c.shape[j] > 1 else 0
                                          for j, i in enumerate(k[nlead:]))]
                           for k, b in d.blocks.items()},
                          np.result_type(c, d.dtype))
    return c * _pad(d, nlead, ndim)


def _add(nlead, ndim, *ds, sym=False):
    ds = [d for d in ds if d is not None]
    if len(ds) == 0:
        return None
    if _sparse(*ds) and ndim >= 2:
        ds = [_sp_pad(d, nlead, ndim) for d in ds]
        cshape = np.broadcast_shapes(*(d.shape[nlead:d.r] for d in ds))
        trailing = np.broadcast_shapes(*(d.shape[d.r:] for d in ds))
        blocks = {}
        for d in ds:
            for k, b in _sp_bcast(d, nlead, cshape).blocks.items():
                blocks[k] = blocks[k] + b if k in blocks else b
        return _sp_new(ds[0].shape[:nlead],
                       cshape,
                       trailing,
                       blocks,
                       np.result_type(*(d.dtype for d in ds)))
    out = None
    for d in ds:
        d = _pad(_dense(d, sym=sym), nlead, ndim)
        out = d if out is None else out + d
    return out


def _outer(da, db, ndim, sym=False):
    if da is None or db is None:
        return None
    if _sparse(da, db) and ndim >= 2:
        if sym and da is db:
            da = _sp_pad(da, 1, ndim)
            bycomp = defaultdict(list)
            for k, b in da.blocks.items():
                bycomp[k[1:]].append((k[0], b))
            blocks = {}
            for comp, items in bycomp.items():
                for i, (a, ba) in enumerate(items):
                    for b, bb in items[i:]:
                        key = (a, b) + comp if a <= b else (b, a) + comp
                        blocks[key] = ba * bb
            return _sp_new((da.shape[0], da.shape[0]),
                           da.shape[1:da.r],
                           da.shape[da.r:],
                           blocks,
                           da.dtype)
        da, db = _sp_pad(da, 1, ndim), _sp_pad(db, 1, ndim)
        cshape = np.broadcast_shapes(da.shape[1:da.r], db.shape[1:db.r])
        da, db = _sp_bcast(da, 1, cshape), _sp_bcast(db, 1, cshape)
        # only the derivatives of the same component are multiplied
        bycomp = defaultdict(list)
        for k, b in da.blocks.items():
            bycomp[k[1:]].append((k[0], b))
        blocks = {}
        for k, b in db.blocks.items():
            for a, ba in bycomp.get(k[1:], ()):
                blocks[(a, k[0]) + k[1:]] = ba * b
        return _sp_new((da.shape[0], db.shape[0]),
                       cshape,
                       np.broadcast_shapes(da.shape[da.r:], db.shape[db.r:]),
                       blocks,
                       np.result_type(da.dtype, db.dtype))
    da = _pad(_dense(da), 1, ndim)
    db = _pad(_dense(db), 1, ndim)
    return da[:, None] * db[None, :]


def _outer_sym(da, db, ndim):
    """Upper triangle (``a <= b``) of ``da ⊗ db + db ⊗ da``."""
    if da is None or db is None:
        return None
    if _sparse(da, db) and ndim >= 2:
        da, db = _sp_pad(da, 1, ndim), _sp_pad(db, 1, ndim)
        cshape = np.broadcast_shapes(da.shape[1:da.r], db.shape[1:db.r])
        da, db = _sp_bcast(da, 1, cshape), _sp_bcast(db, 1, cshape)
        bycomp = defaultdict(list)
        for k, b in da.blocks.items():
            bycomp[k[1:]].append((k[0], b))
        blocks = {}
        for k, bb in db.blocks.items():
            b_idx, comp = k[0], k[1:]
            for a_idx, ba in bycomp.get(comp, ()):
                key = ((a_idx, b_idx) + comp if a_idx <= b_idx
                       else (b_idx, a_idx) + comp)
                p = ba * bb
                if a_idx == b_idx:
                    p = p + p
                blocks[key] = blocks[key] + p if key in blocks else p
        return _sp_new((da.shape[0], db.shape[0]),
                       cshape,
                       np.broadcast_shapes(da.shape[da.r:], db.shape[db.r:]),
                       blocks,
                       np.result_type(da.dtype, db.dtype))
    da = _pad(_dense(da), 1, ndim)
    db = _pad(_dense(db), 1, ndim)
    p = da[:, None] * db[None, :]
    return p + np.swapaxes(p, 0, 1)


def _sym(*xs):
    """True if the seed groups A and B coincide for all operands."""
    return all(x.gb is x.ga for x in xs if isinstance(x, Dual))


def _hab_for(x, sym):
    """Return ``x``'s Hessian in upper-triangular (if ``sym``) or full form."""
    if not sym:
        return x.hab
    if x._sym_hab or not isinstance(x._hab, BlockArray):
        return x._hab
    return BlockArray(x._hab.shape,
                      x._hab.r,
                      {k: b for k, b in x._hab.blocks.items()
                       if k[0] <= k[1]},
                      x._hab.dtype)


class Dual:
    """Value and derivatives at the quadrature points.

    Trial and test functions passed to the forms are instances of this
    class and they carry the same extra attributes as
    :class:`~skfem.element.DiscreteField`, e.g., ``grad``.

    """

    def __init__(self, val, ga=None, gb=None, hab=None, _sym_hab=False,
                 **attrs):
        self.val = val
        self.ga = ga
        self.gb = gb
        self._hab = hab
        self._sym_hab = _sym_hab and isinstance(hab, BlockArray)
        for attr in FIELD_ATTRS:
            setattr(self, attr, attrs.get(attr, None))

    @property
    def hab(self):
        return _expand_sym(self._hab) if self._sym_hab else self._hab

    @property
    def value(self):
        return Dual(self.val, self.ga, self.gb, self._hab,
                    _sym_hab=self._sym_hab)

    @property
    def shape(self):
        return self.val.shape

    @property
    def ndim(self):
        return self.val.ndim

    @property
    def dtype(self):
        return self.val.dtype

    def __len__(self):
        return len(self.val)

    def __repr__(self):
        return "<skfem Dual object of shape {}>".format(self.val.shape)

    def __array__(self, *args, **kwargs):
        raise TypeError("Cannot convert Dual to ndarray: the operation "
                        "would lose the derivatives.  Use NumPy functions "
                        "or skfem.helpers instead.")

    def zeros(self):
        return np.zeros_like(self.val)

    # arithmetic

    def __add__(self, other):
        return add(self, other)

    def __radd__(self, other):
        return add(other, self)

    def __sub__(self, other):
        return subtract(self, other)

    def __rsub__(self, other):
        return subtract(other, self)

    def __mul__(self, other):
        return multiply(self, other)

    def __rmul__(self, other):
        return multiply(other, self)

    def __truediv__(self, other):
        return divide(self, other)

    def __rtruediv__(self, other):
        return divide(other, self)

    def __pow__(self, other):
        return power(self, other)

    def __rpow__(self, other):
        return power(other, self)

    def __neg__(self):
        return lincomb((-1., self))

    def __pos__(self):
        return self.value

    def __abs__(self):
        return absolute(self)

    def __lt__(self, other):
        return self.val < _val(other)

    def __le__(self, other):
        return self.val <= _val(other)

    def __gt__(self, other):
        return self.val > _val(other)

    def __ge__(self, other):
        return self.val >= _val(other)

    def __eq__(self, other):
        return self.val == _val(other)

    def __ne__(self, other):
        return self.val != _val(other)

    def __getitem__(self, idx):
        if not isinstance(idx, tuple):
            idx = (idx,)
        if any(isinstance(i, Dual) for i in idx):
            raise TypeError("Cannot index using Dual.")
        shape = self.val.shape

        def take(d, nlead, sym=False):
            if d is None:
                return None
            d = _full(d, nlead, shape)
            if isinstance(d, BlockArray):
                ints = len(idx)
                while (ints > 0 and (idx[ints - 1] is Ellipsis
                                     or idx[ints - 1] == slice(None))):
                    ints -= 1
                head = idx[:ints]
                if (len(head) <= len(shape) - 2
                        and all(isinstance(i, (int, np.integer))
                                or i == slice(None)
                                for i in head)):
                    fixed = [(j, int(i) % shape[j])
                             for j, i in enumerate(head)
                             if isinstance(i, (int, np.integer))]
                    drop = {j for j, _ in fixed}
                    newshape = (d.shape[:nlead]
                                + tuple(s
                                        for j, s in enumerate(d.shape[nlead:])
                                        if j not in drop))
                    blocks = {
                        k[:nlead] + tuple(c for j, c in enumerate(k[nlead:])
                                          if j not in drop): b
                        for k, b in d.blocks.items()
                        if all(k[nlead + j] == i for j, i in fixed)
                    }
                    return BlockArray(newshape,
                                      d.r - len(fixed),
                                      blocks,
                                      d.dtype)
                d = _dense(d, sym=sym)
            return d[(slice(None),) * nlead + idx]

        ga = take(self.ga, 1)
        sym = self.gb is self.ga
        hab = take(self._hab, 2, sym=self._sym_hab)
        return Dual(self.val[idx],
                    ga,
                    ga if sym else take(self.gb, 1),
                    hab,
                    _sym_hab=self._sym_hab)

    @property
    def T(self):
        return transpose(self)

    # numpy interoperability

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if method != '__call__' or len(kwargs) > 0:
            return NotImplemented
        if ufunc in _UFUNCS:
            return _UFUNCS[ufunc](*inputs)
        if ufunc in _NONDIFF_UFUNCS:
            return ufunc(*(_val(x) for x in inputs))
        return NotImplemented

    def __array_function__(self, func, types, args, kwargs):
        if func in _FUNCTIONS:
            return _FUNCTIONS[func](*args, **kwargs)
        return NotImplemented


# elementary operations


def lincomb(*terms):
    """Linear combination ``sum(c * x for c, x in terms)``.

    The coefficients ``c`` are constants; the operands ``x`` may be duals.

    """
    val = sum(c * _val(x) for c, x in terms)
    ndim = np.ndim(val)
    duals = [(c, x) for c, x in terms if isinstance(x, Dual)]
    sym = _sym(*(x for _, x in duals))
    ga = _add(1, ndim, *(_scale(c, x.ga, 1, ndim) for c, x in duals))
    if sym:
        gb = ga
    else:
        gb = _add(1, ndim, *(_scale(c, x.gb, 1, ndim) for c, x in duals))
    hab = _add(2, ndim,
               *(_scale(c, _hab_for(x, sym), 2, ndim, sym=sym)
                 for c, x in duals),
               sym=sym)
    return Dual(np.asarray(val), ga, gb, hab, _sym_hab=sym)


def unary(x, f0, f1, f2=None):
    """Chain rule for ``f(x)`` given ``f(x)``, ``f'(x)`` and ``f''(x)``."""
    ndim = np.ndim(f0)
    sym = x.gb is x.ga
    ga = _scale(f1, x.ga, 1, ndim)
    gb = ga if sym else _scale(f1, x.gb, 1, ndim)
    hab = _scale(f1, _hab_for(x, sym), 2, ndim, sym=sym)
    if f2 is not None:
        hab = _add(2, ndim, hab,
                   _scale(f2, _outer(x.ga, x.gb, ndim, sym=sym),
                          2, ndim, sym=sym),
                   sym=sym)
    return Dual(np.asarray(f0), ga, gb, hab, _sym_hab=sym)


def add(x, y):
    return lincomb((1., x), (1., y))


def subtract(x, y):
    return lincomb((1., x), (-1., y))


def multiply(x, y):
    if not isinstance(x, Dual):
        return lincomb((_const(x), y))
    if not isinstance(y, Dual):
        return lincomb((_const(y), x))
    val = x.val * y.val
    ndim = val.ndim
    sym = _sym(x, y)
    ga = _add(1, ndim, _scale(y.val, x.ga, 1, ndim),
              _scale(x.val, y.ga, 1, ndim))
    if sym:
        gb = ga
        hab = _add(2, ndim,
                   _scale(y.val, _hab_for(x, True), 2, ndim, sym=True),
                   _scale(x.val, _hab_for(y, True), 2, ndim, sym=True),
                   _outer_sym(x.ga, y.ga, ndim),
                   sym=True)
    else:
        gb = _add(1, ndim, _scale(y.val, x.gb, 1, ndim),
                  _scale(x.val, y.gb, 1, ndim))
        hab = _add(2, ndim,
                   _scale(y.val, x.hab, 2, ndim),
                   _scale(x.val, y.hab, 2, ndim),
                   _outer(x.ga, y.gb, ndim),
                   _outer(y.ga, x.gb, ndim))
    return Dual(val, ga, gb, hab, _sym_hab=sym)


def reciprocal(x):
    r = 1. / x.val
    return unary(x, r, -r ** 2, 2. * r ** 3)


def divide(x, y):
    if not isinstance(y, Dual):
        return lincomb((1. / _const(y), x))
    return multiply(x, reciprocal(y))


def power(x, y):
    if not isinstance(y, Dual):
        y = _const(y)
        if y.ndim == 0:
            if y == 0:
                return np.ones_like(x.val)
            if y == 1:
                return x.value
            if y == 2:
                return multiply(x, x)
        return unary(x,
                     x.val ** y,
                     y * x.val ** (y - 1),
                     y * (y - 1) * x.val ** (y - 2))
    if not isinstance(x, Dual):
        x = _const(x)
        f = x ** y.val
        return unary(y, f, f * np.log(x), f * np.log(x) ** 2)
    return exp(multiply(y, log(x)))


def _maxweight(x, y):
    xv, yv = _val(x), _val(y)
    wx = np.where(xv > yv, 1., np.where(xv == yv, .5, 0.))
    return wx, 1. - wx


def maximum(x, y):
    wx, wy = _maxweight(x, y)
    return lincomb((wx, x), (wy, y))


def minimum(x, y):
    wy, wx = _maxweight(x, y)
    return lincomb((wx, x), (wy, y))


def _where_deriv(cond, dx, dy, nlead, ndim, sym=False):
    if dx is None and dy is None:
        return None
    if _sparse(dx, dy) and ndim >= 2:
        c = cond.reshape((1,) * (ndim - cond.ndim) + cond.shape)
        if dx is not None:
            dx = _sp_pad(dx, nlead, ndim)
        if dy is not None:
            dy = _sp_pad(dy, nlead, ndim)
        ds = [d for d in (dx, dy) if d is not None]
        cshape = np.broadcast_shapes(
            c.shape[:-2], *(d.shape[nlead:d.r] for d in ds)
        )
        trailing = np.broadcast_shapes(
            c.shape[-2:], *(d.shape[d.r:] for d in ds)
        )
        dx = _sp_bcast(dx, nlead, cshape, trailing) if dx is not None else None
        dy = _sp_bcast(dy, nlead, cshape, trailing) if dy is not None else None
        lead = ds[0].shape[:nlead]
        dtype = np.result_type(*(d.dtype for d in ds))
        keys = set(dx.blocks if dx is not None else ()) | set(
            dy.blocks if dy is not None else ()
        )
        blocks = {}
        for k in keys:
            ck = c[tuple(i if c.shape[j] > 1 else 0
                         for j, i in enumerate(k[nlead:]))]
            bx = dx.blocks.get(k, 0.) if dx is not None else 0.
            by = dy.blocks.get(k, 0.) if dy is not None else 0.
            blocks[k] = np.where(ck, bx, by)
        return _sp_new(lead, cshape, trailing, blocks, dtype)
    dx = 0. if dx is None else _pad(_dense(dx, sym=sym), nlead, ndim)
    dy = 0. if dy is None else _pad(_dense(dy, sym=sym), nlead, ndim)
    return np.where(cond, dx, dy)


def where(cond, x, y):
    cond = np.asarray(_val(cond), dtype=bool)
    val = np.where(cond, _val(x), _val(y))
    if not isinstance(x, Dual) and not isinstance(y, Dual):
        return val
    ndim = val.ndim
    sym = _sym(x, y)
    xga = x.ga if isinstance(x, Dual) else None
    yga = y.ga if isinstance(y, Dual) else None
    ga = _where_deriv(cond, xga, yga, 1, ndim)
    if sym:
        gb = ga
    else:
        xgb = x.gb if isinstance(x, Dual) else None
        ygb = y.gb if isinstance(y, Dual) else None
        gb = _where_deriv(cond, xgb, ygb, 1, ndim)
    xh = _hab_for(x, sym) if isinstance(x, Dual) else None
    yh = _hab_for(y, sym) if isinstance(y, Dual) else None
    hab = _where_deriv(cond, xh, yh, 2, ndim, sym=sym)
    return Dual(val, ga, gb, hab, _sym_hab=sym)


def sqrt(x):
    s = np.sqrt(x.val)
    return unary(x, s, .5 / s, -.25 / s ** 3)


def cbrt(x):
    c = np.cbrt(x.val)
    return unary(x, c, 1. / (3. * c ** 2), -2. / (9. * c ** 5))


def exp(x):
    e = np.exp(x.val)
    return unary(x, e, e, e)


def expm1(x):
    e = np.exp(x.val)
    return unary(x, np.expm1(x.val), e, e)


def log(x):
    r = 1. / x.val
    return unary(x, np.log(x.val), r, -r ** 2)


def log1p(x):
    r = 1. / (1. + x.val)
    return unary(x, np.log1p(x.val), r, -r ** 2)


def sin(x):
    s, c = np.sin(x.val), np.cos(x.val)
    return unary(x, s, c, -s)


def cos(x):
    s, c = np.sin(x.val), np.cos(x.val)
    return unary(x, c, -s, -c)


def tan(x):
    t = np.tan(x.val)
    return unary(x, t, 1. + t ** 2, 2. * t * (1. + t ** 2))


def sinh(x):
    s, c = np.sinh(x.val), np.cosh(x.val)
    return unary(x, s, c, s)


def cosh(x):
    s, c = np.sinh(x.val), np.cosh(x.val)
    return unary(x, c, s, c)


def tanh(x):
    t = np.tanh(x.val)
    return unary(x, t, 1. - t ** 2, -2. * t * (1. - t ** 2))


def arcsin(x):
    r = 1. / np.sqrt(1. - x.val ** 2)
    return unary(x, np.arcsin(x.val), r, x.val * r ** 3)


def arccos(x):
    r = 1. / np.sqrt(1. - x.val ** 2)
    return unary(x, np.arccos(x.val), -r, -x.val * r ** 3)


def arctan(x):
    r = 1. / (1. + x.val ** 2)
    return unary(x, np.arctan(x.val), r, -2. * x.val * r ** 2)


def absolute(x):
    return lincomb((np.sign(x.val), x))


def square(x):
    return multiply(x, x)


def negative(x):
    return lincomb((-1., x))


def positive(x):
    return x.value


# multilinear operations


def _explicit(subscripts, nops):
    """Make einsum subscripts explicit, i.e. add '->' if missing."""
    subscripts = subscripts.replace(' ', '')
    if '->' in subscripts:
        return subscripts
    inputs = subscripts.split(',')
    letters = ''.join(inputs).replace('.', '')
    out = ''.join(sorted(c for c in set(letters) if letters.count(c) == 1))
    if '...' in subscripts:
        out = '...' + out
    return subscripts + '->' + out


def einsum(subscripts, *operands, **kwargs):
    """Dual-aware :func:`numpy.einsum` which is multilinear in operands."""
    subscripts = _explicit(subscripts, len(operands))
    ins, out = subscripts.split('->')
    ins = ins.split(',')
    vals = [_val(x) for x in operands]
    val = np.einsum(subscripts, *vals, **kwargs)
    # letters for the derivative axes
    a, b = [c for c in ascii_lowercase if c not in subscripts][:2]

    def full_arr(arr, x, nlead):
        return _full(arr, nlead, x.val.shape)

    def deriv(prefixes, outprefix, ops, sym=False):
        spec = (','.join(p + s for p, s in zip(prefixes, ins))
                + '->' + outprefix + out)
        # sparse derivatives are contracted blockwise by BlockArray
        return _sp_normalize(np.einsum(spec, *ops, **kwargs),
                             len(outprefix),
                             val.ndim,
                             sym=sym)

    n = len(operands)
    duals = [k for k in range(n) if isinstance(operands[k], Dual)]
    sym = _sym(*operands)
    # keep only the upper triangle if the contraction is done blockwise, i.e.,
    # if none of the (sparse) component axes is hidden inside the ellipsis
    sym_hab = (sym and val.ndim >= 2 and not kwargs
               and all(BlockArray._einsum_subscript.match(s)
                       for s in ins + [out])
               and all(len(ins[k]) - len('...') >= vals[k].ndim - 2
                       for k in duals))

    def first(attr, letter):
        res = None
        for k in duals:
            d = getattr(operands[k], attr)
            if d is None:
                continue
            ops = list(vals)
            ops[k] = full_arr(d, operands[k], 1)
            pre = [''] * n
            pre[k] = letter
            res = _add(1, val.ndim, res, deriv(pre, letter, ops))
        return res

    ga = first('ga', a)
    gb = ga if sym else first('gb', b)
    hab = None
    for idx_k, k in enumerate(duals):
        hk = _hab_for(operands[k], sym_hab)
        if hk is not None:
            ops = list(vals)
            ops[k] = full_arr(hk, operands[k], 2)
            pre = [''] * n
            pre[k] = a + b
            hab = _add(2, val.ndim, hab,
                       deriv(pre, a + b, ops, sym=sym_hab),
                       sym=sym_hab)
        m_range = duals[idx_k + 1:] if sym else duals
        for m in m_range:
            if (m == k
                    or operands[k].ga is None
                    or operands[m].gb is None):
                continue
            ops = list(vals)
            ops[k] = full_arr(operands[k].ga, operands[k], 1)
            ops[m] = full_arr(operands[m].gb, operands[m], 1)
            pre = [''] * n
            pre[k] = a
            pre[m] = b
            term = deriv(pre, a + b, ops)
            if sym:
                term = _fold_sym(term)
                if not sym_hab and isinstance(term, BlockArray):
                    term = _expand_sym(term)
            hab = _add(2, val.ndim, hab, term, sym=sym_hab)
    return Dual(val, ga, gb, hab, _sym_hab=sym_hab)


def _linear(x, fun, nlead_fun, comp_fun=None):
    """Apply a linear map defined on the value part of ``x``.

    The optional ``comp_fun`` maps the component indices of a sparse
    derivative to the component indices of the result, or returns ``None``
    if the map cannot be applied blockwise.

    """
    shape = x.val.shape
    newval = fun(x.val)
    ncomp = len(shape) - 2
    newcshape = (None if comp_fun is None or ncomp < 0
                 else comp_fun(shape[:ncomp]))

    def apply(d, nlead, sym=False):
        if d is None:
            return None
        d = _full(d, nlead, shape)
        if isinstance(d, BlockArray) and newcshape is not None:
            blocks = {}
            for k, b in d.blocks.items():
                c = comp_fun(k[nlead:], key=True)
                if c is None:
                    continue
                key = k[:nlead] + c
                blocks[key] = blocks[key] + b if key in blocks else b
            return _sp_new(d.shape[:nlead],
                           newcshape,
                           d.shape[d.r:],
                           blocks,
                           d.dtype)
        return nlead_fun(_dense(d, sym=sym), nlead)

    ga = apply(x.ga, 1)
    sym = x.gb is x.ga
    hab = apply(x._hab, 2, sym=x._sym_hab)
    return Dual(newval,
                ga,
                ga if sym else apply(x.gb, 1),
                hab,
                _sym_hab=x._sym_hab)


def _sum(x, axis=None, **kwargs):
    if not isinstance(x, Dual):
        return np.sum(x, axis=axis, **kwargs)
    ndim = x.val.ndim
    if axis is None:
        axis = tuple(range(ndim))
    elif not isinstance(axis, tuple):
        axis = (axis,)
    axis = tuple(ax % ndim for ax in axis)

    def comp_fun(c, key=False):
        # summing over the components only
        return tuple(i for j, i in enumerate(c) if j not in axis)

    return _linear(x,
                   lambda v: np.sum(v, axis=axis, **kwargs),
                   lambda d, n: np.sum(d, axis=tuple(ax + n for ax in axis),
                                       **kwargs),
                   comp_fun if (not kwargs and len(axis) > 0
                                and max(axis) < ndim - 2) else None)


def transpose(x, axes=None):
    ndim = x.val.ndim
    if axes is None:
        axes = tuple(range(ndim))[::-1]
    axes = tuple(range(ndim)[ax] for ax in axes)

    def comp_fun(c, key=False):
        return tuple(c[ax] for ax in axes[:ndim - 2])

    return _linear(x,
                   lambda v: np.transpose(v, axes),
                   lambda d, n: np.transpose(
                       d, tuple(range(n)) + tuple(ax + n for ax in axes)),
                   comp_fun if tuple(axes[ndim - 2:]) == (ndim - 2, ndim - 1)
                   else None)


def trace(x, offset=0, axis1=0, axis2=1):
    ndim = x.val.ndim
    axis1, axis2 = axis1 % ndim, axis2 % ndim

    def comp_fun(c, key=False):
        if key and c[axis1] != c[axis2]:
            return None  # off-diagonal
        return tuple(i for j, i in enumerate(c) if j not in (axis1, axis2))

    return _linear(x,
                   lambda v: np.trace(v, offset, axis1, axis2),
                   lambda d, n: np.trace(d, offset, axis1 + n, axis2 + n),
                   comp_fun if (offset == 0
                                and axis1 != axis2
                                and max(axis1, axis2) < ndim - 2) else None)


def stack(arrays, axis=0):
    """Dual-aware :func:`numpy.stack`."""
    arrays = list(arrays)
    vals = np.broadcast_arrays(*(_val(x) for x in arrays))
    val = np.stack(vals, axis=axis)
    duals = [x for x in arrays if isinstance(x, Dual)]
    if len(duals) == 0:
        return val
    shape = vals[0].shape
    axis = axis % val.ndim
    sym = _sym(*duals)

    def combine(attr, nlead, sym_hab=False):
        get = ((lambda x: _hab_for(x, sym_hab))
               if attr == 'hab' else (lambda x: getattr(x, attr)))
        ds = [get(x) for x in duals]
        if all(d is None for d in ds):
            return None
        lead = next(d for d in ds if d is not None).shape[:nlead]
        dtype = np.result_type(*(d.dtype for d in ds if d is not None))
        if _sparse(*ds) and axis <= len(shape) - 2:
            # the new axis is a component axis
            blocks = {}
            trailing = shape[-2:]
            for p, x in enumerate(arrays):
                d = get(x) if isinstance(x, Dual) else None
                if d is None:
                    continue
                d = _full(d, nlead, shape)
                trailing = np.broadcast_shapes(trailing, d.shape[d.r:])
                for k, b in d.blocks.items():
                    blocks[k[:nlead + axis] + (p,) + k[nlead + axis:]] = b
            return _sp_new(lead,
                           shape[:axis] + (len(arrays),) + shape[axis:-2],
                           trailing,
                           blocks,
                           dtype)
        zero = np.zeros(lead + shape, dtype=dtype)
        out = []
        for x in arrays:
            d = (_dense(get(x), sym=sym_hab)
                 if isinstance(x, Dual) else None)
            out.append(zero if d is None else
                       np.broadcast_to(_pad(d, nlead, len(shape)),
                                       lead + shape))
        return np.stack(out, axis=axis + nlead)

    ga = combine('ga', 1)
    hab = combine('hab', 2, sym_hab=sym)
    return Dual(val,
                ga,
                ga if sym else combine('gb', 1),
                hab,
                _sym_hab=sym)


def zeros_like(x, *args, **kwargs):
    return np.zeros_like(_val(x), *args, **kwargs)


def ones_like(x, *args, **kwargs):
    return np.ones_like(_val(x), *args, **kwargs)


def _shape(x):
    return np.shape(_val(x))


def _ndim(x):
    return np.ndim(_val(x))


_UFUNCS = {
    np.add: add,
    np.subtract: subtract,
    np.multiply: multiply,
    np.divide: divide,
    np.true_divide: divide,
    np.power: power,
    np.float_power: power,
    np.maximum: maximum,
    np.minimum: minimum,
    np.fmax: maximum,
    np.fmin: minimum,
    np.negative: negative,
    np.positive: positive,
    np.absolute: absolute,
    np.square: square,
    np.reciprocal: reciprocal,
    np.sqrt: sqrt,
    np.cbrt: cbrt,
    np.exp: exp,
    np.expm1: expm1,
    np.log: log,
    np.log1p: log1p,
    np.sin: sin,
    np.cos: cos,
    np.tan: tan,
    np.sinh: sinh,
    np.cosh: cosh,
    np.tanh: tanh,
    np.arcsin: arcsin,
    np.arccos: arccos,
    np.arctan: arctan,
}

# piecewise constant functions and predicates: evaluated on values only
_NONDIFF_UFUNCS = {
    np.sign,
    np.floor,
    np.ceil,
    np.rint,
    np.greater,
    np.greater_equal,
    np.less,
    np.less_equal,
    np.equal,
    np.not_equal,
    np.isnan,
    np.isinf,
    np.isfinite,
}

_FUNCTIONS = {
    np.einsum: einsum,
    np.sum: _sum,
    np.transpose: transpose,
    np.trace: trace,
    np.stack: stack,
    np.where: where,
    np.zeros_like: zeros_like,
    np.ones_like: ones_like,
    np.shape: _shape,
    np.ndim: _ndim,
}
