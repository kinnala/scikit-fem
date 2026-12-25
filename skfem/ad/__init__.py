"""Linearization of nonlinear forms using automatic differentiation.

The trial and test functions are represented using second-order
forward-mode dual numbers (see :class:`~skfem.ad.dual.Dual`)
which are seeded with respect to the scalar entries of the fields at
the quadrature points, e.g., the value and the gradient components.

An evaluation of the form gives the pointwise coefficients of the
linearized form which are then contracted with the basis functions,
similarly to :class:`~skfem.assembly.BilinearForm`.  NumPy functions
can be applied to the dual numbers directly.

"""
import weakref

import numpy as np
from numpy import ndarray
from scipy.sparse import coo_matrix, csr_matrix

from skfem.assembly.form.form import Form, FormExtraParams
from skfem.assembly.form.coo_data import COOData
from skfem.element.block_array import BlockArray
from .dual import Dual, FIELD_ATTRS


_basis_cache = weakref.WeakKeyDictionary()


def _cached(basis, name, make):
    try:
        entry = _basis_cache.get(basis)
        if entry is None:
            entry = _basis_cache[basis] = {}
    except TypeError:
        return make()
    if name not in entry:
        entry[name] = make()
    return entry[name]


def _basis_structure(basis):
    """Precompute seed layout and basis-function groups for ``basis``."""
    nt = basis.nelems
    dx = basis.dx
    nq = dx.shape[-1]
    Nbfun = basis.Nbfun

    # the scalar entries of all fields are the seeds; find their layout
    slots = []
    # example 'slots' for 3D Taylor-Hood:
    # | field | attr  | shape  | offset | size |
    # |-------+-------+--------+--------+------|
    # | u     | value | (3,)   |      0 |    3 |
    # | u     | grad  | (3, 3) |      3 |    9 |
    # | p     | value | ()     |     12 |    1 |
    # | p     | grad  | (3,)   |     13 |    3 |
    K = 0
    for field in basis.basis[0]:
        slots.append([])
        for n, arr in enumerate(field.astuple):
            if arr is None:
                continue
            shape = arr.shape[:-2]
            size = int(np.prod(shape))
            slots[-1].append((n, shape, K, size))
            K += size

    # basis functions sampled at the seeds; most entries are zero, e.g.,
    # a component of ElementVector touches only its own seeds
    samples = []
    for i in range(Nbfun):
        sample = {}
        for k, field in enumerate(slots):
            for n, shape, offset, size in field:
                f = basis.basis[i][k].get(n)
                if isinstance(f, BlockArray):
                    f = f.promote(len(shape))
                    for key, b in f.blocks.items():
                        ix = (np.ravel_multi_index(key, shape)
                              if len(key) > 0 else 0)
                        sample[offset + int(ix)] = b
                else:
                    f = np.broadcast_to(f, shape + (nt, nq))
                    f = f.reshape(size, nt, nq)
                    for j in range(size):
                        sample[offset + j] = f[j]
        samples.append(sample)

    # group the basis functions by the seeds they touch
    grouped = {}
    for i, sample in enumerate(samples):
        grouped.setdefault(tuple(sorted(sample)), []).append(i)
    groups = []
    for seeds, ixs in grouped.items():
        phi = np.array([
            [np.broadcast_to(samples[i][a], (nt, nq)) for a in seeds]
            for i in ixs
        ])
        groups.append((np.array(ixs), list(seeds), phi, phi * dx))

    return slots, K, groups


def _basis_sparsity(basis):
    """Precompute CSR sparsity pattern and COO-to-CSR scatter map."""
    dofs = basis.element_dofs
    Nbfun, nt = dofs.shape
    rows = np.broadcast_to(dofs[None, :, :], (Nbfun, Nbfun, nt)).ravel()
    cols = np.broadcast_to(dofs[:, None, :], (Nbfun, Nbfun, nt)).ravel()
    pat = coo_matrix(
        (np.ones(len(rows), dtype=np.int8), (rows, cols)),
        shape=(basis.N, basis.N),
    ).tocsr()
    pat.sort_indices()
    indptr, indices = pat.indptr, pat.indices
    csr_rows = np.repeat(np.arange(basis.N, dtype=np.int64), np.diff(indptr))
    csr_keys = csr_rows * basis.N + indices
    coo_keys = rows.astype(np.int64) * basis.N + cols
    scatter = np.searchsorted(csr_keys, coo_keys).astype(np.int32)
    return indptr, indices, scatter


def _bincount(indices, weights, minlength, dtype):
    if np.iscomplexobj(weights):
        out = (np.bincount(indices, weights=weights.real, minlength=minlength)
               + 1j * np.bincount(indices, weights=weights.imag,
                                  minlength=minlength))
    else:
        out = np.bincount(indices, weights=weights, minlength=minlength)
    return out.astype(dtype, copy=False)


class NonlinearForm(Form):
    """A nonlinear form linearized using automatic differentiation.

    The form is either ``form(u, v, w)``, linear in the test function
    ``v``, or ``form(u, w)`` with the keyword argument
    ``hessian=True``, an energy functional whose first variation gives
    the residual and second variation gives the Jacobian.

    Parameters
    ----------
    hessian
        If ``True``, treat ``form(u, w)`` as an energy functional whose
        first and second variations give the residual and Jacobian.
    cache_sparsity
        If ``True``, cache the CSR sparsity pattern and scatter map per
        basis on the first call to :meth:`assemble`, avoiding repeated
        COO-to-CSR sorting in Newton loops.

    """

    def assemble(self, basis, x=None, **kwargs):
        """Assemble the Jacobian and the right-hand side.

        Parameters
        ----------
        basis
            The basis used for all variables.
        x
            Optional point at which the form is linearized, default is zero.

        """
        dofs = self._distributed_dofs(basis)
        if self.params.get('cache_sparsity', False) and dofs is None:
            data, data1 = self._assemble_local(basis, x=x, **kwargs)
            indptr, indices, scatter = _cached(
                basis, 'sparsity', lambda: _basis_sparsity(basis)
            )
            csr_data = _bincount(scatter, data.ravel(), len(indices),
                                 self.dtype)
            # copy: in-place changes to the matrix must not alter the cache
            mat = csr_matrix((csr_data, indices.copy(), indptr.copy()),
                             shape=(basis.N, basis.N))
            vec = _bincount(basis.element_dofs.ravel(), -data1.ravel(),
                            basis.N, self.dtype)
            return mat, vec
        mat, vec = self._assemble(basis, x=x, **kwargs)
        if dofs is not None:
            return (
                COOData(*mat)._todistributed(dofs),
                COOData(*vec)._todistributed(dofs),
            )
        return (
            COOData._assemble_scipy_csr(*mat),
            COOData(*vec).todefault()
        )

    def elemental(self, basis, x=None, **kwargs):
        """Return COOData for the Jacobian and the right-hand side.

        Parameters
        ----------
        basis
            The basis used for all variables.
        x
            Optional point at which the form is linearized, default is zero.

        """
        mat, vec = self._assemble(basis, x=x, **kwargs)
        return COOData(*mat), COOData(*vec)

    def _assemble_local(self, basis, x=None, **kwargs):

        if x is None:
            x = basis.zeros()
        if isinstance(x, ndarray):
            x = basis.interpolate(x)
        if not isinstance(x, tuple):
            x = (x,)

        nt = basis.nelems
        nq = basis.dx.shape[-1]
        Nbfun = basis.Nbfun

        w = FormExtraParams({
            **basis.default_parameters(),
            **self._normalize_asm_kwargs(kwargs, basis),
        })

        slots, K, groups = _cached(
            basis, 'structure', lambda: _basis_structure(basis)
        )

        one = np.ones((1, 1))

        def seed(shape, offset, size):
            # each seed is a single entry: store the nonzeros only
            return BlockArray((K,) + shape + (1, 1),
                              1 + len(shape),
                              {(offset + j,) + ix: one
                               for j, ix in enumerate(np.ndindex(*shape))})

        def make_fields(values, group):
            out = []
            for k, field in enumerate(slots):
                parts = {}
                for n, shape, offset, size in field:
                    if values is None:
                        val = np.zeros(shape + (1, 1))
                    else:
                        val = np.asarray(values[k].get(n))
                    s = seed(shape, offset, size)
                    if group == 'a':
                        parts[n] = Dual(val, ga=s)
                    elif group == 'b':
                        parts[n] = Dual(val, gb=s)
                    else:
                        parts[n] = Dual(val, ga=s, gb=s)
                main = parts.pop(0, None)
                if main is None:
                    raise NotImplementedError("Fields without values are "
                                              "not supported.")
                for n in parts:
                    setattr(main, FIELD_ATTRS[n - 1], parts[n])
                out.append(main)
            return out

        symmetric = bool(self.params.get('hessian', False))
        if symmetric:
            # energy functional: both seed groups are the trial function
            out = self.form(*make_fields(x, 'ab'), w)
            res = out.ga if isinstance(out, Dual) else None
        else:
            # the form is linear in the test function, evaluate at zero
            out = self.form(*make_fields(x, 'a'),
                            *make_fields(None, 'b'),
                            w)
            res = out.gb if isinstance(out, Dual) else None
        jac = out._hab if isinstance(out, Dual) else None
        jac_sym = isinstance(out, Dual) and out._sym_hab

        def restrict(d, *seeds, sym=False):
            """Entries of the derivative ``d`` at the given seeds."""
            if isinstance(d, BlockArray):
                out = np.zeros(tuple(len(s) for s in seeds) + (nt, nq),
                               dtype=d.dtype)
                pos = [{a: j for j, a in enumerate(s)} for s in seeds]
                for key, b in d.blocks.items():
                    try:
                        out[tuple(p[a] for p, a in zip(pos, key))] = b
                    except KeyError:
                        pass
                    if sym and key[0] != key[1]:
                        try:
                            out[pos[0][key[1]], pos[1][key[0]]] = b
                        except KeyError:
                            pass
                return out
            d = np.broadcast_to(d, (K,) * len(seeds) + (nt, nq))
            return d[np.ix_(*seeds)]

        dtype = self.dtype
        data = np.zeros((Nbfun, Nbfun, nt), dtype=dtype)
        data1 = np.zeros((Nbfun, nt), dtype=dtype)
        for gi, (ixs, seeds, phi, phidx) in enumerate(groups):
            if res is not None:
                data1[ixs] = np.einsum('beq,ibeq->ie',
                                       restrict(res, seeds),
                                       phidx,
                                       optimize=True)
            if jac is None:
                continue
            for gj, (jxs, aseeds, psi, _) in enumerate(groups):
                if symmetric and gj > gi:
                    continue
                # data[j, i] corresponds to trial function j and test
                # function i
                block = np.einsum(
                    'jaeq,iaeq->jie',
                    psi,
                    np.einsum('abeq,ibeq->iaeq',
                              restrict(jac, aseeds, seeds, sym=jac_sym),
                              phidx,
                              optimize=True),
                    optimize=True
                )
                data[np.ix_(jxs, ixs)] = block
                if symmetric and gj < gi:
                    data[np.ix_(ixs, jxs)] = block.transpose(1, 0, 2)

        return data, data1

    def _assemble(self, basis, x=None, **kwargs):
        data, data1 = self._assemble_local(basis, x=x, **kwargs)
        dofs = basis.element_dofs
        Nbfun = basis.Nbfun
        nt = basis.nelems
        rows = np.broadcast_to(dofs[None, :, :], (Nbfun, Nbfun, nt))
        cols = np.broadcast_to(dofs[:, None, :], (Nbfun, Nbfun, nt))

        return (
            (
                np.array([rows.flatten(), cols.flatten()]),
                data.flatten('C'),
                (basis.N, basis.N),
                (basis.Nbfun, basis.Nbfun),
            ),
            (
                np.array([dofs.flatten()]),
                -data1.flatten('C'),
                (basis.N,),
                (basis.Nbfun,)
            )
        )
