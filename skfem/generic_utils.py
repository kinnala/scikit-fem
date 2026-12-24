import warnings

import numpy as np

from numpy import ndarray


def hash_args(*args):
    """Return a tuple of hashes, with numpy support."""
    return tuple(hash(arg.tobytes())
                 if isinstance(arg, ndarray)
                 else hash(arg) for arg in args)


class OrientedBoundary(ndarray):
    """An array of facet indices with orientation."""

    def __new__(cls, indices, ori):
        obj = np.asarray(indices).view(cls)
        obj.ori = np.array(ori, dtype=int)
        assert len(obj) == len(obj.ori)
        return obj

    def __array_finalize__(self, obj):
        if obj is None:
            return
        self.ori = getattr(obj, 'ori', None)


class Removed:

    __slots__ = ("_version", "_message", "_era", "_qualname", "__doc__")

    def __init__(self, qualname=None, *, version, message, era=None):
        self._qualname = qualname
        self._version = version
        self._message = message
        self._era = era
        self.__doc__ = f"Removed in {version}. {message}"

    def __set_name__(self, owner, name):
        # fires only for assignment inside a class body
        if self._qualname is None:
            self._qualname = f"{owner.__qualname__}.{name}"

    def _die(self, *args, **kwargs):
        from skfem import __version__          # lazy: avoids a circular import
        msg = (f"{self._qualname} was removed in scikit-fem {self._version} "
               f"(you are running {__version__}).\n{self._message}")
        if self._era is not None:
            msg += (f"\nThis is {self._era} API")
        raise AttributeError(msg)

    def __get__(self, obj, objtype=None):
        # class-level access must stay quiet for autodoc and getmembers
        if obj is None:
            return self
        self._die()

    __call__ = _die

    def __repr__(self):
        return f"<removed in {self._version}: {self._qualname}>"


def deprecated_alias(target, name, replacement, version):
    """Create a deprecated alias of a class.

    The alias can be imported, and also star-imported, without warnings.
    Instantiating it emits a ``DeprecationWarning`` and returns an instance
    of ``target`` itself, so the resulting objects are indistinguishable
    from those created through ``target``.  Consequently, ``isinstance``
    and ``issubclass`` treat the alias as ``target``.  Subclassing the alias
    works, and instantiating such subclasses also emits the warning.

    Parameters
    ----------
    target
        The class to alias.
    name
        The deprecated name, e.g., ``"BoundaryFacetBasis"``.
    replacement
        The name of the preferred public alternative, e.g., ``"FacetBasis"``.
    version
        The planned removal version.

    """
    message = (f"skfem.{name} is deprecated and will be removed in "
               f"scikit-fem {version}. Use skfem.{replacement} instead; "
               f"it is a drop-in replacement.")

    def __new__(cls, *args, **kwargs):
        warnings.warn(message, DeprecationWarning, stacklevel=2)
        if cls is alias:
            return target(*args, **kwargs)
        return super(alias, cls).__new__(cls)

    class AliasMeta(type(target)):

        def __instancecheck__(cls, obj):
            if cls is alias:
                return isinstance(obj, target)
            return super().__instancecheck__(obj)

        def __subclasscheck__(cls, sub):
            if cls is alias:
                return issubclass(sub, target)
            return super().__subclasscheck__(sub)

    alias = AliasMeta(name, (target,), {
        "__new__": __new__,
        "__module__": target.__module__,
        "__doc__": f"Deprecated alias of :class:`{replacement}`.",
    })
    return alias
