"""Lazy attribute loading, so the NumPy core imports without JAX or matplotlib."""

import importlib


def lazy(package, table, eager=()):
    """__getattr__ and __dir__ for a package whose names live in submodules.

    table   {submodule (relative to package): (names...)}.
    eager   names already in the package namespace, listed by __dir__.
    """
    where = {name: module for module, names in table.items() for name in names}

    def __getattr__(name):
        module = where.get(name)
        if module is None:
            raise AttributeError(f"module {package!r} has no attribute {name!r}")
        try:
            value = getattr(importlib.import_module(f"{package}.{module}"), name)
        except ImportError as error:
            missing = getattr(error, "name", None) or "a dependency"
            raise ImportError(f"{package}.{name} needs {missing}; see the extras in "
                              f"pyproject.toml, for example pip install "
                              f"'galerkin_stokes[viz]'.") from error
        globals_of(package)[name] = value
        return value

    def __dir__():
        return sorted(set(eager) | set(where))

    return __getattr__, __dir__, sorted(where)


def globals_of(package):
    import sys

    return vars(sys.modules[package])
