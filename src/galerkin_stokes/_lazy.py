"""Lazy attribute loading, so the NumPy core imports without JAX or matplotlib."""

import importlib


def lazy(package, table, eager=(), submodules=(), hidden=()):
    """__getattr__, __dir__ and the public names for a package whose names live in submodules.

    table       {submodule (relative to package): (names...)}.
    eager       names already in the package namespace, listed by __dir__.
    submodules  submodules imported on first attribute access (package.sub).
    hidden      table names that still resolve but are not listed by __dir__
                or returned as public names (kept for old scripts).
    """
    where = {name: module for module, names in table.items() for name in names}

    def __getattr__(name):
        if name in submodules:
            return importlib.import_module(f"{package}.{name}")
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

    public = sorted((set(where) | set(submodules)) - set(hidden))

    def __dir__():
        return sorted(set(eager) | set(public))

    return __getattr__, __dir__, public


def globals_of(package):
    import sys

    return vars(sys.modules[package])
