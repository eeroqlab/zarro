"""Dimension names written into each array's zarr.json, so plain xarray can open a vault.

Shared by the writers (core.py) and upgrade_vault (reader.py) so both apply the same rule.

- grid dims: a control variable alone on its axis names that dim; variables sharing axis d
  use "dim{d}" and are listed in the readouts' CF "coordinates" attribute
- trailing dims are prefixed with the readout name ("S21.freq"), because xarray dims are
  shared by the whole Dataset and two readouts may have different grids for "freq"
- monitor runs: every array starts with a "time" dim; "_time" is listed in "coordinates"
"""

TIME_DIM = "time"
TIME_UNITS = "s (unix epoch)"

# Readout kind by number of trailing dims (DataKind values); one kind per shape length.
KINDS = ("scalar", "trace", "image", "volume", "array")


def readout_kind(ndim: int) -> str:
    """Kind of a readout with *ndim* trailing dims; ValueError above 4-D."""
    if not 0 <= ndim < len(KINDS):
        raise ValueError(f"readouts have at most {len(KINDS) - 1} dims (array), got {ndim}")
    return KINDS[ndim]


def generic_trailing(n: int) -> list[str]:
    """Names for n unnamed trailing dims: sample / row, col / dim0, dim1, ..."""
    return {1: ["sample"], 2: ["row", "col"]}.get(n, [f"dim{i}" for i in range(n)])


def grid_dims(axes: list[list[str]]) -> list[str]:
    """One name per grid dim, from the variable names on each axis (in axis order)."""
    return [names[0] if len(names) == 1 else f"dim{d}" for d, names in enumerate(axes)]


def coordinates_attr(axes: list[list[str]]) -> str | None:
    """CF "coordinates" value naming the variables that share an axis, or None."""
    shared = [name for names in axes if len(names) > 1 for name in names]
    return " ".join(shared) or None


def trailing_dims(readout: str, names, n: int) -> list[str]:
    """Names of a readout's n trailing dims: its named dims, then generic ones."""
    return [f"{readout}.{d}" for d in (list(names) + generic_trailing(n)[len(names):])[:n]]


def generic_dims(name: str, ndim: int) -> list[str]:
    """Names for an array zarro knows nothing about (add_array, dump)."""
    return [f"{name}.dim{i}" for i in range(ndim)]


def array_attrs(units=None, coordinates=None) -> dict:
    attrs = {}
    if isinstance(units, str):
        attrs["units"] = units
    if coordinates:
        attrs["coordinates"] = coordinates
    return attrs
