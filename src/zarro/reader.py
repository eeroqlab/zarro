"""Read a zarro run directory (``vault.zarr`` plus ``metadata.yaml``) for analysis or viewing.

The reader only needs numpy, zarr and pyyaml. It understands what zarro writes:

- sweeps written with :class:`~zarro.core.ZarrWriter`: one coordinate array per
  control variable and one array per readout, shaped like the sweep grid plus the
  readout's trailing shape;
- time series written with :class:`~zarro.core.StreamingWriter`: a ``_time``
  array and one array per readout that grows along time.

A run can be opened while it is still being written. Zarr fills points that have
not been written with the array's fill value: NaN for float readouts written by
this version, ``0.0`` in older vaults. :meth:`Vault.written_mask` tells written
from unwritten points, and :meth:`Vault.values` returns NaN for the latter.

Vaults also record xarray dimension names in each array's ``zarr.json``, so plain
``xarray.open_zarr`` can read them; :func:`upgrade_vault` adds them to older vaults.

Example
-------
>>> from zarro import open_vault
>>> run = open_vault("data/0007")
>>> run.axes, run.shape
>>> signal = run.values("signal")           # NaN where not written yet
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
import zarr

from . import _dims, _meta
from ._runs import ID_NAME, find_runs, list_dirs

__all__ = ["Axis", "Readout", "Vault", "VaultError", "open_vault", "upgrade_vault"]


_DIM_NAMES = ("sweep", "step", "frame")   # no "volume": that is a readout kind


def _dim_name(d: int, n_dims: int) -> str:
    """Human-readable role name for grid dimension *d* out of *n_dims* total.

    The last axis (highest index) is always "sweep", the second-to-last is
    "step", then "frame"; further dims are "dim{d}". This matches zarro's
    writing convention where the innermost loop has the highest axis index.
    """
    reverse = n_dims - 1 - d
    return _DIM_NAMES[reverse] if reverse < len(_DIM_NAMES) else f"dim{d}"


def _sweep_label(ndim: int) -> str:
    """"1D sweep", "2D step sweep", "3D frame sweep", "4D sweep", ..."""
    role = _dim_name(0, ndim)   # slowest loop = highest-level name
    return f"{ndim}D {role} sweep" if 1 < ndim <= len(_DIM_NAMES) else f"{ndim}D sweep"


class VaultError(Exception):
    """The directory is not a readable zarro run."""


@dataclass
class Axis:
    """One control variable and its sweep coordinates.

    ``run.axes`` is a ``dict[str, Axis]`` keyed by variable name.
    For a multi-control axis (two variables swept together on the same grid
    dimension), both entries share the same ``dim`` value.
    """

    name: str
    values: np.ndarray   # coordinate array, shape (length,)
    unit: str | None
    length: int
    dim: int             # index of the grid dimension this variable spans



@dataclass(frozen=True)
class Readout:
    """One recorded readout. ``shape`` is the trailing shape: ``()`` for a scalar."""

    name: str
    kind: str  # "scalar" | "trace" | "image" | "volume" | "array"
    shape: tuple[int, ...]
    unit: str | list[str] | None = None
    trailing_dims: tuple[str, ...] = ()
    # Ordered trailing dimension names (e.g. ("component", "freq")).
    # Coordinate values are in Vault.trailing_coords[name][dim_name].


def load_yaml(path: Path) -> dict:
    """Return the file's mapping, or ``{}`` if it is missing or half-written."""
    return _meta.read_yaml(path)


def _infer_kind(trailing: tuple[int, ...]) -> str:
    return _dims.readout_kind(len(trailing))


def _print_table(rows, headers, title) -> None:
    print(title)
    rows = [[", ".join(map(str, c)) if isinstance(c, (list, tuple)) and c else str(c) for c in row] for row in rows]
    widths = [max(len(str(h)), *(len(str(r[i])) for r in rows)) for i, h in enumerate(headers)]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    print(fmt.format(*headers))
    print("  ".join("-" * w for w in widths))
    for row in rows:
        print(fmt.format(*row))


def _legacy_manifest(group, metadata: dict, kind: str, control: dict | None, readouts: dict | None) -> dict:
    """Build a manifest for vaults written before ``attrs["zarro"]`` existed.

    All old-format handling lives here: list- and dict-style control metadata,
    the ``metadata["schema"]`` nesting, the ``control=``/``readouts=`` fallbacks
    shape/kind inference from the arrays themselves, and an old list-valued
    ``contains`` (component labels) turned into a ``component`` trailing dim.
    """
    schema = metadata.get("schema") if isinstance(metadata.get("schema"), dict) else {}

    axes = []
    if kind == "sweep":
        control = metadata.get("control") or schema.get("control") or control
        if not control:
            raise VaultError("no control axes in metadata.yaml, the zarr attributes or the arguments")
        for key in sorted(control, key=lambda k: int(str(k).removeprefix("axis"))):
            dim = int(str(key).removeprefix("axis"))
            value = control[key]   # old: ["Vch", "Vm"]; new: {"Vch": {"unit": "V"}, ...}
            for name in value:
                unit = None if isinstance(value, list) else (value[name] or {}).get("unit")
                axes.append({"name": name, "dim": dim, "unit": unit})

    specs = metadata.get("readout") or schema.get("readout") or readouts
    if not specs:
        taken = {a["name"] for a in axes} | {"_time"}
        specs = {n: {} for n in (list(metadata.get("readouts") or []) or
                                 [n for n in group.array_keys() if n not in taken and "." not in n])}
    lead = len({a["dim"] for a in axes}) if kind == "sweep" else 1
    out = []
    for name, spec in specs.items():
        if name not in group:
            continue
        shape = tuple(group[name].shape[lead:])
        unit = spec.get("unit")
        dims = spec.get("trailing_dims") or []
        contains = spec.get("contains")   # pre-trailing_dims vaults: a list of component labels
        if not dims and isinstance(contains, list) and shape:
            component = {"name": "component", "values": list(contains)}
            if isinstance(unit, list) and len(unit) == len(contains):   # old parallel per-label units
                component["data_units"], unit = unit, None
            dims = [component]
        out.append({
            "name": name,
            "kind": spec.get("kind") or _infer_kind(shape),
            "shape": list(shape),
            "unit": unit,
            "trailing_dims": dims,
        })
    return {"version": 1, "kind": kind, "axes": axes, "readouts": out}


class Vault:
    """A run directory opened for reading.

    Parameters
    ----------
    path : str or Path
        The run directory, the one that contains ``vault.zarr``.
    control : dict, optional
        ``{"axis0": [names], "axis1": [names], ...}`` to use when the vault does
        not record its own control axes (for example because ``metadata.yaml`` is
        gone and the zarr attributes were never written).
    readouts : dict, optional
        ``{name: {"kind", "unit", "shape", "trailing_dims"}}`` to use when the vault
        does not record its own readout specs.

    Attributes
    ----------
    kind : "sweep" or "monitor"
        A vault with a ``_time`` array is a monitor (StreamingWriter) run.
    metadata : metadata.yaml merged over the zarr attributes. The attributes are
        written when the writer finishes; metadata.yaml exists from the start.
        The structure itself (axes, readouts) comes from the ``attrs["zarro"]`` manifest
        written at init, or from :func:`_legacy_manifest` for older vaults.
    tags : list of str
    axes : ``dict[str, Axis]`` keyed by variable name (empty for monitors).
        ``run.axes["Vch"].values``, ``.unit``, ``.length``, ``.dim``.
        Variables sharing a grid dimension have the same ``.dim`` value.
    readouts : ``{name: Readout}``.
    """

    def __init__(self, path: str | Path, *, control: dict | None = None, readouts: dict | None = None):
        self.path = Path(path)
        vault = self.path / "vault.zarr"
        if not vault.is_dir():
            raise VaultError(f"{self.path} has no vault.zarr")
        try:
            self._group = zarr.open_group(str(vault), mode="r")
        except Exception as exc:
            raise VaultError(f"cannot open {vault}: {exc}") from exc

        attrs = dict(self._group.attrs)
        manifest = attrs.pop("zarro", None)
        self.metadata = {**attrs, **load_yaml(self.path / "metadata.yaml")}
        self.tags = list(self.metadata.get("tags") or [])
        self.kind = "monitor" if "_time" in self._group else "sweep"

        self.axes: dict[str, Axis] = {}
        self.readouts: dict[str, Readout] = {}
        self.trailing_coords: dict[str, dict[str, np.ndarray]] = {}
        self.trailing_units: dict[str, dict[str, list]] = {}
        # {readout_name: {dim_name: ["Hz","dBm","deg"]}} — data units per label (component dims)
        self._dim_unit: dict[str, dict[str, str]] = {}   # unit of a trailing axis' coordinate values

        if manifest is None:
            try:
                manifest = _legacy_manifest(self._group, self.metadata, self.kind, control, readouts)
            except VaultError as exc:
                raise VaultError(f"{self.path}: {exc}") from None
        self._build_axes(manifest["axes"])
        self._build_readouts(manifest["readouts"])
        # visiting order of the sweep grid; vaults without the key were written as raster
        self.scan: str | None = (manifest.get("scan") or "raster") if self.kind == "sweep" else None

    # ── structure ─────────────────────────────────────────────────────

    def _build_axes(self, axes: list[dict]) -> None:
        missing = [a["name"] for a in axes if a["name"] not in self._group]
        if missing:
            raise VaultError(f"{self.path}: coordinate array(s) {missing} not found in vault.zarr")
        for a in axes:
            values = np.asarray(self._group[a["name"]][:])
            self.axes[a["name"]] = Axis(
                name=a["name"], values=values, unit=a.get("unit"), length=len(values), dim=a["dim"]
            )

    def _build_readouts(self, readouts: list[dict]) -> None:
        for r in readouts:
            name = r["name"]
            if name not in self._group:
                continue
            dims = [td for td in r.get("trailing_dims") or [] if isinstance(td, dict)]
            self.readouts[name] = Readout(
                name=name,
                kind=r["kind"],
                shape=tuple(r["shape"]),
                unit=r.get("unit"),
                trailing_dims=tuple(td["name"] for td in dims),
            )
            for td in dims:
                dim = td["name"]
                if f"{name}.{dim}" in self._group:     # values stored as their own array
                    values = np.asarray(self._group[f"{name}.{dim}"][:])
                    if values.dtype.kind not in "iufc":    # string labels: zarr returns StringDType
                        values = np.array([str(v) for v in values])
                    self.trailing_coords.setdefault(name, {})[dim] = values
                elif isinstance(td.get("values"), list):   # string labels live in the manifest
                    self.trailing_coords.setdefault(name, {})[dim] = np.asarray(td["values"])
                data_units = td.get("data_units", td.get("units"))   # "units": vaults before the rename
                if isinstance(data_units, list):
                    self.trailing_units.setdefault(name, {})[dim] = data_units
                if isinstance(td.get("unit"), str):
                    self._dim_unit.setdefault(name, {})[dim] = td["unit"]

    @property
    def shape(self) -> tuple[int, ...]:
        """Sweep grid shape, or ``(n_samples,)`` for a monitor (n grows while it runs)."""
        if self.kind == "monitor":
            return (int(self._group["_time"].shape[0]),)
        dim_length: dict[int, int] = {}
        for ax in self.axes.values():
            dim_length.setdefault(ax.dim, ax.length)
        return tuple(dim_length[d] for d in sorted(dim_length))

    @property
    def dim_names(self) -> list[str]:
        """Ordered role names for each grid dimension.

        The last entry is always ``"sweep"`` (innermost loop), working outward:
        ``["sweep"]``, ``["step", "sweep"]``, ``["frame", "step", "sweep"]``, …
        """
        n = len(self.shape)
        return [_dim_name(d, n) for d in range(n)]

    # ── run outcome (read from metadata when the vault was opened) ────

    @property
    def status(self) -> str | None:
        """How the run ended: "completed", "stopped", "error" or "interrupted"; None while it is
        running, or when its process died before recording an end."""
        status = self.metadata.get("status")
        return status if isinstance(status, str) else None

    @property
    def is_complete(self) -> bool:
        return self.status == "completed"

    @property
    def started(self):
        """Start time as a datetime (timezone-aware when the file has a UTC offset), or None."""
        return _meta.parse_time(self.metadata.get("started"))

    @property
    def finished(self):
        """End time as a datetime, or None while running or for older runs."""
        return _meta.parse_time(self.metadata.get("finished"))

    @property
    def duration(self) -> float | None:
        """Run time in seconds: ``duration_s``, else finished − started, else None."""
        value = self.metadata.get("duration_s")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        return _meta.seconds_between(self.started, self.finished)

    def scan_order(self) -> np.ndarray:
        """For every grid position, the step at which it is visited (shaped like the grid).

        ``"raster"``: C order. ``"snake"``: grid axis k > 0 runs backwards while the loop
        counter of axis k−1 is odd; axis 0 always runs forwards. Monitors: sample order.
        """
        grid = self.shape
        steps = np.arange(int(np.prod(grid))).reshape(grid)
        if self.scan != "snake" or len(grid) < 2:
            return steps
        counters = np.indices(grid)
        positions = tuple(
            np.where(counters[k - 1] % 2 == 1, n - 1 - counters[k], counters[k]) if k else counters[0]
            for k, n in enumerate(grid)
        )
        order = np.empty_like(steps)
        order[positions] = steps
        return order

    @property
    def time(self) -> np.ndarray:
        """Unix timestamps of a monitor run, one per sample."""
        if self.kind != "monitor":
            raise VaultError("only monitor runs have a time axis")
        return np.asarray(self._group["_time"][:])

    # ── data ──────────────────────────────────────────────────────────

    def read(self, name: str, selection=Ellipsis, *, component: str | None = None) -> np.ndarray:
        """Read a readout, indexed like the sweep grid, raw: unwritten points hold the fill value
        (NaN for float readouts written by this version, ``0.0`` in older vaults).

        Parameters
        ----------
        component : str, optional
            For readouts with a trailing dim named ``"component"``, select one
            label by name and drop that dimension.  Example: ``component="mag"``
            on a readout with components ``['mag', 'phase']`` and shape
            ``(2, 1601)`` gives an array of shape ``(sweep_grid..., 1601)``.
        """
        raw = np.asarray(self._group[name][selection])
        if component is not None:
            raw = self._select_component(name, component, raw)
        return raw

    def _select_component(self, name: str, component: str, data: np.ndarray) -> np.ndarray:
        r = self.readouts.get(name)
        labels = self.trailing_coords.get(name, {}).get("component")
        if r is None or labels is None or "component" not in r.trailing_dims:
            raise VaultError(
                f"readout '{name}' has no named components: component= needs a trailing dim named 'component'"
            )
        labels = [str(label) for label in labels]
        if component not in labels:
            raise VaultError(f"component '{component}' not found in '{name}'; available: {labels}")
        axis = data.ndim - len(r.shape) + r.trailing_dims.index("component")
        return np.take(data, labels.index(component), axis=axis)

    def values(self, name: str, *, component: str | None = None) -> np.ndarray:
        """Whole readout as floats, NaN where nothing has been written yet.

        Parameters
        ----------
        component : str, optional
            Select one label of the ``"component"`` trailing dim (see :meth:`read`).
        """
        raw = self.read(name, component=component)
        out = raw.astype(raw.dtype if raw.dtype.kind == "f" else float)
        mask = self.written_mask(name)
        if not mask.all():
            full = mask.reshape(mask.shape + (1,) * (out.ndim - mask.ndim))
            out[~np.broadcast_to(full, out.shape)] = np.nan
        return out

    def written_mask(self, name: str, order: np.ndarray | None = None) -> np.ndarray:
        """Boolean array over the sweep grid: True where the point has been written.

        Monitor runs are always fully written.

        - Float readouts written by this version have fill value NaN. Every write
          stores a whole readout, so a point counts as written when the first
          value of its readout is not NaN; only that value is read, one chunk per
          point. This works for any scan order. A real ``0.0`` counts as written;
          a readout whose first value is a real NaN counts as unwritten.
        - Older vaults (and integer readouts) have fill value ``0.0``, and zarr
          does not store chunks equal to it, so the mask is an estimate. For a
          completed run (:attr:`is_complete`) every point counts as written.
          Otherwise, scalars are stored in plain chunks: a point counts as written
          when its chunk file exists; trace and image readouts are stored in
          shards: a point counts as written when any of its values is non-zero.
          Then every point visited before the last one found also counts as
          written (in :meth:`scan_order`), so a genuine ``0.0`` inside the scanned
          region stays visible; zeros after the last one found cannot be told
          from unwritten points.

        Parameters
        ----------
        order : integer array shaped like the grid, optional
            For every grid position, the step at which it is written. Default:
            :meth:`scan_order` (from the vault's ``scan``). Passing it also applies
            the "visited before the last one found" rule to NaN-filled readouts.
        """
        grid = self.shape
        if self.kind == "monitor":
            return np.ones(grid, dtype=bool)
        array = self._group[name]
        fill = array.fill_value
        nan_fill = array.dtype.kind == "f" and fill is not None and np.isnan(fill)
        if nan_fill:
            # every write stores a whole readout, so its first value tells; reading one value
            # per point touches one chunk per point instead of the whole (possibly GB) array
            first = (Ellipsis,) + (0,) * (array.ndim - len(grid))
            mask = ~np.isnan(np.asarray(array[first]))
            if order is None:
                return mask   # exact: no ordering assumption, so any scan pattern is right
        elif self.is_complete:
            return np.ones(grid, dtype=bool)
        elif array.shards is None:
            mask = self._chunk_mask(name, array, grid)
        else:
            data = np.asarray(array[...])
            trailing = tuple(range(len(grid), data.ndim))
            mask = (data != 0).any(axis=trailing) if trailing else data != 0
        if mask.any():
            if order is None:
                order = self.scan_order()
            mask |= order <= order[mask].max()
        return mask

    def _chunk_mask(self, name: str, array, grid: tuple[int, ...]) -> np.ndarray:
        mask = np.zeros(grid, dtype=bool)
        for idx in self._stored_chunks(self.path / "vault.zarr" / name / "c", array.ndim):
            region = tuple(
                slice(i * c, (i + 1) * c) for i, c in zip(idx[: len(grid)], array.chunks[: len(grid)])
            )
            mask[region] = True
        return mask

    @staticmethod
    def _stored_chunks(root: Path, ndim: int) -> list[tuple[int, ...]]:
        """Chunk indices present on disk."""
        parts = (p.relative_to(root).parts for p in root.rglob("*") if p.is_file())
        return [tuple(map(int, q)) for q in parts if len(q) == ndim and all(x.isdigit() for x in q)]

    def _grid_dims_and_coords(self) -> tuple[list[str], dict]:
        """Names and coordinates of the leading (grid or time) dimensions."""
        if self.kind == "monitor":
            return ["time"], {"time": ("time", self.time)}
        dim_axes: dict[int, list] = {}
        for ax in self.axes.values():
            dim_axes.setdefault(ax.dim, []).append(ax)
        dims, coords = [], {}
        for d in sorted(dim_axes):
            on_dim = dim_axes[d]
            dim_name = on_dim[0].name if len(on_dim) == 1 else f"dim{d}"
            dims.append(dim_name)
            coords.update({ax.name: (dim_name, ax.values) for ax in on_dim})
        return dims, coords

    def to_xarray(self, name: str, *, component: str | None = None,
                  trailing_coords: dict | None = None):
        """Return a readout as an :class:`xarray.DataArray` with labeled axes.

        Coordinate arrays from :attr:`axes` are attached as named coordinates.
        Monitor runs get a leading ``"time"`` dimension whose coordinate is the
        raw Unix timestamps (seconds).
        NaN is used for unwritten grid points (same as :meth:`values`).
        Units, when present, are stored in ``.attrs["units"]``.

        Trailing dimension names and coordinate values are resolved in this order:

        1. ``trailing_dims`` stored in the vault (written via ``ReadoutSpecs.trailing_dims``).
           A trailing dim's ``unit`` goes to its coordinate's ``attrs["units"]``.
        2. ``trailing_coords`` keyword argument — a ``{dim_name: array}`` dict
           supplied by the caller (useful for older vaults that predate option 1).
        3. Generic fallback: ``"sample"`` (1 trailing dim) or ``"row"`` / ``"col"``
           (2 trailing dims).

        Parameters
        ----------
        component : str, optional
            Select one label of the ``"component"`` trailing dim before wrapping
            (see :meth:`read`).  That dimension is removed from the result.
        trailing_coords : dict, optional
            ``{dim_name: array}`` mapping to attach as coordinates on trailing
            dimensions.  Applied in insertion order to the trailing axes.

        Raises
        ------
        ImportError
            If xarray is not installed.
        """
        try:
            import xarray as xr
        except ImportError:
            raise ImportError(
                "xarray is required for to_xarray(): pip install xarray"
            ) from None

        data = self.values(name, component=component)
        rd = self.readouts.get(name)

        dims, coords = self._grid_dims_and_coords()
        n_grid = len(dims)

        # ── trailing dims ─────────────────────────────────────────────────
        n_trailing = data.ndim - n_grid

        # Priority 1: trailing_dims stored in vault
        vault_td = rd.trailing_dims if rd is not None else ()
        # After component= selection the component dim is gone; remove it
        if component is not None:
            vault_td = tuple(d for d in vault_td if d != "component")
        vault_tc = self.trailing_coords.get(name, {})

        if vault_td:
            td_names = list(vault_td[:n_trailing])
            # pad with generic names if metadata has fewer entries than trailing dims
            while len(td_names) < n_trailing:
                td_names.append(f"dim_{len(dims) + len(td_names)}")
            for dn in td_names:
                dims.append(dn)
                val = vault_tc.get(dn) if dn in vault_tc else (
                    trailing_coords.get(dn) if trailing_coords else None
                )
                if val is not None:
                    coords[dn] = np.asarray(val)

        # Priority 2: caller-supplied trailing_coords (old vaults)
        elif trailing_coords:
            for dn, val in list(trailing_coords.items())[:n_trailing]:
                dims.append(dn)
                coords[dn] = np.asarray(val)
            # pad if fewer entries than trailing dims
            while len(dims) - n_grid < n_trailing:
                dims.append(f"dim_{len(dims)}")

        # Priority 3: generic fallback (sample / row, col / dim0, dim1, ...)
        else:
            dims.extend(_dims.generic_trailing(n_trailing))

        # ── build DataArray ───────────────────────────────────────────────
        da = xr.DataArray(data, dims=dims, coords=coords)

        for ax in self.axes.values():
            if ax.unit and ax.name in da.coords:
                da.coords[ax.name].attrs["units"] = ax.unit
        if self.kind == "monitor":
            da.coords["time"].attrs["units"] = "s (unix epoch)"
        for dim_name, unit in self._dim_unit.get(name, {}).items():
            if dim_name in da.coords:
                da.coords[dim_name].attrs["units"] = unit
        if rd is not None and rd.unit:
            da.attrs["units"] = rd.unit
        da.attrs["long_name"] = name
        if component is not None:
            da.attrs["component"] = component

        # Attach per-label units for component dims (e.g. {"fpts":"Hz","mag":"dBm"})
        ru = self.trailing_units.get(name, {})
        for dim_name, unit_list in ru.items():
            if component is not None and dim_name == "component":
                continue  # component dim was removed from the array
            tc_labels = self.trailing_coords.get(name, {}).get(dim_name)
            if tc_labels is not None and len(unit_list) == len(tc_labels):
                da.attrs[f"{dim_name}_units"] = {
                    str(label): u for label, u in zip(tc_labels, unit_list)
                }

        return da

    def snapshot(self) -> None:
        """Print a human-readable summary of the vault."""
        shape_str = "x".join(map(str, self.shape))
        date = self.metadata.get("started") or self.metadata.get("date", "—")
        tags_str = ", ".join(self.tags) if self.tags else "—"
        ndim = len(self.shape)
        if self.kind == "sweep":
            kind_str = _sweep_label(ndim)
        else:
            kind_str = self.kind

        print(f"Kind:  {kind_str:<18}  Shape: {shape_str:<12}  Date: {date}")
        print(f"Tags:  {tags_str}")
        status = self.status or "— (running, or ended without a status)"
        if self.duration is not None:
            status += f" after {self.duration:.1f} s"
        if self.kind == "sweep" and self.scan != "raster":
            status += f"  Scan: {self.scan}"
        print(f"Status: {status}")
        print(f"Path:  {self.path}")

        if self.kind == "sweep":
            print()
            axis_rows = []
            for ax in self.axes.values():
                axis_rows.append([_dim_name(ax.dim, ndim), ax.name, ax.length, ax.unit or "—"])
            _print_table(
                axis_rows,
                headers=["role", "variable", "length", "unit"],
                title="Control axes",
            )
        else:
            n = self.shape[0]
            print(f"\nTime axis:  {n} sample{'s' if n != 1 else ''}")

        print()
        readout_rows = [
            [
                name,
                r.kind,
                str(r.shape) if r.shape else "()",
                r.unit if r.unit is not None else "—",
                self._dims_label(name),
            ]
            for name, r in self.readouts.items()
        ]
        _print_table(
            readout_rows,
            headers=["name", "kind", "shape", "unit", "dims"],
            title="Readouts",
        )

    def _dims_label(self, name: str) -> str:
        """Trailing dims for snapshot(), e.g. ``component[mag (dB), phase (deg)], freq (Hz)``."""
        parts = []
        for dim in self.readouts[name].trailing_dims:
            text = dim
            labels = self.trailing_coords.get(name, {}).get(dim)
            if labels is not None and labels.dtype.kind in "US":
                data_units = self.trailing_units.get(name, {}).get(dim)
                items = ([f"{label} ({u})" for label, u in zip(labels, data_units)]
                         if data_units else [str(label) for label in labels])
                text += f"[{', '.join(items)}]"
            unit = self._dim_unit.get(name, {}).get(dim)
            if unit:
                text += f" ({unit})"
            parts.append(text)
        return ", ".join(parts) or "—"

    def __repr__(self) -> str:
        shape = "x".join(map(str, self.shape))
        ndim = len(self.shape)
        if self.kind == "sweep":
            kind_str = _sweep_label(ndim)
        else:
            kind_str = self.kind
        return f"{type(self).__name__}({self.path.name!r}, {kind_str}, shape={shape})"


def open_vault(path: str | Path) -> Vault:
    """Open the run directory at *path* for reading.

    *path* may be an exact directory path **or** an experiment ID of four or more
    digits (a string like ``"0007"`` or an int like ``7``).  When the exact path
    does not exist and its final component is such an ID, the parent directory is
    searched for a run folder with that id: a folder named ``0007`` or
    ``0007_suffix`` that contains ``vault.zarr``, ``data.npz`` or ``metadata.yaml``
    (the same rule :class:`~zarro.core.ExperimentID` uses).  A :class:`VaultError`
    is raised if no match or more than one match is found.
    """
    if isinstance(path, int):
        path = Path(f"{path:04d}")
    path = Path(path)
    if not path.exists():
        stem = path.name
        if ID_NAME.fullmatch(stem):
            parent = path.parent
            matches = find_runs(list_dirs(parent), int(stem))
            if len(matches) == 1:
                path = matches[0]
            elif len(matches) == 0:
                raise VaultError(
                    f"no directory matching '{stem}*' with a vault found in {parent}"
                )
            else:
                names = sorted(m.name for m in matches)
                raise VaultError(
                    f"ambiguous experiment ID '{stem}': found {names}"
                )
    return Vault(path)


def upgrade_vault(path: str | Path, *, dry_run: bool = False) -> list[str]:
    """Add xarray dimension names and units to a vault written before zarro recorded them,
    so plain ``xarray.open_zarr`` (and tools built on it) can open it.

    Only metadata changes: missing ``dimension_names`` and missing ``units``/``coordinates``
    attributes are added to each array's ``zarr.json``; dimension names or attributes already
    there are kept. Component labels that live only in the metadata are also written as small
    ``"{readout}.{dim}"`` string arrays. No data is rewritten and fill values stay as they
    were, so unwritten points of an unfinished old run still read as ``0.0`` outside zarro.
    Running it again changes nothing.

    *path* is anything :func:`open_vault` accepts. Returns one line per change (what would
    change when ``dry_run=True``).
    """
    run = open_vault(path)
    group = run._group
    plan: dict[str, tuple[list[str], dict]] = {}   # array name -> (dimension_names, attributes)

    if run.kind == "monitor":
        lead, coordinates = [_dims.TIME_DIM], "_time"
        plan["_time"] = (lead, {"units": _dims.TIME_UNITS})
    else:
        by_dim: dict[int, list[Axis]] = {}
        for ax in run.axes.values():
            by_dim.setdefault(ax.dim, []).append(ax)
        axes = [[ax.name for ax in by_dim[d]] for d in sorted(by_dim)]
        lead, coordinates = _dims.grid_dims(axes), _dims.coordinates_attr(axes)
        for d, dim in zip(sorted(by_dim), lead):
            for ax in by_dim[d]:
                plan[ax.name] = ([dim], _dims.array_attrs(ax.unit))

    labels: dict[str, np.ndarray] = {}
    for name, r in run.readouts.items():
        n_trailing = group[name].ndim - len(lead)
        plan[name] = (lead + _dims.trailing_dims(name, r.trailing_dims, n_trailing),
                      _dims.array_attrs(r.unit, coordinates))
        for dim in r.trailing_dims:
            key = f"{name}.{dim}"
            if key in group:
                plan[key] = ([key], _dims.array_attrs(run._dim_unit.get(name, {}).get(dim)))
            elif dim in run.trailing_coords.get(name, {}):
                labels[key] = run.trailing_coords[name][dim]
    for key in group.array_keys():   # anything else, e.g. arrays from add_array/dump
        plan.setdefault(key, (_dims.generic_dims(key, group[key].ndim), {}))

    changes = []
    for key, (dims, attrs) in plan.items():
        meta_path = run.path / "vault.zarr" / key / "zarr.json"
        meta = json.loads(meta_path.read_text())
        old_attrs = meta.get("attributes") or {}
        added = {k: v for k, v in attrs.items() if k not in old_attrs}
        set_dims = not meta.get("dimension_names")
        if not set_dims and not added:
            continue
        what = ([f"dimension_names={dims}"] if set_dims else []) + [f"{k}={v!r}" for k, v in added.items()]
        changes.append(f"{key}: " + ", ".join(what))
        if not dry_run:
            if set_dims:
                meta["dimension_names"] = dims
            meta["attributes"] = {**old_attrs, **added}
            meta_path.write_text(json.dumps(meta, indent=2))

    if labels:
        writable = None if dry_run else zarr.open_group(str(run.path / "vault.zarr"), mode="r+")
        for key, values in labels.items():
            changes.append(f"{key}: new label array {[str(v) for v in values]}")
            if writable is not None:
                arr = writable.create_array(name=key, shape=values.shape, dtype=str, dimension_names=[key])
                arr[:] = np.asarray(values, dtype=str)
    return changes
