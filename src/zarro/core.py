import yaml
import numpy as np
import zarr
import json

from datetime import datetime
from enum import StrEnum
from typing import Optional
from dataclasses import dataclass, field
from pathlib import Path

from . import _dims, _meta
from ._runs import latest_run_id, list_dirs


def encode_value(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):  # numpy scalars (np.float32, np.int64, etc.)
        return x.item()
    return x


def serialize(x):
    return json.loads(json.dumps(x, default=encode_value))


class DataKind(StrEnum):
    """Shape of one readout per grid point: 0-D scalar up to a 4-D array."""
    SCALAR = "scalar"   # ()
    TRACE = "trace"     # (N,)
    IMAGE = "image"     # (H, W)
    VOLUME = "volume"   # 3-D, e.g. (gate1, gate2, freq) or (component, gate, freq)
    ARRAY = "array"     # 4-D, e.g. (component, gate1, gate2, freq)


# A readout larger than this per grid point is chunked inside the readout (see _split_readout)
MAX_CHUNK_BYTES = 1024 * 1024

class WriteType(StrEnum):
    POINTWISE = "pointwise"
    TRACEWISE = "tracewise"
    IMAGEWISE = "imagewise"
    ALL       = "all"


@dataclass(frozen=True)
class ControlVar:
    name: str
    values: np.ndarray
    unit: Optional[str] = None
    reverse: Optional[bool] = False  # Whether the control variable is swept backwards (e.g. for hysteresis measurements); this is just metadata and does not affect the order of values in the array
    instrument: Optional[str] = None  # Optional field to specify the instrument/source of the control variable
    
    @property
    def length(self):
        return len(self.values)
    
    def __post_init__(self):
        if self.reverse:  # frozen dataclass: assign via object.__setattr__
            object.__setattr__(self, "values", np.concatenate([self.values, self.values[::-1]]))


@dataclass(slots=True)
class AxisSpecs:
    """
    Defines a control axis for the measurement schema, consisting of one or more control variables that share the same length (number of points).

    Args:
        controls: list of ControlVar instances that define the control variables for this axis.
            All ControlVar instances in the list must have the same length (number of points) to ensure consistent indexing along this axis.
    """
    controls: list[ControlVar]
    length: int = field(init=False)

    def __post_init__(self):
        # FIX: replaced assert with ValueError so validation isn't stripped by python -O
        if len(self.controls) == 0:
            raise ValueError("At least one control variable is required")
        length_list = [len(c.values) for c in self.controls]
        if len(set(length_list)) > 1:
            raise ValueError(f"All ControlVar instances must have the same length, got: {length_list}")
        self.length = length_list[0] if length_list else 0

    @property
    def names(self) -> list[str]:
        return [c.name for c in self.controls]


@dataclass(eq=False)
class TrailingDim:
    """One named trailing axis of a readout, e.g. a frequency axis or a set of component labels.

    Args:
        name:       dimension name, used in to_xarray and as "{readout}.{name}" for stored values.
        unit:       unit of the axis coordinate values, e.g. "Hz" for a frequency axis.
        data_units: unit of the measured data in each labelled slice, one per value,
                    e.g. ["dB", "deg"] for values ["mag", "phase"]. Use either unit or data_units.
        values:     coordinate values, stored as a "{readout}.{name}" array in vault.zarr
                    (numbers or string labels); string labels are also kept in the metadata.
    """
    name: str
    unit: Optional[str] = None
    data_units: Optional[list[str]] = None
    values: Optional[list | np.ndarray] = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f"TrailingDim name must be a non-empty string, got {self.name!r}")
        if self.unit is not None and self.data_units is not None:
            raise ValueError(
                f"trailing dim '{self.name}': give unit (axis values) or data_units (data per slice), not both"
            )
        if self.values is not None:
            arr = np.asarray(self.values)
            if arr.ndim != 1:
                raise ValueError(f"trailing dim '{self.name}': values must be 1-D, got shape {arr.shape}")
            if arr.dtype.kind in "US":
                self.values = arr.tolist()
        if self.data_units is not None:
            if not isinstance(self.data_units, (list, tuple)):
                raise ValueError(f"trailing dim '{self.name}': data_units must be a list, one unit per value")
            self.data_units = list(self.data_units)

    @property
    def size(self) -> Optional[int]:
        return None if self.values is None else len(self.values)

    @property
    def numeric_values(self) -> Optional[np.ndarray]:
        """Values stored as a zarr array; None for string labels or no values."""
        if self.values is None:
            return None
        arr = np.asarray(self.values)
        return arr if np.issubdtype(arr.dtype, np.number) else None

    def to_meta(self) -> dict:
        """Entry stored in the manifest and metadata.yaml; numeric values live in zarr instead."""
        meta = {"name": self.name}
        if self.unit is not None:
            meta["unit"] = self.unit
        if self.data_units is not None:
            meta["data_units"] = self.data_units
        if self.values is not None and self.numeric_values is None:
            meta["values"] = list(self.values)
        return meta


@dataclass(slots=True)
class ReadoutSpecs:
    name: str
    kind: DataKind
    unit: Optional[str] = None
    shape: Optional[tuple[int, ...]] = None  # trailing shape: () for scalars, (N,) for traces, (H, W) for images
    trailing_dims: Optional[list[TrailingDim]] = None  # names, coordinates and units of the trailing axes, in order

    def __post_init__(self):
        self.kind = DataKind(self.kind)
        if self.shape is not None:
            self.shape = tuple(self.shape)
        shape = self.shape or ()
        ndim = _dims.KINDS.index(self.kind)
        if len(shape) != ndim:
            raise ValueError(
                f"readout '{self.name}': kind '{self.kind}' needs a {ndim}-D shape, got shape={self.shape}"
            )
        if self.trailing_dims is None:
            return

        self.trailing_dims = list(self.trailing_dims)
        for td in self.trailing_dims:
            if not isinstance(td, TrailingDim):
                raise TypeError(
                    f"readout '{self.name}': trailing_dims entries must be TrailingDim, got "
                    f"{type(td).__name__}; use TrailingDim(name, unit=..., data_units=..., values=...)"
                )
        if len(self.trailing_dims) > len(shape):
            raise ValueError(
                f"readout '{self.name}': {len(self.trailing_dims)} trailing_dims for shape {self.shape}"
            )
        for i, td in enumerate(self.trailing_dims):
            if td.size is not None and td.size != shape[i]:
                raise ValueError(
                    f"readout '{self.name}': trailing dim '{td.name}' has values of shape "
                    f"({td.size},), expected ({shape[i]},)"
                )
            if td.data_units is not None and len(td.data_units) != shape[i]:
                raise ValueError(
                    f"readout '{self.name}': trailing dim '{td.name}' needs {shape[i]} data_units"
                )
        names = [td.name for td in self.trailing_dims]
        if len(set(names)) != len(names):
            raise ValueError(f"readout '{self.name}': duplicate trailing dim names {names}")


def _readout_manifest(spec: ReadoutSpecs) -> dict:
    return {
        "name": spec.name,
        "kind": str(spec.kind),
        "shape": list(spec.shape or ()),
        "unit": spec.unit,
        "trailing_dims": [td.to_meta() for td in spec.trailing_dims or []],
    }


def _write_trailing_coords(group, spec: ReadoutSpecs, overwrite: bool) -> None:
    """Store trailing-dim values as "{readout}.{dim}" arrays (numbers, or string labels such as
    "mag"/"phase"), each its own dimension coordinate so plain xarray labels the axis.
    String labels are also kept in the manifest."""
    for td in spec.trailing_dims or []:
        if td.values is None:
            continue
        values = td.numeric_values
        if values is None:
            values = np.asarray(td.values, dtype=str)
        name = f"{spec.name}.{td.name}"
        arr = group.create_array(
            name=name, shape=values.shape, dtype=values.dtype if values.dtype.kind != "U" else str,
            dimension_names=[name], attributes=_dims.array_attrs(td.unit), overwrite=overwrite,
        )
        arr[:] = values


def _split_readout(trailing: tuple[int, ...], itemsize: int) -> Optional[tuple[int, ...]]:
    """Chunk shape inside one readout larger than MAX_CHUNK_BYTES, or None if it fits in one chunk.

    Splits the leading trailing axes, keeping the last one whole, until a chunk fits:
    float32 (100, 100, 1601) -> (1, 100, 1601); (2, 100, 100, 1601) -> (1, 1, 100, 1601).
    """
    if int(np.prod(trailing)) * itemsize <= MAX_CHUNK_BYTES:
        return None
    for k in range(1, len(trailing)):
        chunk = (1,) * k + trailing[k:]
        if int(np.prod(chunk)) * itemsize <= MAX_CHUNK_BYTES:
            return chunk
    return (1,) * (len(trailing) - 1) + trailing[-1:]


def _readout_dims(name: str, spec, leading: list[str], n_trailing: int) -> list[str]:
    """dimension_names of a readout array; spec is a ReadoutSpecs or a plain shape tuple."""
    names = [td.name for td in spec.trailing_dims or []] if isinstance(spec, ReadoutSpecs) else []
    return leading + _dims.trailing_dims(name, names, n_trailing)


@dataclass(slots=True)
class MeasurementSchema:
    """Defines the structure of the measurement, including control axes and readout specifications.

    Args:
        control: list of AxisSpec instances that define the control axes for the measurement.
            Each AxisSpec instance must have a consistent length across its ControlVar instances.
        measure: list of ReadoutSpec instances that define the measurement readouts, including their names,
            data kinds (scalar, trace, image), and optional units and shapes.
        writetype: specifies the expected write pattern for the data, which can be used to optimize chunking and sharding strategies.
            For example, if writetype is POINTWISE, the writer can optimize for individual point writes.
        scan: order in which the grid is visited, recorded for readers: "raster" (plain nested loops,
            default) or "snake" (grid axis k > 0 runs backwards while the loop counter of axis k-1 is
            odd; axis 0 always runs forwards). Data is always stored at its coordinate position.
    """
    control: list[AxisSpecs]
    readout: list[ReadoutSpecs]
    writetype: WriteType = WriteType.POINTWISE
    scan: str = "raster"
    meta: dict = field(init=False)

    @property
    def axis_names(self) -> dict:
        names = {}
        for i, axis in enumerate(self.control):
            names["axis" + str(i)] = {c.name: {"unit": c.unit} for c in axis.controls}
        return names

    @property
    def readout_names(self) -> list[str]:
        return [r.name for r in self.readout]

    @property
    def manifest(self) -> dict:
        """Normalized structure stored in the vault so the reader needs no format guessing."""
        axes = [
            {"name": c.name, "dim": d, "unit": c.unit}
            for d, ax in enumerate(self.control) for c in ax.controls
        ]
        readouts = [_readout_manifest(r) for r in self.readout]
        return {"version": 2, "kind": "sweep", "scan": self.scan, "axes": axes, "readouts": readouts}

    def __post_init__(self):
        if self.scan not in _meta.SCANS:
            raise ValueError(f"scan must be one of {_meta.SCANS}, got {self.scan!r}")
        readout_meta = {
            r.name: {
                "kind": r.kind,
                "unit": r.unit,
                "shape": r.shape,
                "trailing_dims": None if r.trailing_dims is None else [td.to_meta() for td in r.trailing_dims],
            }
            for r in self.readout
        }

        self.meta = {
            "control": self.axis_names,
            "readout": readout_meta,
            "scan": self.scan,
        }


@dataclass
class ExperimentID:
    root: Path | str
    
    def __post_init__(self):
        self.root = Path(self.root)
        self.root.mkdir(parents=True, exist_ok=True)
    
    def get_folders(self):
        """All subfolders of root, in listing order (unspecified)."""
        return list_dirs(self.root)

    def current_id(self):
        """Largest id among run folders (``0007`` or ``0007_suffix`` holding a vault.zarr,
        data.npz or metadata.yaml); 0 if there are none."""
        return latest_run_id(self.get_folders())

    def next_id(self):
        return self.current_id() + 1   

    def next_dir(self):
        return self.get_dir_name(self.next_id())

    def current_dir(self):
        return self.get_dir_name(self.current_id())

    def get_dir_name(self, id: int | str):
        return self.root / (id if isinstance(id, str) else f"{id:04d}")


def compute_sharding(shape: tuple[int, ...], num_shards: int) -> tuple[int, ...]:
    """Compute shard shape given total array shape and desired number of shards.

    Args:
        shape: full shape of the array to be sharded
        num_shards: desired number of shards to split the array into

    Returns:
        shard_shape: shape of each shard, computed to approximately meet the target shard size
    """
    shard_shape = []
    escape_S = 1
    for Ni in shape:
        if (escape_S * Ni/(num_shards) > 1):
            Si =  escape_S * Ni // (num_shards)
            shard_shape.append(int(Si))
            break
        else:
            Si = 1
            shard_shape.append(Si)
            escape_S = escape_S * Ni

    if len(shard_shape) < len(shape):
        shard_shape.extend(shape[len(shard_shape):])

    return tuple(shard_shape)


@dataclass
class ZarrWriter:
    """
    Generalized streaming writer for multi-dimensional parameter sweeps with mixed scalar/trace readouts, using Zarr v3 sharding.

    Args:
        root: directory to store the Zarr and metadata files. The Zarr group will be created at root/vault.zarr.
        schema (Optional[MeasurementSchema]): defines the control axes and readout specifications.
            The writer uses this schema to initialize the Zarr arrays and
            optimize chunking/sharding strategies based on the writetype.
        tags (list[str]): optional list of tags to categorize or annotate the measurement.
        dtype (str): numpy dtype string for readout data arrays (default "float32"). Used for array creation and shard size estimation.
            Control-variable coordinate arrays are always stored as float64, so GHz-scale sweep points stay distinct.
        target_file_size_bytes (int): desired shard file size in bytes (default 1MB); used to compute shard shapes for trace/array data
        overwrite (bool): if True, existing arrays are re-created and the run's metadata starts afresh;
            otherwise existing arrays are kept and so are the run's metadata values (started, tags, ...).
            It does not affect later metadata writes: write_metadata() and finish() always merge.
        initialize_arrays (bool): if True, Zarr arrays will be created at initialization based on the schema.
            If False, arrays can be created later using add_array(). Default is false.
        meta (dict): metadata known when the run starts (sample, operator, ...), written to metadata.yaml and
            the group attributes at initialization, together with "started" (timezone-aware ISO 8601,
            unless meta gives one). See finish() for the end of the run.

    Example usage:
    writer = ZarrWriter(
        root="path/to/data",
        schema=mschema,
        target_file_size_bytes=1 * 1024 * 1024,  # target ~1MB shards; adjust as needed
        overwrite=True,
    )
    """

    root: str | Path
    schema: Optional[MeasurementSchema] = None
    tags: list[str] = field(default_factory=list)

    # Behavior
    dtype: str = "float32"  # readout data arrays only (and their shard-size estimate); coordinates are float64
    overwrite: bool = False
    initialize_arrays: bool = False  # Whether to create Zarr arrays at initialization based on the schema. If False, arrays can be created later using add_array().
    target_file_size_bytes: int = 5 * 1024 * 1024  # target ~5MB shards; adjust as needed
    meta: Optional[dict] = None  # metadata known at start, written at initialization

    # Not user controlled
    _control_shape: tuple[int, ...] = field(init=False)
    _started: Optional[str] = field(init=False, default=None)

    def __post_init__(self):
        self.root = Path(self.root)
        self.root.mkdir(parents=True, exist_ok=True)

        # Local filesystem store (works on NAS paths)
        self.vault = zarr.group(str(self.root / "vault.zarr"))

        if self.schema is not None:
            self._control_shape = tuple(ax.length for ax in self.schema.control)

        if self.initialize_arrays:
            # Create/open arrays
            self._init_coord_arrays()
            self._init_data_arrays()
        self._write_start_metadata()
        if self.initialize_arrays:
            self.vault.attrs["zarro"] = serialize(self.schema.manifest)


    def _write_start_metadata(self):
        """metadata.yaml and group attributes at initialization: started, tags, the schema and meta.

        A fresh run (overwrite=True) starts both afresh. A writer reopened on an existing run keeps
        that run's values, "started" and "tags" included, except where meta sets them.
        """
        meta = dict(self.meta or {})
        fresh = self.overwrite
        existing = {} if fresh else {**dict(self.vault.attrs), **_meta.read_yaml(self.root / "metadata.yaml")}
        self._started = str(meta.get("started") or existing.get("started") or _meta.now().isoformat())
        data = serialize(meta | {"started": self._started})

        yaml_defaults = {"tags": self.tags} | (self.schema.meta if self.schema is not None else {})
        _meta.update_yaml(self.root / "metadata.yaml", data, defaults=serialize(yaml_defaults), replace=fresh)

        attrs_defaults = serialize({"tags": self.tags} | ({"schema": self.schema.meta} if self.schema is not None else {}))
        if fresh:
            self.vault.attrs.put(attrs_defaults | data)
        else:
            current = dict(self.vault.attrs)
            self.vault.attrs.update({k: v for k, v in attrs_defaults.items() if k not in current} | data)


    def _init_coord_arrays(self):
        """Initialize coordinate arrays for control variables."""
        grid = _dims.grid_dims([ax.names for ax in self.schema.control])
        for ax, dim in zip(self.schema.control, grid):
            for var in ax.controls:
                arr = self.vault.create_array(
                    name=var.name,
                    shape=var.values.shape,
                    dtype="float64",  # float32 would merge distinct GHz-scale sweep points
                    dimension_names=[dim],
                    attributes=_dims.array_attrs(var.unit),
                    overwrite=self.overwrite,
                )
                arr[:] = np.asarray(var.values)


    def _init_data_arrays(self):
        """Initialize data arrays for measurement readouts."""
        axes = [ax.names for ax in self.schema.control]
        grid = _dims.grid_dims(axes)
        coordinates = _dims.coordinates_attr(axes)
        # NaN marks unwritten points (live or aborted runs) for any reader; integer dtypes keep 0
        fill_value = np.nan if np.dtype(self.dtype).kind == "f" else None

        n_grid = len(self._control_shape)
        itemsize = np.dtype(self.dtype).itemsize

        for readout in self.schema.readout:
            trailing = tuple(readout.shape or ())
            shape = self._control_shape + trailing
            inner = _split_readout(trailing, itemsize)
            if inner is not None:
                # large readout: one shard file per grid point, chunked inside the readout
                shard_shape = (1,) * n_grid + trailing
                chunk_shape = (1,) * n_grid + inner
            else:
                chunk_shape = self._get_chunk_shape() + trailing
                if not trailing or self.schema.writetype == WriteType.ALL:
                    shard_shape = None
                else:
                    shard_shape = self._get_shard_shape(shape, len(trailing))

            arr = self.vault.create_array(
                name=readout.name,
                shape=shape,
                shards=shard_shape,
                chunks=chunk_shape,
                dtype=self.dtype,  # FIX: use self.dtype instead of hardcoded "float32"
                fill_value=fill_value,
                dimension_names=_readout_dims(readout.name, readout, grid, len(shape) - len(grid)),
                attributes=_dims.array_attrs(readout.unit, coordinates),
                overwrite=self.overwrite,
            )

            _write_trailing_coords(self.vault, readout, self.overwrite)


    def _get_chunk_shape(self) -> tuple[int, ...]:
        """
        Determine the chunk shape for writing based on the writetype and control shape.
        """
        shape = self._control_shape

        match self.schema.writetype:
            case WriteType.POINTWISE:
                return (1,) * len(shape)

            case WriteType.TRACEWISE:
                return (1,) * (len(shape) - 1) + (shape[-1],)

            case WriteType.IMAGEWISE:
                # FIX: replaced assert with ValueError so validation isn't stripped by python -O
                if len(shape) <= 1:
                    raise ValueError("Control shape must have at least two dimensions for imagewise writes")
                return (1,) * (len(shape) - 2) + (shape[-2], shape[-1])

            case WriteType.ALL:
                return shape


    def _get_shard_shape(self, shape: tuple[int, ...], n_trailing: int) -> tuple[int, ...]:
        """
        Compute the shard shape for a given array shape and target shard size.
        The last n_trailing dims are the readout's own and are never split.
        """
        # Compute the total number of elements in the array
        total_elements = np.prod(shape)

        # FIX: use actual dtype itemsize instead of hardcoded 4 (which assumed float32)
        itemsize = np.dtype(self.dtype).itemsize
        num_shards = max(1, total_elements * itemsize // self.target_file_size_bytes)

        match self.schema.writetype:
            case WriteType.POINTWISE:
                index = slice(None)
                outro = slice(0)
            case WriteType.TRACEWISE:
                index = slice(None, -1)
                outro = slice(-1, None)
            case WriteType.IMAGEWISE:
                index = slice(None, -2)
                outro = slice(-2, None)
            # FIX: WriteType.ALL was missing, causing UnboundLocalError if reached
            case WriteType.ALL:
                return shape  # no sharding needed for full writes

        n_grid = len(shape) - n_trailing
        grid_shape = shape[:n_grid]  # control dims only
        return compute_sharding(grid_shape[index], num_shards) + grid_shape[outro] + shape[n_grid:]


    def _write(self, index: tuple[int, ...], data: dict[str, np.ndarray], writetype: WriteType):
        """Generalized write method that dispatches based on writetype."""

        match writetype:
            case WriteType.POINTWISE:
                num_slices = 0
            case WriteType.TRACEWISE:
                num_slices = 1
            case WriteType.IMAGEWISE:
                num_slices = 2
            case _:
                raise ValueError(f"Unsupported writetype: {writetype}")

        # FIX: error message said "- 1" regardless of writetype; now uses actual num_slices
        if len(index) != len(self._control_shape) - num_slices:
            raise ValueError(f"index length {len(index)} does not match control dims {len(self._control_shape) - num_slices}")

        # Write each dataset
        for name, value in data.items():
            if name not in self.vault:
                raise KeyError(f"Unknown dataset '{name}'")

            arr = self.vault[name]
            value = np.asarray(value, dtype=arr.dtype)

            self._check_input_shape(value, arr.shape[len(index):], name)
            arr[index] = value


    def write_point(self, index: tuple[int, ...], data: dict[str, np.ndarray]):
       self._write(index, data, writetype=WriteType.POINTWISE)


    def write_trace(self, index: tuple[int, ...], data: dict[str, np.ndarray]):
        self._write(index, data, writetype=WriteType.TRACEWISE)


    def write_image(self, index: tuple[int, ...], data: dict[str, np.ndarray]):
        self._write(index, data, writetype=WriteType.IMAGEWISE)


    def write_all(self, data: dict[str, np.ndarray]):
        # Write each dataset
        for name, value in data.items():
            if name not in self.vault:
                raise KeyError(f"Unknown dataset '{name}'")

            arr = self.vault[name]
            value = np.asarray(value, dtype=arr.dtype)
            self._check_input_shape(value, arr.shape, name)

            arr[...] = value


    def _check_input_shape(self, value: np.ndarray, expected_shape: tuple[int, ...], name: str):
        if value.shape != expected_shape:
            raise ValueError(f"Dataset '{name}' expects shape {expected_shape} but got {value.shape}")


    def write_yaml(self, meta: dict[str, str] = None):
        """Write a simple YAML manifest with experiment metadata, including control axis names and readout names.
        This is separate from the Zarr attributes and can be used for quick inspection or compatibility with other tools.
        The values are merged into the existing file, which is replaced atomically.

        Args:
            meta: additional metadata to include in the YAML file, as a dictionary of key-value pairs.
            This can be used to add custom metadata fields beyond the standard control and readout information.
        """
        metadata = {"tags": self.tags}
        if self.schema is not None:
            metadata |= self.schema.meta
        if meta:
            metadata |= meta  # Merge additional metadata if provided
        # merged into the existing file (keeps started, ...), whatever overwrite is
        _meta.update_yaml(self.root / "metadata.yaml", serialize(metadata))


    def write_metadata(self, meta: dict = None):
        """
        Write experiment metadata as Zarr group attributes. This can include control axis names, readout names,
        and any additional metadata provided by the user.
        Zarr attributes are stored as JSON-serializable key-value pairs and can be accessed programmatically when reading the Zarr group,
        making them useful for storing structured metadata alongside the data arrays.

        Args:
            meta: additional metadata to include in the Zarr attributes, as a dictionary of key-value pairs.
                This can be used to add custom metadata fields beyond the standard control and readout information.
        """
        metadata = {
            "date": datetime.now().isoformat(),  # FIX: was str(self.root), which stored the path not the date
            "schema": self.schema.meta if self.schema is not None else "none",
            "tags": self.tags
        }
        if meta:
            metadata |= meta  # Merge additional metadata if provided
        if self.schema is not None:
            metadata["zarro"] = self.schema.manifest  # also covers initialize_arrays=False
        metadata = serialize(metadata)
        self.vault.attrs.update(metadata)  # update, not put: keeps the attrs["zarro"] manifest
        self.write_yaml(meta)  # Also write a human-readable YAML manifest


    def finish(self, status: str = "completed", meta: dict = None):
        """Record how the run ended, in metadata.yaml and the group attributes. Never touches the arrays.

        Adds status, finished (timezone-aware ISO 8601) and duration_s (from started) to *meta*,
        then merges everything like write_metadata().

        Args:
            status: "completed", "stopped", "error" or "interrupted" (ValueError otherwise).
            meta: further metadata to record, e.g. {"points_written": 1200}.
        """
        _meta.check_status(status)
        finished = _meta.now().isoformat()
        end = {"status": status, "finished": finished}
        duration = _meta.seconds_between(self._started, finished)
        if duration is not None:
            end["duration_s"] = round(duration, 3)
        self.write_metadata((meta or {}) | end)


    def add_array(self, name: str, value: np.ndarray | list, meta: dict[str] = None,
                  dims: Optional[list[str]] = None):
        """Add a new array to the vault after initialization. Useful for adding derived datasets.

        Args:
            dims: dimension names, one per axis, used by xarray. An array whose single dim has its
                own name (dims=[name]) becomes a coordinate. Default "{name}.dim0", "{name}.dim1", ...
        """
        if name in self.vault and not self.overwrite:
            raise KeyError(f"Dataset '{name}' already exists")

        value = np.asarray(value)
        dims = list(dims) if dims is not None else _dims.generic_dims(name, value.ndim)
        if len(dims) != value.ndim:
            raise ValueError(f"array '{name}' has {value.ndim} dims, got dims={dims}")

        arr = self.vault.create_array(
            name=name,
            shape=value.shape,
            dtype=value.dtype,
            dimension_names=dims,
            overwrite=self.overwrite,
            attributes=meta
        )
        arr[...] = value


    def dump(self, data: dict, meta: dict = None, dims: Optional[dict[str, list[str]]] = None):
        """Write arrays and group attributes in one go (schemaless writing).

        Args:
            dims: optional {array name: dimension names}; see add_array.
        """
        self.vault.attrs.update(meta or {})
        for key, value in data.items():
            self.add_array(name=key, value=value, dims=(dims or {}).get(key))


@dataclass
class NpzWriter:

    """Simple writer that saves data as .npz files, organized by control axis values. Not optimized for large datasets or complex schemas."""
    root: str | Path
    schema: Optional[MeasurementSchema] = None
    tags: list[str] = field(default_factory=list)

    #Behavior
    overwrite: bool = False
    compressed: bool = False

    def __post_init__(self):
        self.root = Path(self.root)
        self.root.mkdir(parents=True, exist_ok=True)


    def write(self, data: dict[str, np.ndarray]):
        filename = self.root / "data.npz"  # FIX: removed unnecessary f-string prefix
        if self.overwrite and filename.exists():
            filename.unlink()  # Remove existing file if overwrite is True
        if self.compressed:
            np.savez_compressed(filename, **data)
        else:
            np.savez(filename, **data)


    def write_metadata(self, meta: dict = None):
        metadata_path = self.root / "metadata.yaml"

        metadata = {"tags": self.tags}
        if self.schema is not None:
            metadata |= self.schema.meta
        if meta:
            metadata |= meta  # Merge additional metadata if provided

        metadata_path.write_text(yaml.safe_dump(serialize(metadata), sort_keys=False))


@dataclass
class StreamingWriter:
    """
    Append-only writer for open-ended time-series data where the total number
    of samples is not known in advance.

    Arrays start at size 0 and grow along the time axis with each call to
    append(). Samples are buffered in memory and flushed to disk in batches
    of chunk_size (or sooner, once max_buffer_bytes are buffered) to minimise
    the number of resize operations.

    A '_time' array is always written alongside the data, storing Unix
    timestamps (float64) for each sample.

    Args:
        root:        directory for vault.zarr and metadata.yaml
        readouts:    dict mapping readout name to either its trailing shape
                     (() for scalars, (N,) for traces, (H, W) for images, 3-D
                     for volumes, 4-D for arrays) or a
                     ReadoutSpecs, which also records unit and trailing_dims
                     (see ReadoutSpecs). A ReadoutSpecs name must match its key.
                     Both forms can be mixed.
                     Example: {"lockin_X": (), "S21": ReadoutSpecs("S21", DataKind.TRACE,
                               shape=(1601,), unit="dBm",
                               trailing_dims=[TrailingDim("freq", unit="Hz", values=freqs)])}
        chunk_size:  number of samples per chunk along the time axis.
                     Also the buffer size — flush() is called automatically
                     once this many samples have been buffered. Readouts
                     larger than MAX_CHUNK_BYTES per sample are chunked one
                     sample at a time and inside the sample instead.
        max_buffer_bytes: flush() is also called once the buffered samples
                     take this many bytes (default 256 MB), so large readouts
                     such as volumes are not held chunk_size at a time.
        dtype:       numpy dtype for all data arrays (default "float32").
        tags:        free-form tags, written to metadata at init and on close().
        overwrite:   if True, an existing vault at root will be overwritten.
        meta:        metadata known at start (sample, operator, ...), written to
                     metadata.yaml and the group attributes at init together with
                     "started", "tags" and "readouts". close() adds the end.
    """

    root: str | Path
    readouts: dict[str, tuple | ReadoutSpecs]
    chunk_size: int = 256
    max_buffer_bytes: int = 256 * 1024 * 1024
    dtype: str = "float32"
    tags: list[str] = field(default_factory=list)
    overwrite: bool = False
    meta: Optional[dict] = None

    _count: int = field(init=False, default=0)
    _started: Optional[str] = field(init=False, default=None)
    _buf_time: list = field(init=False, default_factory=list)
    _buf_data: dict = field(init=False, default_factory=dict)
    _trailing: dict = field(init=False, default_factory=dict)
    _buf_bytes: int = field(init=False, default=0)

    def __post_init__(self):
        for name, r in self.readouts.items():
            if isinstance(r, ReadoutSpecs) and r.name != name:
                raise ValueError(f"readouts key '{name}' does not match ReadoutSpecs name '{r.name}'")
        self._trailing = {
            name: tuple(r.shape or ()) if isinstance(r, ReadoutSpecs) else tuple(r)
            for name, r in self.readouts.items()
        }
        kinds = {name: _dims.readout_kind(len(t)) for name, t in self._trailing.items()}  # >4-D raises

        self.root = Path(self.root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.vault = zarr.group(str(self.root / "vault.zarr"))
        self._buf_data = {name: [] for name in self.readouts}

        # Timestamp coordinate array — always present
        self.vault.create_array(
            name="_time",
            shape=(0,),
            chunks=(self.chunk_size,),
            dtype="float64",
            dimension_names=[_dims.TIME_DIM],
            attributes={"units": _dims.TIME_UNITS},
            overwrite=self.overwrite,
        )

        manifest = []
        itemsize = np.dtype(self.dtype).itemsize
        for name, trailing in self._trailing.items():
            spec = self.readouts[name]
            inner = _split_readout(trailing, itemsize)
            self.vault.create_array(
                name=name,
                shape=(0,) + trailing,
                chunks=(self.chunk_size,) + trailing if inner is None else (1,) + inner,
                dtype=self.dtype,
                dimension_names=_readout_dims(name, spec, [_dims.TIME_DIM], len(trailing)),
                attributes=_dims.array_attrs(getattr(spec, "unit", None), "_time"),
                overwrite=self.overwrite,
            )
            if isinstance(spec, ReadoutSpecs):
                _write_trailing_coords(self.vault, spec, self.overwrite)
                manifest.append(_readout_manifest(spec))
            else:
                manifest.append({
                    "name": name, "kind": kinds[name],
                    "shape": list(trailing), "unit": None, "trailing_dims": [],
                })

        # start metadata, after the arrays exist (creating them fails on an existing vault
        # without overwrite, and then nothing of that run is touched); a new monitor starts afresh
        meta = dict(self.meta or {})
        self._started = str(meta.get("started") or _meta.now().isoformat())
        start = serialize({"started": self._started, "tags": self.tags,
                           "readouts": {k: list(v) for k, v in self._trailing.items()}} | meta)
        _meta.update_yaml(self.root / "metadata.yaml", start, replace=True)
        self.vault.attrs.put(start | {"zarro": {"version": 2, "kind": "monitor", "axes": [], "readouts": manifest}})

    def append(self, data: dict, timestamp: float = None):
        """Buffer one sample. Flushes to disk automatically when chunk_size samples or
        max_buffer_bytes are buffered.

        Args:
            data:      dict mapping readout name to value (scalar or 1-D to 4-D array).
            timestamp: Unix timestamp for this sample. Defaults to datetime.now().
        """
        if timestamp is None:
            timestamp = datetime.now().timestamp()
        self._buf_time.append(timestamp)
        for name, value in data.items():
            sample = np.asarray(value, dtype=self.dtype)
            self._buf_data[name].append(sample)
            self._buf_bytes += sample.nbytes
        if len(self._buf_time) >= self.chunk_size or self._buf_bytes >= self.max_buffer_bytes:
            self.flush()

    def flush(self):
        """Write all buffered samples to disk in a single resize + write operation."""
        n_new = len(self._buf_time)
        if n_new == 0:
            return
        n_old = self._count
        n_total = n_old + n_new

        self.vault["_time"].resize((n_total,))
        self.vault["_time"][n_old:n_total] = np.array(self._buf_time)

        for name, samples in self._buf_data.items():
            if not samples:
                continue
            arr = self.vault[name]
            arr.resize((n_total,) + arr.shape[1:])
            arr[n_old:n_total] = np.stack(samples)

        self._count = n_total
        self._buf_bytes = 0
        self._buf_time = []
        self._buf_data = {name: [] for name in self.readouts}

    def close(self, meta: dict = None, *, status: str = "completed"):
        """Flush remaining buffered samples and record the end of the run.

        Merges into the Zarr group attributes (JSON) and metadata.yaml, consistent
        with ZarrWriter.finish(): status, finished, duration_s and count are added.

        Args:
            meta:   additional key-value pairs to include in the metadata.
            status: "completed" (default), "stopped", "error" or "interrupted".
        """
        _meta.check_status(status)
        self.flush()
        finished = _meta.now().isoformat()
        metadata = {
            "date":     datetime.now().isoformat(),
            "count":    self._count,
            "tags":     self.tags,
            "readouts": {k: list(v) for k, v in self._trailing.items()},
        }
        if meta:
            metadata |= meta
        metadata |= {"status": status, "finished": finished}
        duration = _meta.seconds_between(self._started, finished)
        if duration is not None:
            metadata["duration_s"] = round(duration, 3)
        metadata = serialize(metadata)
        self.vault.attrs.update(metadata)
        _meta.update_yaml(self.root / "metadata.yaml", metadata)
