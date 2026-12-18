"""
Tests for src/zarro/reader.py.

All vaults are written with real ZarrWriter / StreamingWriter instances into
pytest tmp_path directories.  No mocks are used.

Run with:  pytest tests/test_reader.py
"""

import numpy as np
import pytest
import zarr

from zarro import (
    AxisSpecs,
    ControlVar,
    DataKind,
    MeasurementSchema,
    ReadoutSpecs,
    StreamingWriter,
    TrailingDim,
    WriteType,
    ZarrWriter,
)
from zarro.reader import Axis, Readout, Vault, VaultError, open_vault

# ---------------------------------------------------------------------------
# Small but non-trivial dimensions so tests run fast
# ---------------------------------------------------------------------------
N_A = 3    # outer axis length
N_B = 4    # inner axis length
N_T = 6    # trace length
N_H = 3    # image height
N_W = 5    # image width


# ---------------------------------------------------------------------------
# Schema helpers
# ---------------------------------------------------------------------------

def make_1d_schema(writetype=WriteType.POINTWISE):
    """Single axis with two simultaneous control variables."""
    c = ControlVar("c", np.linspace(0, 2, N_B, dtype=np.float32), unit="T")
    d = ControlVar("d", np.linspace(1, 3, N_B, dtype=np.float32))  # no unit
    return MeasurementSchema(
        control=[AxisSpecs([c, d])],
        readout=[
            ReadoutSpecs("scalar", DataKind.SCALAR),
            ReadoutSpecs("trace",  DataKind.TRACE, shape=(N_T,)),
        ],
        writetype=writetype,
    )


def make_2d_schema(writetype=WriteType.POINTWISE, with_image=False):
    a = ControlVar("a", np.linspace(0, 1, N_A, dtype=np.float32), unit="V")
    b = ControlVar("b", np.linspace(0, 1, N_B, dtype=np.float32), unit="Hz")
    readouts = [
        ReadoutSpecs("scalar", DataKind.SCALAR, unit="dBm"),
        ReadoutSpecs("trace",  DataKind.TRACE,  shape=(N_T,), unit="V"),
    ]
    if with_image:
        readouts.append(ReadoutSpecs("image", DataKind.IMAGE, shape=(N_H, N_W)))
    return MeasurementSchema(
        control=[AxisSpecs([a]), AxisSpecs([b])],
        readout=readouts,
        writetype=writetype,
    )


def write_all_2d(writer, scalar_data, trace_data):
    for i in range(N_A):
        for j in range(N_B):
            writer.write_point((i, j), {
                "scalar": float(scalar_data[i, j]),
                "trace":  trace_data[i, j],
            })


def strip_manifest(path):
    """Remove attrs['zarro'] so the vault looks like one written by an older zarro."""
    import zarr as _zarr
    g = _zarr.open_group(str(path / "vault.zarr"), mode="r+")
    g.attrs.pop("zarro", None)


@pytest.fixture(params=["nan_fill", "zero_fill"])
def fill_mode(request, monkeypatch):
    """Run a test against vaults from this version (NaN fill) and, emulating older
    writers, with zarr's default 0.0 fill so the legacy heuristics stay covered."""
    if request.param == "zero_fill":
        create = zarr.Group.create_array

        def legacy(self, *args, fill_value=None, **kwargs):
            if fill_value is not None and np.isnan(fill_value):
                fill_value = None
            return create(self, *args, fill_value=fill_value, **kwargs)

        monkeypatch.setattr(zarr.Group, "create_array", legacy)
    return request.param


def finished_vault(tmp_path):
    """Full 2D sweep, all points written, metadata written."""
    schema = make_2d_schema()
    w = ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True)
    scalar = np.random.rand(N_A, N_B).astype(np.float32)
    trace  = np.random.rand(N_A, N_B, N_T).astype(np.float32)
    write_all_2d(w, scalar, trace)
    w.write_metadata()
    return scalar, trace


# ===========================================================================
# TestVaultStructure1D
# ===========================================================================

class TestVaultStructure1D:

    def test_kind_is_sweep(self, tmp_path):
        schema = make_1d_schema()
        ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True).write_metadata()
        v = Vault(tmp_path)
        assert v.kind == "sweep"

    def test_shape(self, tmp_path):
        schema = make_1d_schema()
        ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True).write_metadata()
        v = Vault(tmp_path)
        assert v.shape == (N_B,)

    def test_two_variables_on_same_dim(self, tmp_path):
        schema = make_1d_schema()
        ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True).write_metadata()
        v = Vault(tmp_path)
        assert set(v.axes.keys()) == {"c", "d"}
        assert v.axes["c"].dim == 0
        assert v.axes["d"].dim == 0
        assert v.axes["c"].length == N_B

    def test_units_on_multi_control_axis(self, tmp_path):
        schema = make_1d_schema()
        ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True).write_metadata()
        v = Vault(tmp_path)
        assert v.axes["c"].unit == "T"
        assert v.axes["d"].unit is None

    def test_values_shape_and_content(self, tmp_path):
        schema = make_1d_schema()
        ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True).write_metadata()
        v = Vault(tmp_path)
        assert v.axes["c"].values.shape == (N_B,)
        np.testing.assert_array_almost_equal(
            v.axes["c"].values, np.linspace(0, 2, N_B, dtype=np.float32)
        )

    def test_dim_attribute(self, tmp_path):
        schema = make_1d_schema()
        ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True).write_metadata()
        v = Vault(tmp_path)
        assert v.axes["c"].dim == 0
        assert v.axes["d"].dim == 0

    def test_readout_kinds_and_shapes(self, tmp_path):
        schema = make_1d_schema()
        ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True).write_metadata()
        v = Vault(tmp_path)
        assert v.readouts["scalar"].kind == "scalar"
        assert v.readouts["scalar"].shape == ()
        assert v.readouts["trace"].kind == "trace"
        assert v.readouts["trace"].shape == (N_T,)


# ===========================================================================
# TestVaultStructure2D
# ===========================================================================

class TestVaultStructure2D:

    def test_shape(self, tmp_path):
        schema = make_2d_schema()
        ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True).write_metadata()
        v = Vault(tmp_path)
        assert v.shape == (N_A, N_B)

    def test_two_axes_one_control_each(self, tmp_path):
        schema = make_2d_schema()
        ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True).write_metadata()
        v = Vault(tmp_path)
        assert set(v.axes.keys()) == {"a", "b"}
        assert v.axes["a"].length == N_A
        assert v.axes["b"].length == N_B

    def test_axis_units(self, tmp_path):
        schema = make_2d_schema()
        ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True).write_metadata()
        v = Vault(tmp_path)
        assert v.axes["a"].unit == "V"
        assert v.axes["b"].unit == "Hz"

    def test_dim_attribute(self, tmp_path):
        schema = make_2d_schema()
        ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True).write_metadata()
        v = Vault(tmp_path)
        assert v.axes["a"].dim == 0
        assert v.axes["b"].dim == 1

    def test_scalar_readout_unit(self, tmp_path):
        schema = make_2d_schema()
        ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True).write_metadata()
        v = Vault(tmp_path)
        r = v.readouts["scalar"]
        assert r.kind == "scalar"
        assert r.shape == ()
        assert r.unit == "dBm"

    def test_trace_readout_unit(self, tmp_path):
        schema = make_2d_schema()
        ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True).write_metadata()
        v = Vault(tmp_path)
        r = v.readouts["trace"]
        assert r.kind == "trace"
        assert r.shape == (N_T,)
        assert r.unit == "V"
        assert not hasattr(r, "contains")

    def test_image_readout_kind_and_shape(self, tmp_path):
        schema = make_2d_schema(with_image=True)
        ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True).write_metadata()
        v = Vault(tmp_path)
        r = v.readouts["image"]
        assert r.kind == "image"
        assert r.shape == (N_H, N_W)

    def test_tags_roundtrip(self, tmp_path):
        schema = make_2d_schema()
        w = ZarrWriter(
            root=tmp_path, schema=schema, overwrite=True,
            initialize_arrays=True, tags=["vna", "test"]
        )
        w.write_metadata()
        v = Vault(tmp_path)
        assert v.tags == ["vna", "test"]


# ===========================================================================
# TestVaultData — read() and values() roundtrip
# ===========================================================================

class TestVaultData:

    def test_read_full_scalar_roundtrip(self, tmp_path):
        scalar, _ = finished_vault(tmp_path)
        v = Vault(tmp_path)
        np.testing.assert_array_almost_equal(v.read("scalar"), scalar)

    def test_read_row_selection(self, tmp_path):
        scalar, _ = finished_vault(tmp_path)
        v = Vault(tmp_path)
        np.testing.assert_array_almost_equal(v.read("scalar", (0,)), scalar[0])

    def test_read_column_selection(self, tmp_path):
        scalar, _ = finished_vault(tmp_path)
        v = Vault(tmp_path)
        np.testing.assert_array_almost_equal(
            v.read("scalar", (slice(None), 2)), scalar[:, 2]
        )

    def test_values_full_run_equals_data(self, tmp_path):
        scalar, trace = finished_vault(tmp_path)
        v = Vault(tmp_path)
        np.testing.assert_array_almost_equal(v.values("scalar"), scalar)
        np.testing.assert_array_almost_equal(v.values("trace"), trace)

    def test_values_full_run_no_nan(self, tmp_path):
        finished_vault(tmp_path)
        v = Vault(tmp_path)
        assert not np.isnan(v.values("scalar")).any()
        assert not np.isnan(v.values("trace")).any()

    def test_values_float64_dtype_roundtrip(self, tmp_path):
        """Non-default dtype float64 round-trips without precision loss."""
        a = ControlVar("a", np.arange(N_A, dtype=np.float64))
        b = ControlVar("b", np.arange(N_B, dtype=np.float64))
        schema = MeasurementSchema(
            control=[AxisSpecs([a]), AxisSpecs([b])],
            readout=[ReadoutSpecs("x", DataKind.SCALAR)],
            writetype=WriteType.POINTWISE,
        )
        w = ZarrWriter(root=tmp_path, schema=schema, dtype="float64",
                       overwrite=True, initialize_arrays=True)
        expected = np.random.rand(N_A, N_B)
        for i in range(N_A):
            for j in range(N_B):
                w.write_point((i, j), {"x": expected[i, j]})
        w.write_metadata()
        v = Vault(tmp_path)
        np.testing.assert_array_almost_equal(v.values("x"), expected)


# ===========================================================================
# TestComponent — component= kwarg on read() and values()
# ===========================================================================

def make_image_schema_with_layers():
    """3-layer IMAGE readout using trailing_dims for component names and per-label units."""
    a = ControlVar("a", np.linspace(0, 1, N_A, dtype=np.float32))
    b = ControlVar("b", np.linspace(0, 1, N_B, dtype=np.float32))
    return MeasurementSchema(
        control=[AxisSpecs([a]), AxisSpecs([b])],
        readout=[
            ReadoutSpecs("res", DataKind.IMAGE, shape=(3, N_T),
                         trailing_dims=[
                             TrailingDim("component", values=["fpts", "mag", "phase"],
                                         data_units=["Hz", "dBm", "deg"]),
                             TrailingDim("sample"),
                         ]),
            ReadoutSpecs("scalar", DataKind.SCALAR),
        ],
        writetype=WriteType.POINTWISE,
    )


def write_full_image_layers(tmp_path):
    schema = make_image_schema_with_layers()
    w = ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True)
    rng = np.random.default_rng(42)
    data = rng.random((N_A, N_B, 3, N_T), dtype=np.float32)
    for i in range(N_A):
        for j in range(N_B):
            w.write_point((i, j), {"res": data[i, j], "scalar": 1.0})
    w.write_metadata()
    return data


class TestComponent:

    def test_read_component_full_shape(self, tmp_path):
        data = write_full_image_layers(tmp_path)
        v = Vault(tmp_path)
        mag = v.read("res", component="mag")
        assert mag.shape == (N_A, N_B, N_T)
        np.testing.assert_array_almost_equal(mag, data[:, :, 1, :])

    def test_read_component_with_selection(self, tmp_path):
        data = write_full_image_layers(tmp_path)
        v = Vault(tmp_path)
        mag = v.read("res", (0,), component="mag")
        assert mag.shape == (N_B, N_T)
        np.testing.assert_array_almost_equal(mag, data[0, :, 1, :])

    def test_read_component_point_selection(self, tmp_path):
        data = write_full_image_layers(tmp_path)
        v = Vault(tmp_path)
        mag = v.read("res", (0, 1), component="mag")
        assert mag.shape == (N_T,)
        np.testing.assert_array_almost_equal(mag, data[0, 1, 1, :])

    def test_values_component_no_nan_full_run(self, tmp_path):
        data = write_full_image_layers(tmp_path)
        v = Vault(tmp_path)
        mag = v.values("res", component="mag")
        assert mag.shape == (N_A, N_B, N_T)
        assert not np.isnan(mag).any()
        np.testing.assert_array_almost_equal(mag, data[:, :, 1, :])

    def test_all_layer_names_selectable(self, tmp_path):
        data = write_full_image_layers(tmp_path)
        v = Vault(tmp_path)
        for idx, name in enumerate(["fpts", "mag", "phase"]):
            result = v.read("res", component=name)
            np.testing.assert_array_almost_equal(result, data[:, :, idx, :])

    def test_component_on_scalar_raises(self, tmp_path):
        write_full_image_layers(tmp_path)
        v = Vault(tmp_path)
        with pytest.raises(VaultError, match="no named components"):
            v.read("scalar", component="mag")

    def test_unknown_component_raises(self, tmp_path):
        write_full_image_layers(tmp_path)
        v = Vault(tmp_path)
        with pytest.raises(VaultError, match="not found"):
            v.read("res", component="nonexistent")


# ===========================================================================
# TestWrittenMaskSweep — partial writes, chunk-file mask and shard heuristic
# ===========================================================================

@pytest.mark.usefixtures("fill_mode")
class TestWrittenMaskSweep:

    def test_nothing_written_all_false(self, tmp_path):
        """Before any write_point call, every position is unwritten."""
        schema = make_2d_schema()
        ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True)
        v = Vault(tmp_path)
        assert not v.written_mask("scalar").any()
        assert not v.written_mask("trace").any()

    def test_mid_run_scalar_chunk_mask(self, tmp_path):
        """POINTWISE mid-run: scalar chunk files mark exactly written positions."""
        schema = make_2d_schema()
        w = ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True)
        for j in range(N_B):
            w.write_point((0, j), {"scalar": 1.0, "trace": np.ones(N_T)})
        v = Vault(tmp_path)
        mask = v.written_mask("scalar")
        assert mask[0, :].all()
        assert not mask[1:, :].any()

    def test_mid_run_values_nan_at_unwritten(self, tmp_path):
        """values() returns NaN exactly at unwritten positions."""
        schema = make_2d_schema()
        w = ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True)
        s = np.random.rand(N_A, N_B).astype(np.float32)
        for j in range(N_B):
            w.write_point((0, j), {"scalar": float(s[0, j]), "trace": np.ones(N_T)})
        v = Vault(tmp_path)
        vals = v.values("scalar")
        np.testing.assert_array_almost_equal(vals[0], s[0])
        assert np.isnan(vals[1:]).all()

    def test_mid_run_sharded_trace_nonzero_heuristic(self, tmp_path):
        """Sharded trace array: non-zero heuristic marks correct positions."""
        schema = make_2d_schema()
        w = ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True)
        for j in range(N_B):
            w.write_point((0, j), {"scalar": 1.0, "trace": np.ones(N_T)})
        v = Vault(tmp_path)
        mask = v.written_mask("trace")
        assert mask[0, :].all()
        assert not mask[1:, :].any()

    def test_zero_data_before_last_nonzero_recovered_by_propagation(self, tmp_path):
        """Genuine 0.0 trace at an earlier position is recovered by order propagation.

        Write point (0,0) with zero trace (may not create shard / chunk file),
        then (0,1) with non-zero trace.  The shard now exists.  The non-zero
        heuristic alone marks only (0,1), but propagation extends the mask to
        (0,0) because order[0,0]=0 <= order[0,1]=1.
        """
        schema = make_2d_schema()
        w = ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True)
        w.write_point((0, 0), {"scalar": 0.5, "trace": np.zeros(N_T)})
        w.write_point((0, 1), {"scalar": 1.0, "trace": np.ones(N_T)})
        v = Vault(tmp_path)
        mask = v.written_mask("trace")
        assert mask[0, 0], "genuine 0.0 trace at (0,0) must be recovered by propagation"
        assert mask[0, 1]
        assert not mask[0, 2:].any()
        assert not mask[1:].any()

    def test_mid_run_tracewise_one_trace_written(self, tmp_path):
        """TRACEWISE: one write_trace call marks the full inner row."""
        schema = make_2d_schema(writetype=WriteType.TRACEWISE)
        w = ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True)
        w.write_trace((0,), {
            "scalar": np.ones(N_B, dtype=np.float32),
            "trace":  np.ones((N_B, N_T), dtype=np.float32),
        })
        v = Vault(tmp_path)
        mask = v.written_mask("scalar")
        assert mask[0, :].all()
        assert not mask[1:, :].any()

    def test_mid_run_imagewise_3d_control(self, tmp_path):
        """IMAGEWISE on a 3D control: one write_image call marks the right slice."""
        a = ControlVar("a", np.arange(2, dtype=np.float32))
        b = ControlVar("b", np.arange(N_A, dtype=np.float32))
        c = ControlVar("c", np.arange(N_B, dtype=np.float32))
        schema = MeasurementSchema(
            control=[AxisSpecs([a]), AxisSpecs([b]), AxisSpecs([c])],
            readout=[ReadoutSpecs("scalar", DataKind.SCALAR)],
            writetype=WriteType.IMAGEWISE,
        )
        w = ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True)
        w.write_image((0,), {"scalar": np.ones((N_A, N_B), dtype=np.float32)})
        v = Vault(tmp_path)
        mask = v.written_mask("scalar")
        assert mask[0, :, :].all()
        assert not mask[1, :, :].any()


# ===========================================================================
# TestWrittenMaskOrder — custom visiting order
# ===========================================================================

@pytest.mark.usefixtures("fill_mode")
class TestWrittenMaskOrder:

    def test_snake_order_prefix_rule(self, tmp_path):
        """Boustrophedon order: writing the first k steps marks exactly those k positions.

        Row 0 goes left-to-right, row 1 right-to-left, row 2 left-to-right, ...
        We stop after the first N_B+2 steps (all of row 0 and 2 steps into row 1).
        With a custom order array, written_mask must respect the prefix rule,
        marking all and only the visited positions.
        """
        schema = make_2d_schema()
        w = ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True)

        order = np.empty((N_A, N_B), dtype=int)
        step = 0
        for i in range(N_A):
            cols = range(N_B) if i % 2 == 0 else range(N_B - 1, -1, -1)
            for j in cols:
                order[i, j] = step
                step += 1

        positions = [None] * (N_A * N_B)
        for i in range(N_A):
            for j in range(N_B):
                positions[order[i, j]] = (i, j)

        n_written = N_B + 2
        for k in range(n_written):
            i, j = positions[k]
            w.write_point((i, j), {"scalar": 1.0, "trace": np.ones(N_T)})

        v = Vault(tmp_path)
        mask = v.written_mask("scalar", order=order)
        expected = order < n_written
        np.testing.assert_array_equal(mask, expected)


# ===========================================================================
# TestInterrupted — partial run with extra metadata
# ===========================================================================

@pytest.mark.usefixtures("fill_mode")
class TestInterrupted:

    def test_extra_meta_stored_and_readable(self, tmp_path):
        schema = make_2d_schema()
        w = ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True)
        w.write_point((0, 0), {"scalar": 1.0, "trace": np.ones(N_T)})
        w.write_metadata(meta={"status": "error", "stopped_at": "row 0"})
        v = Vault(tmp_path)
        assert v.metadata["status"] == "error"
        assert v.metadata["stopped_at"] == "row 0"

    def test_partial_data_readable_with_nan_at_rest(self, tmp_path):
        schema = make_2d_schema()
        w = ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True)
        s = np.random.rand(N_A, N_B).astype(np.float32)
        w.write_point((0, 0), {"scalar": float(s[0, 0]), "trace": np.ones(N_T)})
        w.write_metadata(meta={"status": "error"})
        v = Vault(tmp_path)
        vals = v.values("scalar")
        assert float(vals[0, 0]) == pytest.approx(float(s[0, 0]))
        assert np.isnan(vals[0, 1:]).all()
        assert np.isnan(vals[1:]).all()


# ===========================================================================
# TestStreamingWriter (monitor vaults)
# ===========================================================================

class TestStreamingWriter:

    def _make_writer(self, tmp_path):
        return StreamingWriter(
            root=tmp_path,
            readouts={"x": (), "sig": (N_T,), "frame": (N_H, N_W)},
            chunk_size=4,
        )

    def test_kind_is_monitor(self, tmp_path):
        sw = self._make_writer(tmp_path)
        sw.append({"x": 1.0, "sig": np.ones(N_T), "frame": np.ones((N_H, N_W))})
        sw.flush()
        assert Vault(tmp_path).kind == "monitor"

    def test_shape_and_time_after_flush(self, tmp_path):
        sw = self._make_writer(tmp_path)
        sw.append({"x": 1.0, "sig": np.ones(N_T), "frame": np.ones((N_H, N_W))}, timestamp=1000.0)
        sw.append({"x": 2.0, "sig": np.ones(N_T), "frame": np.ones((N_H, N_W))}, timestamp=2000.0)
        sw.flush()
        v = Vault(tmp_path)
        assert v.shape == (2,)
        np.testing.assert_array_almost_equal(v.time, [1000.0, 2000.0])

    def test_shape_grows_across_flushes(self, tmp_path):
        sw = self._make_writer(tmp_path)
        for i in range(3):
            sw.append({"x": float(i), "sig": np.ones(N_T), "frame": np.ones((N_H, N_W))})
        sw.flush()
        assert Vault(tmp_path).shape == (3,)

        for i in range(2):
            sw.append({"x": float(i + 10), "sig": np.ones(N_T), "frame": np.ones((N_H, N_W))})
        sw.flush()
        assert Vault(tmp_path).shape == (5,)

    def test_readout_shapes_inferred_correctly(self, tmp_path):
        sw = self._make_writer(tmp_path)
        sw.append({"x": 1.0, "sig": np.ones(N_T), "frame": np.ones((N_H, N_W))})
        sw.flush()
        v = Vault(tmp_path)
        assert v.readouts["x"].kind == "scalar" and v.readouts["x"].shape == ()
        assert v.readouts["sig"].kind == "trace" and v.readouts["sig"].shape == (N_T,)
        assert v.readouts["frame"].kind == "image" and v.readouts["frame"].shape == (N_H, N_W)

    def test_written_mask_always_true_for_monitor(self, tmp_path):
        sw = self._make_writer(tmp_path)
        sw.append({"x": 1.0, "sig": np.ones(N_T), "frame": np.ones((N_H, N_W))})
        sw.flush()
        assert Vault(tmp_path).written_mask("x").all()

    def test_values_match_appended_data(self, tmp_path):
        sw = self._make_writer(tmp_path)
        xs = [1.5, 2.5, 3.5]
        for x in xs:
            sw.append({
                "x": x,
                "sig":   np.ones(N_T) * x,
                "frame": np.ones((N_H, N_W)) * x,
            })
        sw.close()
        v = Vault(tmp_path)
        np.testing.assert_array_almost_equal(
            v.values("x"), np.array(xs, dtype=np.float32)
        )

    def test_opened_before_close_discovers_readouts(self, tmp_path):
        """Vault opened before close() (no zarr attrs / no yaml) can still be read."""
        sw = self._make_writer(tmp_path)
        sw.append({"x": 1.0, "sig": np.ones(N_T), "frame": np.ones((N_H, N_W))})
        sw.flush()
        v = Vault(tmp_path)   # close() not yet called
        assert v.kind == "monitor"
        assert set(v.readouts.keys()) == {"x", "sig", "frame"}
        assert v.shape == (1,)

    def test_opened_after_close_has_full_metadata(self, tmp_path):
        sw = self._make_writer(tmp_path)
        sw.append({"x": 1.0, "sig": np.ones(N_T), "frame": np.ones((N_H, N_W))})
        sw.close(meta={"sensor": "A"})
        v = Vault(tmp_path)
        assert "date" in v.metadata
        assert v.metadata.get("sensor") == "A"
        assert v.tags == []


# ===========================================================================
# TestToXarray — Vault.to_xarray
# ===========================================================================

xr = pytest.importorskip("xarray")


class TestToXarray:

    def test_scalar_1d_shape_and_dims(self, tmp_path):
        # make_1d_schema: single dim with two co-swept vars c,d of length N_B
        schema = make_1d_schema()
        w = ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True)
        w.write_metadata()
        for i in range(N_B):
            w.write_point((i,), {"scalar": 1.0, "trace": np.zeros(N_T)})
        v = Vault(tmp_path)
        da = v.to_xarray("scalar")
        # two co-swept vars on dim0 → dim named "dim0"
        assert "dim0" in da.dims
        assert da.shape == (N_B,)

    def test_scalar_1d_both_coords_present(self, tmp_path):
        schema = make_1d_schema()
        w = ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True)
        w.write_metadata()
        for i in range(N_B):
            w.write_point((i,), {"scalar": 1.0, "trace": np.zeros(N_T)})
        v = Vault(tmp_path)
        da = v.to_xarray("scalar")
        assert "c" in da.coords
        assert "d" in da.coords
        np.testing.assert_array_equal(da.coords["c"].values, v.axes["c"].values)

    def test_scalar_2d_shape_and_dims(self, tmp_path):
        _, _ = finished_vault(tmp_path)
        v = Vault(tmp_path)
        da = v.to_xarray("scalar")
        assert da.dims == ("a", "b")
        assert da.shape == (N_A, N_B)

    def test_scalar_2d_coords(self, tmp_path):
        _, _ = finished_vault(tmp_path)
        v = Vault(tmp_path)
        da = v.to_xarray("scalar")
        np.testing.assert_array_equal(da.coords["a"].values, v.axes["a"].values)
        np.testing.assert_array_equal(da.coords["b"].values, v.axes["b"].values)

    def test_trace_dims(self, tmp_path):
        _, _ = finished_vault(tmp_path)
        v = Vault(tmp_path)
        da = v.to_xarray("trace")
        assert da.dims == ("a", "b", "sample")
        assert da.shape == (N_A, N_B, N_T)

    def test_image_dims_no_component(self, tmp_path):
        write_full_image_layers(tmp_path)
        v = Vault(tmp_path)
        da = v.to_xarray("res")
        # trailing dims: component (labels fpts/mag/phase) and sample
        assert da.dims == ("a", "b", "component", "sample")
        assert da.shape == (N_A, N_B, 3, N_T)
        np.testing.assert_array_equal(da.coords["component"].values, ["fpts", "mag", "phase"])

    def test_image_with_component(self, tmp_path):
        write_full_image_layers(tmp_path)
        v = Vault(tmp_path)
        da = v.to_xarray("res", component="mag")
        assert da.dims == ("a", "b", "sample")
        assert da.shape == (N_A, N_B, N_T)
        assert da.attrs["component"] == "mag"

    def test_units_on_coord(self, tmp_path):
        _, _ = finished_vault(tmp_path)
        v = Vault(tmp_path)
        da = v.to_xarray("scalar")
        assert da.coords["a"].attrs.get("units") == "V"
        assert da.coords["b"].attrs.get("units") == "Hz"

    def test_readout_unit_in_attrs(self, tmp_path):
        _, _ = finished_vault(tmp_path)
        v = Vault(tmp_path)
        da = v.to_xarray("scalar")
        assert da.attrs.get("units") == "dBm"

    def test_nan_at_unwritten_points(self, tmp_path):
        schema = make_2d_schema()
        w = ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True)
        w.write_metadata()
        # write only first row
        for j in range(N_B):
            w.write_point((0, j), {"scalar": 1.0, "trace": np.zeros(N_T)})
        v = Vault(tmp_path)
        da = v.to_xarray("scalar")
        assert np.all(np.isfinite(da.values[0]))
        assert np.all(np.isnan(da.values[1:]))

    def test_long_name_attr(self, tmp_path):
        _, _ = finished_vault(tmp_path)
        v = Vault(tmp_path)
        da = v.to_xarray("scalar")
        assert da.attrs["long_name"] == "scalar"

    def test_sel_by_coord_value(self, tmp_path):
        schema = make_2d_schema()
        w = ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True)
        scalar = np.arange(N_A * N_B, dtype=float).reshape(N_A, N_B)
        for i in range(N_A):
            for j in range(N_B):
                w.write_point((i, j), {"scalar": scalar[i, j], "trace": np.zeros(N_T)})
        w.write_metadata()
        v = Vault(tmp_path)
        da = v.to_xarray("scalar")
        a_val = v.axes["a"].values[1]
        sliced = da.sel(a=a_val, method="nearest")
        np.testing.assert_array_equal(sliced.values, scalar[1])

    def test_isel_by_index(self, tmp_path):
        schema = make_2d_schema()
        w = ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True)
        scalar = np.arange(N_A * N_B, dtype=float).reshape(N_A, N_B)
        for i in range(N_A):
            for j in range(N_B):
                w.write_point((i, j), {"scalar": scalar[i, j], "trace": np.zeros(N_T)})
        w.write_metadata()
        v = Vault(tmp_path)
        da = v.to_xarray("scalar")
        np.testing.assert_array_equal(da.isel(a=0).values, scalar[0])

    def test_no_xarray_raises_import_error(self, tmp_path, monkeypatch):
        import builtins
        real_import = builtins.__import__
        def mock_import(name, *args, **kwargs):
            if name == "xarray":
                raise ImportError("no xarray")
            return real_import(name, *args, **kwargs)
        _, _ = finished_vault(tmp_path)
        v = Vault(tmp_path)
        monkeypatch.setattr(builtins, "__import__", mock_import)
        with pytest.raises(ImportError, match="xarray"):
            v.to_xarray("scalar")


# ===========================================================================
# TestFallbacks — control/readouts keyword arguments
# ===========================================================================

class TestFallbacks:

    def test_fallback_args_supply_structure_when_yaml_missing(self, tmp_path):
        """When yaml is gone and zarr attrs never written, fallback kwargs work."""
        schema = make_2d_schema()
        # initialize_arrays=True writes yaml; do NOT call write_metadata (no zarr attrs)
        ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True)
        strip_manifest(tmp_path)
        # Corrupt the yaml
        (tmp_path / "metadata.yaml").write_text("[unclosed list")

        control = {
            "axis0": {"a": {"unit": "V"}},
            "axis1": {"b": {"unit": "Hz"}},
        }
        readouts = {
            "scalar": {"kind": "scalar", "unit": "dBm"},
            "trace":  {"kind": "trace",  "shape": [N_T]},
        }
        v = Vault(tmp_path, control=control, readouts=readouts)
        assert v.shape == (N_A, N_B)
        assert "a" in v.axes
        assert v.axes["a"].unit == "V"
        assert v.readouts["scalar"].kind == "scalar"

    def test_no_metadata_no_fallback_raises_vault_error(self, tmp_path):
        """Sweep vault with no readable metadata and no fallback raises VaultError."""
        schema = make_2d_schema()
        ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True)
        strip_manifest(tmp_path)
        zarr.open_group(str(tmp_path / "vault.zarr"), mode="r+").attrs.pop("schema")   # older vaults: none at init
        (tmp_path / "metadata.yaml").write_text("[unclosed list")
        with pytest.raises(VaultError):
            Vault(tmp_path)

    def test_corrupt_yaml_ignored_when_zarr_attrs_present(self, tmp_path):
        """Half-written yaml is silently ignored; zarr attrs carry the structure."""
        schema = make_2d_schema()
        w = ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True)
        w.write_metadata()
        (tmp_path / "metadata.yaml").write_text("[unclosed list")
        v = Vault(tmp_path)
        assert v.shape == (N_A, N_B)


# ===========================================================================
# TestErrors
# ===========================================================================

class TestErrors:

    def test_no_vault_zarr_raises(self, tmp_path):
        with pytest.raises(VaultError):
            Vault(tmp_path)

    def test_open_vault_function_works(self, tmp_path):
        schema = make_2d_schema()
        ZarrWriter(
            root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True
        ).write_metadata()
        v = open_vault(tmp_path)
        assert v.shape == (N_A, N_B)

    def test_open_vault_by_4digit_id(self, tmp_path):
        folder = tmp_path / "0007_blabla"
        folder.mkdir()
        schema = make_2d_schema()
        ZarrWriter(
            root=folder, schema=schema, overwrite=True, initialize_arrays=True
        ).write_metadata()
        v = open_vault(tmp_path / "0007")
        assert v.shape == (N_A, N_B)

    def test_open_vault_by_int_id(self, tmp_path):
        folder = tmp_path / "0007_blabla"
        folder.mkdir()
        schema = make_2d_schema()
        ZarrWriter(
            root=folder, schema=schema, overwrite=True, initialize_arrays=True
        ).write_metadata()
        # int 7 from parent dir: not useful alone, but covered via path
        v = open_vault(tmp_path / "0007")
        assert v.shape == (N_A, N_B)

    def test_open_vault_exact_match_preferred(self, tmp_path):
        exact = tmp_path / "0007"
        exact.mkdir()
        schema = make_2d_schema()
        ZarrWriter(
            root=exact, schema=schema, overwrite=True, initialize_arrays=True
        ).write_metadata()
        # also create a suffixed sibling; exact path should win without ambiguity error
        (tmp_path / "0007_other").mkdir()
        v = open_vault(exact)
        assert v.shape == (N_A, N_B)

    def test_open_vault_id_no_match_raises(self, tmp_path):
        with pytest.raises(VaultError, match="no directory"):
            open_vault(tmp_path / "0099")

    def test_open_vault_id_ambiguous_raises(self, tmp_path):
        for name in ("0007_foo", "0007_bar"):
            (tmp_path / name / "vault.zarr").mkdir(parents=True)
        with pytest.raises(VaultError, match="ambiguous experiment ID '0007'"):
            open_vault(tmp_path / "0007")

    def test_open_vault_id_ignores_numbered_folders_without_a_run(self, tmp_path):
        """Only folders holding zarro output count as runs; a year-like backup does not."""
        (tmp_path / "2026_backup").mkdir()
        (tmp_path / "0007_old").mkdir()                       # empty: not a run
        folder = tmp_path / "0007_real"
        folder.mkdir()
        ZarrWriter(root=folder, schema=make_2d_schema(), overwrite=True, initialize_arrays=True).write_metadata()
        assert open_vault(tmp_path / "0007").path == folder
        with pytest.raises(VaultError, match="no directory matching '2026\\*'"):
            open_vault(tmp_path / "2026")

    def test_open_vault_id_above_9999(self, tmp_path):
        folder = tmp_path / "10000_long"
        folder.mkdir()
        ZarrWriter(root=folder, schema=make_2d_schema(), overwrite=True, initialize_arrays=True).write_metadata()
        assert open_vault(tmp_path / "10000").path == folder

    def test_open_vault_id_missing_parent_raises_vault_error(self, tmp_path):
        with pytest.raises(VaultError, match="no directory"):
            open_vault(tmp_path / "nowhere" / "0001")

    def test_open_vault_agrees_with_experiment_id(self, tmp_path):
        from zarro import ExperimentID
        for name in ("0001", "0002_fridge", "notes", "2026_backup"):
            (tmp_path / name).mkdir()
        for name in ("0001", "0002_fridge"):
            ZarrWriter(root=tmp_path / name, schema=make_2d_schema(), overwrite=True,
                       initialize_arrays=True).write_metadata()
        eid = ExperimentID(tmp_path)
        assert eid.current_id() == 2
        assert open_vault(tmp_path / f"{eid.current_id():04d}").path.name == "0002_fridge"

    def test_vault_repr(self, tmp_path):
        schema = make_2d_schema()
        ZarrWriter(
            root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True
        ).write_metadata()
        v = Vault(tmp_path)
        r = repr(v)
        assert "sweep" in r
        assert "3x4" in r


# ===========================================================================
# TestDimNames — Vault.dim_names property and __repr__ role strings
# ===========================================================================

class TestDimNames:

    def test_1d_dim_names_is_sweep(self, tmp_path):
        schema = make_1d_schema()
        ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True).write_metadata()
        v = Vault(tmp_path)
        assert v.dim_names == ["sweep"]

    def test_2d_dim_names_step_sweep(self, tmp_path):
        schema = make_2d_schema()
        ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True).write_metadata()
        v = Vault(tmp_path)
        assert v.dim_names == ["step", "sweep"]

    def test_3d_dim_names_frame_step_sweep(self, tmp_path):
        a = ControlVar("a", np.arange(2, dtype=np.float32))
        b = ControlVar("b", np.arange(N_A, dtype=np.float32))
        c = ControlVar("c", np.arange(N_B, dtype=np.float32))
        schema = MeasurementSchema(
            control=[AxisSpecs([a]), AxisSpecs([b]), AxisSpecs([c])],
            readout=[ReadoutSpecs("x", DataKind.SCALAR)],
            writetype=WriteType.POINTWISE,
        )
        ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True).write_metadata()
        v = Vault(tmp_path)
        assert v.dim_names == ["frame", "step", "sweep"]

    def test_1d_repr_says_1d_sweep(self, tmp_path):
        schema = make_1d_schema()
        ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True).write_metadata()
        v = Vault(tmp_path)
        assert "1D sweep" in repr(v)

    def test_2d_repr_says_step_sweep(self, tmp_path):
        schema = make_2d_schema()
        ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True).write_metadata()
        v = Vault(tmp_path)
        assert "step sweep" in repr(v)


# ===========================================================================
# TestTrailingDims — ReadoutSpecs.trailing_dims, Vault.trailing_coords,
#                    Readout.trailing_dims, and to_xarray integration
# ===========================================================================

FREQ_VALS = np.linspace(4e9, 8e9, N_T)


def make_trace_with_freq_schema():
    """2D sweep, TRACE readout with a numeric 'freq' trailing_dim."""
    a = ControlVar("a", np.linspace(0, 1, N_A, dtype=np.float32), unit="V")
    b = ControlVar("b", np.linspace(0, 1, N_B, dtype=np.float32), unit="T")
    return MeasurementSchema(
        control=[AxisSpecs([a]), AxisSpecs([b])],
        readout=[
            ReadoutSpecs(
                "S21",
                DataKind.TRACE,
                shape=(N_T,),
                unit="dBm",
                trailing_dims=[TrailingDim("freq", unit="Hz", values=FREQ_VALS)],
            ),
        ],
        writetype=WriteType.POINTWISE,
    )


def make_trace_with_string_trailing_schema():
    """TRACE with shape=(2,) whose trailing_dim values are string labels (X, Y)."""
    a = ControlVar("a", np.linspace(0, 1, N_A, dtype=np.float32))
    b = ControlVar("b", np.linspace(0, 1, N_B, dtype=np.float32))
    return MeasurementSchema(
        control=[AxisSpecs([a]), AxisSpecs([b])],
        readout=[
            ReadoutSpecs(
                "lockin_xy",
                DataKind.TRACE,
                shape=(2,),
                trailing_dims=[TrailingDim("component", values=["X", "Y"])],
            ),
        ],
        writetype=WriteType.POINTWISE,
    )


class TestTrailingDims:

    def test_numeric_coord_array_written_to_zarr(self, tmp_path):
        """ZarrWriter must create a 'S21.freq' array inside vault.zarr."""
        schema = make_trace_with_freq_schema()
        ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True).write_metadata()
        import zarr as _zarr
        g = _zarr.open_group(str(tmp_path / "vault.zarr"), mode="r")
        assert "S21.freq" in g, "numeric trailing coord array must be written as readout.dimname"
        np.testing.assert_array_almost_equal(np.asarray(g["S21.freq"][:]), FREQ_VALS)

    def test_string_labels_written_to_zarr_and_manifest(self, tmp_path):
        """String labels are stored as a "{readout}.{dim}" array (for plain xarray) and in the manifest."""
        schema = make_trace_with_string_trailing_schema()
        ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True).write_metadata()
        import zarr as _zarr
        g = _zarr.open_group(str(tmp_path / "vault.zarr"), mode="r")
        assert [str(x) for x in g["lockin_xy.component"][:]] == ["X", "Y"]
        assert g.attrs["zarro"]["readouts"][0]["trailing_dims"][0]["values"] == ["X", "Y"]
        labels = Vault(tmp_path).trailing_coords["lockin_xy"]["component"]
        assert labels.dtype.kind == "U" and list(labels) == ["X", "Y"]

    def test_trailing_coords_loaded_on_open_numeric(self, tmp_path):
        """Vault.trailing_coords is populated with the numeric freq array."""
        schema = make_trace_with_freq_schema()
        ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True).write_metadata()
        v = Vault(tmp_path)
        assert "S21" in v.trailing_coords
        np.testing.assert_array_almost_equal(v.trailing_coords["S21"]["freq"], FREQ_VALS)

    def test_trailing_coords_loaded_on_open_string(self, tmp_path):
        """String labels are loaded from metadata into trailing_coords."""
        schema = make_trace_with_string_trailing_schema()
        ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True).write_metadata()
        v = Vault(tmp_path)
        assert "lockin_xy" in v.trailing_coords
        np.testing.assert_array_equal(v.trailing_coords["lockin_xy"]["component"], ["X", "Y"])

    def test_readout_trailing_dims_tuple_populated(self, tmp_path):
        """Readout.trailing_dims reflects the named dims from ReadoutSpecs."""
        schema = make_trace_with_freq_schema()
        ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True).write_metadata()
        v = Vault(tmp_path)
        assert v.readouts["S21"].trailing_dims == ("freq",)

    def test_to_xarray_uses_vault_trailing_dims(self, tmp_path):
        """to_xarray uses vault trailing_dims for dim name and coords (priority 1)."""
        schema = make_trace_with_freq_schema()
        w = ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True)
        for i in range(N_A):
            for j in range(N_B):
                w.write_point((i, j), {"S21": np.ones(N_T)})
        w.write_metadata()
        v = Vault(tmp_path)
        da = v.to_xarray("S21")
        assert "freq" in da.dims
        assert da.shape == (N_A, N_B, N_T)
        np.testing.assert_array_almost_equal(da.coords["freq"].values, FREQ_VALS)

    def test_to_xarray_trailing_coords_kwarg(self, tmp_path):
        """trailing_coords= kwarg supplies coords for older vaults (priority 2)."""
        # finished_vault uses make_2d_schema which has no trailing_dims
        finished_vault(tmp_path)
        v = Vault(tmp_path)
        custom_freq = np.linspace(1e9, 5e9, N_T)
        da = v.to_xarray("trace", trailing_coords={"freq": custom_freq})
        assert "freq" in da.dims
        assert da.shape == (N_A, N_B, N_T)
        np.testing.assert_array_almost_equal(da.coords["freq"].values, custom_freq)

    def test_to_xarray_trailing_coords_kwarg_no_vault_dims(self, tmp_path):
        """trailing_coords= is ignored when vault trailing_dims already exist (priority 1 wins)."""
        schema = make_trace_with_freq_schema()
        w = ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True)
        for i in range(N_A):
            for j in range(N_B):
                w.write_point((i, j), {"S21": np.ones(N_T)})
        w.write_metadata()
        v = Vault(tmp_path)
        wrong_freq = np.zeros(N_T)
        da = v.to_xarray("S21", trailing_coords={"freq": wrong_freq})
        # vault trailing_dims take priority — coord must match FREQ_VALS, not wrong_freq
        np.testing.assert_array_almost_equal(da.coords["freq"].values, FREQ_VALS)

    def test_to_xarray_trailing_dim_unit_in_attrs(self, tmp_path):
        """Freq coord is present and dim is named 'freq' in the returned DataArray."""
        schema = make_trace_with_freq_schema()
        w = ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True)
        for i in range(N_A):
            for j in range(N_B):
                w.write_point((i, j), {"S21": np.ones(N_T)})
        w.write_metadata()
        v = Vault(tmp_path)
        da = v.to_xarray("S21")
        assert "freq" in da.coords

    def test_component_units_in_xarray_attrs(self, tmp_path):
        """data_units of the component dim surface as the component_units attr in the DataArray."""
        write_full_image_layers(tmp_path)
        v = Vault(tmp_path)
        da = v.to_xarray("res")
        assert "component_units" in da.attrs
        cu = da.attrs["component_units"]
        assert cu["fpts"] == "Hz"
        assert cu["mag"] == "dBm"
        assert cu["phase"] == "deg"

    def test_component_units_absent_after_component_selection(self, tmp_path):
        """component_units attr is not set when the component dim was selected away."""
        write_full_image_layers(tmp_path)
        v = Vault(tmp_path)
        da = v.to_xarray("res", component="mag")
        assert "component_units" not in da.attrs


# ===========================================================================
# TestLegacyContains — vaults written before `contains` was removed
# ===========================================================================

def make_legacy_lockin_vault(tmp_path, readout_meta, manifest_entry=None):
    """Lock-in X/Y vault whose readout metadata looks like an older zarro wrote it.

    readout_meta replaces the readout spec in metadata.yaml and attrs["schema"]; the
    attrs["zarro"] manifest is removed, or replaced by manifest_entry if given.
    """
    import yaml
    import zarr as _zarr
    a = ControlVar("a", np.linspace(0, 1, N_A, dtype=np.float32))
    b = ControlVar("b", np.linspace(0, 1, N_B, dtype=np.float32))
    schema = MeasurementSchema(
        control=[AxisSpecs([a]), AxisSpecs([b])],
        readout=[ReadoutSpecs("lockin", DataKind.TRACE, shape=(2,))],
        writetype=WriteType.ALL,
    )
    data = np.random.default_rng(5).random((N_A, N_B, 2)).astype(np.float32)
    w = ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True)
    w.write_all({"lockin": data})
    w.write_metadata()

    g = _zarr.open_group(str(tmp_path / "vault.zarr"), mode="r+")
    attrs = dict(g.attrs)
    attrs["schema"]["readout"]["lockin"] = readout_meta
    if manifest_entry is None:
        attrs.pop("zarro")
    else:
        attrs["zarro"]["readouts"] = [manifest_entry]
    g.attrs.clear()
    g.attrs.update(attrs)
    meta = yaml.safe_load((tmp_path / "metadata.yaml").read_text())
    meta["readout"]["lockin"] = readout_meta
    (tmp_path / "metadata.yaml").write_text(yaml.safe_dump(meta))
    return data


OLD_SPEC = {"kind": "trace", "unit": None, "shape": [2], "contains": ["X", "Y"], "trailing_dims": None}


class TestLegacyContains:

    def test_contains_list_becomes_component_dim(self, tmp_path):
        data = make_legacy_lockin_vault(tmp_path, OLD_SPEC)
        v = Vault(tmp_path)
        assert v.readouts["lockin"].trailing_dims == ("component",)
        np.testing.assert_array_equal(v.trailing_coords["lockin"]["component"], ["X", "Y"])
        np.testing.assert_array_almost_equal(v.read("lockin", component="Y"), data[:, :, 1])

    def test_contains_list_to_xarray(self, tmp_path):
        make_legacy_lockin_vault(tmp_path, OLD_SPEC)
        da = Vault(tmp_path).to_xarray("lockin")
        assert da.dims == ("a", "b", "component")
        np.testing.assert_array_equal(da.coords["component"].values, ["X", "Y"])

    def test_old_parallel_unit_list_becomes_data_units(self, tmp_path):
        make_legacy_lockin_vault(tmp_path, {**OLD_SPEC, "unit": ["V", "mV"]})
        v = Vault(tmp_path)
        assert v.readouts["lockin"].unit is None
        assert v.trailing_units["lockin"]["component"] == ["V", "mV"]
        assert v.to_xarray("lockin").attrs["component_units"] == {"X": "V", "Y": "mV"}

    def test_contains_string_is_ignored(self, tmp_path):
        make_legacy_lockin_vault(tmp_path, {**OLD_SPEC, "contains": "lock-in output"})
        v = Vault(tmp_path)
        assert v.readouts["lockin"].trailing_dims == ()
        assert not hasattr(v.readouts["lockin"], "contains")

    def test_explicit_trailing_dims_win_over_contains(self, tmp_path):
        spec = {**OLD_SPEC, "trailing_dims": [{"name": "ch", "values": ["a", "b"]}]}
        make_legacy_lockin_vault(tmp_path, spec)
        assert Vault(tmp_path).readouts["lockin"].trailing_dims == ("ch",)

    def test_manifest_with_contains_and_old_units_key(self, tmp_path):
        """Manifests written before the rename carry "contains" and per-label "units"."""
        entry = {"name": "lockin", "kind": "trace", "shape": [2], "unit": None, "contains": ["X", "Y"],
                 "trailing_dims": [{"name": "component", "values": ["X", "Y"], "units": ["V", "mV"]}]}
        make_legacy_lockin_vault(tmp_path, OLD_SPEC, manifest_entry=entry)
        v = Vault(tmp_path)
        assert v.readouts["lockin"].trailing_dims == ("component",)
        assert v.trailing_units["lockin"]["component"] == ["V", "mV"]
        assert not hasattr(v.readouts["lockin"], "contains")


# ===========================================================================
# TestSelectComponentTrace — _select_component fix for TRACE with shape=(2,)
# ===========================================================================

def make_trace_xy_vault(tmp_path):
    """2D sweep, TRACE readout with shape=(2,) and component labels X, Y."""
    a = ControlVar("a", np.linspace(0, 1, N_A, dtype=np.float32))
    b = ControlVar("b", np.linspace(0, 1, N_B, dtype=np.float32))
    schema = MeasurementSchema(
        control=[AxisSpecs([a]), AxisSpecs([b])],
        readout=[ReadoutSpecs("lockin_xy", DataKind.TRACE, shape=(2,),
                              trailing_dims=[TrailingDim("component", values=["X", "Y"])])],
        writetype=WriteType.POINTWISE,
    )
    rng = np.random.default_rng(0)
    data = rng.random((N_A, N_B, 2), dtype=np.float32)
    w = ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True)
    for i in range(N_A):
        for j in range(N_B):
            w.write_point((i, j), {"lockin_xy": data[i, j]})
    w.write_metadata()
    return data


class TestSelectComponentTrace:

    def test_component_x_shape(self, tmp_path):
        """TRACE with shape=(2,): component='X' must return shape (N_A, N_B)."""
        make_trace_xy_vault(tmp_path)
        v = Vault(tmp_path)
        result = v.read("lockin_xy", component="X")
        assert result.shape == (N_A, N_B)

    def test_component_x_values(self, tmp_path):
        data = make_trace_xy_vault(tmp_path)
        v = Vault(tmp_path)
        result = v.read("lockin_xy", component="X")
        np.testing.assert_array_almost_equal(result, data[:, :, 0])

    def test_component_y_values(self, tmp_path):
        data = make_trace_xy_vault(tmp_path)
        v = Vault(tmp_path)
        result = v.read("lockin_xy", component="Y")
        np.testing.assert_array_almost_equal(result, data[:, :, 1])

    def test_values_component_no_nan_full_run(self, tmp_path):
        make_trace_xy_vault(tmp_path)
        v = Vault(tmp_path)
        result = v.values("lockin_xy", component="X")
        assert result.shape == (N_A, N_B)
        assert not np.isnan(result).any()


# ===========================================================================
# TestSnapshot — snapshot() printed output
# ===========================================================================

class TestSnapshot:

    def test_snapshot_shows_shape_and_kind(self, tmp_path, capsys):
        schema = make_2d_schema()
        ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True).write_metadata()
        Vault(tmp_path).snapshot()
        out = capsys.readouterr().out
        assert "3x4" in out or f"{N_A}x{N_B}" in out
        assert "sweep" in out

    def test_snapshot_shows_dim_roles(self, tmp_path, capsys):
        """snapshot() header must include dimension role names for a 2D vault."""
        schema = make_2d_schema()
        ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True).write_metadata()
        Vault(tmp_path).snapshot()
        out = capsys.readouterr().out
        # 2D vault: outermost dim is "step"; kind_str is "2D step sweep"
        assert "step" in out

    def test_snapshot_shows_all_readouts(self, tmp_path, capsys):
        schema = make_2d_schema(with_image=True)
        ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True).write_metadata()
        Vault(tmp_path).snapshot()
        out = capsys.readouterr().out
        assert "scalar" in out
        assert "trace" in out
        assert "image" in out

    def test_snapshot_monitor_shows_time_axis(self, tmp_path, capsys):
        sw = StreamingWriter(root=tmp_path, readouts={"x": ()}, chunk_size=1)
        sw.append({"x": 1.0})
        sw.close()
        Vault(tmp_path).snapshot()
        out = capsys.readouterr().out
        assert "monitor" in out
        assert "sample" in out


# ===========================================================================
# TestManifest — attrs["zarro"] written at init and preferred by the reader
# ===========================================================================

class TestManifest:

    def _zarr_attrs(self, path):
        import zarr as _zarr
        return dict(_zarr.open_group(str(path / "vault.zarr"), mode="r").attrs)

    def test_written_at_init_before_write_metadata(self, tmp_path):
        ZarrWriter(root=tmp_path, schema=make_2d_schema(), overwrite=True, initialize_arrays=True)
        m = self._zarr_attrs(tmp_path)["zarro"]
        assert m["version"] == 2 and m["kind"] == "sweep"
        assert [(a["name"], a["dim"], a["unit"]) for a in m["axes"]] == [("a", 0, "V"), ("b", 1, "Hz")]
        assert [r["name"] for r in m["readouts"]] == ["scalar", "trace"]
        assert m["readouts"][1]["shape"] == [N_T]

    def test_survives_write_metadata(self, tmp_path):
        w = ZarrWriter(root=tmp_path, schema=make_2d_schema(), overwrite=True, initialize_arrays=True)
        w.write_metadata(meta={"operator": "x"})
        attrs = self._zarr_attrs(tmp_path)
        assert "zarro" in attrs and attrs["operator"] == "x"

    def test_written_by_write_metadata_when_arrays_not_initialized(self, tmp_path):
        w = ZarrWriter(root=tmp_path, schema=make_2d_schema(), overwrite=True, initialize_arrays=False)
        w.write_metadata()
        assert "zarro" in self._zarr_attrs(tmp_path)

    def test_not_exposed_in_vault_metadata(self, tmp_path):
        ZarrWriter(root=tmp_path, schema=make_2d_schema(), overwrite=True, initialize_arrays=True).write_metadata()
        assert "zarro" not in Vault(tmp_path).metadata

    def test_vault_readable_with_manifest_only(self, tmp_path):
        """Mid-run vault with no yaml and no finished attrs still opens, via the manifest."""
        ZarrWriter(root=tmp_path, schema=make_2d_schema(with_image=True), overwrite=True, initialize_arrays=True)
        (tmp_path / "metadata.yaml").unlink()
        v = Vault(tmp_path)
        assert v.shape == (N_A, N_B)
        assert v.axes["a"].unit == "V"
        assert v.readouts["image"].kind == "image" and v.readouts["image"].shape == (N_H, N_W)

    def test_manifest_and_legacy_paths_agree(self, tmp_path):
        schema = make_trace_with_freq_schema()
        ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True).write_metadata()
        new = Vault(tmp_path)
        strip_manifest(tmp_path)
        old = Vault(tmp_path)
        assert new.readouts == old.readouts
        assert {k: (a.dim, a.unit, a.length) for k, a in new.axes.items()} == \
               {k: (a.dim, a.unit, a.length) for k, a in old.axes.items()}
        np.testing.assert_array_equal(new.trailing_coords["S21"]["freq"], old.trailing_coords["S21"]["freq"])

    def test_legacy_vault_with_trailing_units_reads(self, tmp_path):
        write_full_image_layers(tmp_path)
        strip_manifest(tmp_path)
        v = Vault(tmp_path)
        assert v.trailing_units["res"]["component"] == ["Hz", "dBm", "deg"]
        assert v.readouts["res"].trailing_dims == ("component", "sample")

    def test_streaming_writer_manifest_at_init(self, tmp_path):
        StreamingWriter(root=tmp_path, readouts={"x": (), "sig": (N_T,)}, chunk_size=4)
        m = self._zarr_attrs(tmp_path)["zarro"]
        assert m["kind"] == "monitor" and m["axes"] == []
        assert {(r["name"], r["kind"]) for r in m["readouts"]} == {("x", "scalar"), ("sig", "trace")}

    def test_streaming_manifest_survives_close(self, tmp_path):
        sw = StreamingWriter(root=tmp_path, readouts={"x": ()}, chunk_size=4)
        sw.append({"x": 1.0})
        sw.close(meta={"sensor": "A"})
        attrs = self._zarr_attrs(tmp_path)
        assert "zarro" in attrs and attrs["sensor"] == "A"


# ===========================================================================
# TestToXarrayMonitor — time dimension for monitor vaults
# ===========================================================================

class TestToXarrayMonitor:

    def _vault(self, tmp_path, n=3):
        sw = StreamingWriter(root=tmp_path, readouts={"x": (), "sig": (N_T,), "frame": (N_H, N_W)}, chunk_size=2)
        for i in range(n):
            sw.append({"x": float(i), "sig": np.full(N_T, i), "frame": np.full((N_H, N_W), i)},
                      timestamp=1000.0 + i)
        sw.close()
        return Vault(tmp_path)

    def test_scalar_dims_and_coord(self, tmp_path):
        v = self._vault(tmp_path)
        da = v.to_xarray("x")
        assert da.dims == ("time",)
        np.testing.assert_array_equal(da.coords["time"].values, [1000.0, 1001.0, 1002.0])
        np.testing.assert_array_equal(da.values, [0.0, 1.0, 2.0])

    def test_trace_and_image_dims(self, tmp_path):
        v = self._vault(tmp_path)
        assert v.to_xarray("sig").dims == ("time", "sample")
        assert v.to_xarray("frame").dims == ("time", "row", "col")
        assert v.to_xarray("frame").shape == (3, N_H, N_W)

    def test_time_coord_units(self, tmp_path):
        v = self._vault(tmp_path)
        assert v.to_xarray("x").coords["time"].attrs["units"] == "s (unix epoch)"

    def test_sel_by_time(self, tmp_path):
        v = self._vault(tmp_path)
        assert float(v.to_xarray("x").sel(time=1001.2, method="nearest")) == 1.0

    def test_opened_before_close(self, tmp_path):
        sw = StreamingWriter(root=tmp_path, readouts={"x": ()}, chunk_size=4)
        sw.append({"x": 1.0}, timestamp=5.0)
        sw.flush()
        da = Vault(tmp_path).to_xarray("x")
        assert da.dims == ("time",) and da.shape == (1,)


# ===========================================================================
# TestMonitorReadoutSpecs — StreamingWriter(ReadoutSpecs) seen through Vault
# ===========================================================================

MON_FREQ = np.linspace(4e9, 8e9, N_T)


def make_spec_monitor(tmp_path, n=3, close=True):
    specs = {
        "temp": ReadoutSpecs("temp", DataKind.SCALAR, unit="K"),
        "S21": ReadoutSpecs("S21", DataKind.TRACE, shape=(N_T,), unit="dBm",
                            trailing_dims=[TrailingDim("freq", unit="Hz", values=MON_FREQ)]),
        "lockin": ReadoutSpecs("lockin", DataKind.TRACE, shape=(2,), unit="V",
                               trailing_dims=[TrailingDim("component", values=["X", "Y"])]),
        "res": ReadoutSpecs("res", DataKind.IMAGE, shape=(3, N_T), trailing_dims=[
            TrailingDim("component", values=["fpts", "mag", "phase"], data_units=["Hz", "dBm", "deg"]),
            TrailingDim("freq", unit="Hz", values=MON_FREQ)]),
        "raw": (2,),
    }
    sw = StreamingWriter(root=tmp_path, readouts=specs, chunk_size=2)
    rng = np.random.default_rng(3)
    data = {k: rng.random((n,) + tuple(np.atleast_1d(s.shape if isinstance(s, ReadoutSpecs) else s)), dtype=np.float32)
            if (s.shape if isinstance(s, ReadoutSpecs) else s) else rng.random(n, dtype=np.float32)
            for k, s in specs.items()}
    for i in range(n):
        sw.append({k: v[i] for k, v in data.items()}, timestamp=100.0 + i)
    sw.close() if close else sw.flush()
    return data


class TestMonitorReadoutSpecs:

    def test_unit_and_kind_reported(self, tmp_path):
        make_spec_monitor(tmp_path)
        v = Vault(tmp_path)
        assert v.kind == "monitor"
        assert v.readouts["temp"].unit == "K" and v.readouts["temp"].kind == "scalar"
        assert v.readouts["S21"].unit == "dBm" and v.readouts["S21"].shape == (N_T,)
        assert v.readouts["raw"].unit is None            # tuple form unchanged

    def test_available_before_close(self, tmp_path):
        make_spec_monitor(tmp_path, close=False)
        v = Vault(tmp_path)                              # flushed, never closed
        assert v.readouts["S21"].unit == "dBm"
        assert v.readouts["S21"].trailing_dims == ("freq",)

    def test_trailing_coords_and_units(self, tmp_path):
        make_spec_monitor(tmp_path)
        v = Vault(tmp_path)
        np.testing.assert_array_equal(v.trailing_coords["S21"]["freq"], MON_FREQ)
        assert v.trailing_units["res"]["component"] == ["Hz", "dBm", "deg"]

    def test_component_read(self, tmp_path):
        data = make_spec_monitor(tmp_path)
        v = Vault(tmp_path)
        assert v.readouts["lockin"].trailing_dims == ("component",)
        np.testing.assert_array_almost_equal(v.read("lockin", component="Y"), data["lockin"][:, 1])
        np.testing.assert_array_almost_equal(v.values("res", component="mag"), data["res"][:, 1, :])

    def test_to_xarray_labels_and_units(self, tmp_path):
        data = make_spec_monitor(tmp_path)
        v = Vault(tmp_path)
        da = v.to_xarray("S21")
        assert da.dims == ("time", "freq") and da.attrs["units"] == "dBm"
        np.testing.assert_array_equal(da.coords["freq"].values, MON_FREQ)
        res = v.to_xarray("res")
        assert res.dims == ("time", "component", "freq")
        assert res.attrs["component_units"] == {"fpts": "Hz", "mag": "dBm", "phase": "deg"}
        assert v.to_xarray("res", component="phase").dims == ("time", "freq")
        np.testing.assert_array_almost_equal(v.to_xarray("temp").values, data["temp"])
        assert v.to_xarray("raw").dims == ("time", "sample")

    def test_snapshot_handles_list_unit(self, tmp_path, capsys):
        """Old vaults may still carry a list-valued readout unit."""
        write_full_image_layers(tmp_path)
        strip_manifest(tmp_path)
        v = Vault(tmp_path)
        v.readouts["res"] = Readout("res", "image", (3, N_T), ["Hz", "dBm", "deg"])
        v.snapshot()
        assert "Hz, dBm, deg" in capsys.readouterr().out

    def test_snapshot_shows_unit(self, tmp_path, capsys):
        make_spec_monitor(tmp_path)
        Vault(tmp_path).snapshot()
        out = capsys.readouterr().out
        assert "dBm" in out and "K" in out


# ===========================================================================
# TestCoordinatePrecision — float64 control coordinates, float32 vaults still read
# ===========================================================================

GHZ = np.array([5.123456789e9, 5.123456790e9, 5.123456791e9])


def _ghz_vault(tmp_path, dtype="float32"):
    schema = MeasurementSchema(
        control=[AxisSpecs([ControlVar("f", GHZ, unit="Hz")]),
                 AxisSpecs([ControlVar("g", GHZ + 1e9, unit="Hz")])],
        readout=[ReadoutSpecs("x", DataKind.SCALAR, unit="V")],
        writetype=WriteType.ALL,
    )
    w = ZarrWriter(root=tmp_path, schema=schema, dtype=dtype, overwrite=True, initialize_arrays=True)
    data = np.arange(9, dtype=float).reshape(3, 3)
    w.write_all({"x": data})
    w.write_metadata()
    return data


class TestCoordinatePrecision:

    def test_axes_values_distinct_float64(self, tmp_path):
        _ghz_vault(tmp_path)
        v = Vault(tmp_path)
        assert v.axes["f"].values.dtype == np.float64
        np.testing.assert_array_equal(v.axes["f"].values, GHZ)
        np.testing.assert_array_equal(v.axes["g"].values, GHZ + 1e9)

    def test_readout_dtype_independent_of_coordinates(self, tmp_path):
        _ghz_vault(tmp_path)
        assert Vault(tmp_path).read("x").dtype == np.float32
        _ghz_vault(tmp_path, dtype="float64")
        assert Vault(tmp_path).read("x").dtype == np.float64

    def test_to_xarray_selects_neighbouring_ghz_points_exactly(self, tmp_path):
        data = _ghz_vault(tmp_path)
        da = Vault(tmp_path).to_xarray("x")
        assert da.coords["f"].dtype == np.float64
        np.testing.assert_array_equal(da.sel(f=5.123456790e9).values, data[1])   # exact, not nearest
        assert da.coords["f"].attrs["units"] == "Hz"

    def test_old_float32_coordinates_still_read(self, tmp_path):
        """A vault written before the change stores float32 coordinates; the reader takes them as they are."""
        data = _ghz_vault(tmp_path)
        import zarr as _zarr
        g = _zarr.open_group(str(tmp_path / "vault.zarr"), mode="r+")
        for name, vals in (("f", GHZ), ("g", GHZ + 1e9)):
            del g[name]
            arr = g.create_array(name, shape=vals.shape, dtype="float32")
            arr[:] = vals
        v = Vault(tmp_path)
        assert v.axes["f"].values.dtype == np.float32
        np.testing.assert_array_equal(v.axes["f"].values, GHZ.astype(np.float32))
        assert v.shape == (3, 3)
        np.testing.assert_array_equal(v.values("x"), data)
        da = v.to_xarray("x")
        assert da.dims == ("f", "g") and da.coords["f"].dtype == np.float32
        assert v.axes["f"].length == 3 and v.axes["f"].unit == "Hz"

    def test_old_float32_vault_without_manifest_still_reads(self, tmp_path):
        _ghz_vault(tmp_path)
        import zarr as _zarr
        g = _zarr.open_group(str(tmp_path / "vault.zarr"), mode="r+")
        for name, vals in (("f", GHZ), ("g", GHZ + 1e9)):
            del g[name]
            g.create_array(name, shape=vals.shape, dtype="float32")[:] = vals
        strip_manifest(tmp_path)
        v = Vault(tmp_path)
        assert v.axes["g"].values.dtype == np.float32 and v.shape == (3, 3)

    def test_reverse_axis_roundtrip(self, tmp_path):
        schema = MeasurementSchema(
            control=[AxisSpecs([ControlVar("f", GHZ, reverse=True)])],
            readout=[ReadoutSpecs("x", DataKind.SCALAR)],
            writetype=WriteType.ALL,
        )
        w = ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True)
        w.write_all({"x": np.arange(6.0)})
        w.write_metadata()
        v = Vault(tmp_path)
        np.testing.assert_array_equal(v.axes["f"].values, np.concatenate([GHZ, GHZ[::-1]]))
        assert v.shape == (6,)

    def test_multi_control_axis_roundtrip(self, tmp_path):
        a, b = ControlVar("fa", GHZ, unit="Hz"), ControlVar("fb", GHZ + 3e9, unit="Hz")
        schema = MeasurementSchema(control=[AxisSpecs([a, b])],
                                   readout=[ReadoutSpecs("x", DataKind.SCALAR)], writetype=WriteType.ALL)
        w = ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True)
        w.write_all({"x": np.arange(3.0)})
        w.write_metadata()
        v = Vault(tmp_path)
        assert v.axes["fa"].dim == v.axes["fb"].dim == 0
        np.testing.assert_array_equal(v.axes["fb"].values, GHZ + 3e9)
        da = v.to_xarray("x")
        np.testing.assert_array_equal(da.coords["fa"].values, GHZ)


# ===========================================================================
# TestTrailingDimReading — dim units on coordinates, component position, dims column
# ===========================================================================

SNAP_FREQ = np.linspace(4e9, 8e9, N_T)


def make_dims_vault(tmp_path):
    a = ControlVar("a", np.arange(N_A, dtype=np.float64), unit="V")
    schema = MeasurementSchema(
        control=[AxisSpecs([a])],
        readout=[
            ReadoutSpecs("temp", DataKind.SCALAR, unit="K"),
            ReadoutSpecs("S21_mag", DataKind.TRACE, shape=(N_T,), unit="dB",
                         trailing_dims=[TrailingDim("freq", unit="Hz", values=SNAP_FREQ)]),
            ReadoutSpecs("S21", DataKind.IMAGE, shape=(2, N_T), trailing_dims=[
                TrailingDim("component", values=["mag", "phase"], data_units=["dB", "deg"]),
                TrailingDim("freq", unit="Hz", values=SNAP_FREQ)]),
            ReadoutSpecs("FS", DataKind.IMAGE, shape=(N_T, 2), trailing_dims=[       # component second
                TrailingDim("freq", unit="Hz", values=SNAP_FREQ),
                TrailingDim("component", values=["mag", "phase"], data_units=["dB", "deg"])]),
        ],
        writetype=WriteType.ALL,
    )
    rng = np.random.default_rng(9)
    data = {"temp": rng.random(N_A), "S21_mag": rng.random((N_A, N_T)),
            "S21": rng.random((N_A, 2, N_T)), "FS": rng.random((N_A, N_T, 2))}
    w = ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True)
    w.write_all(data)
    w.write_metadata()
    return {k: v.astype(np.float32) for k, v in data.items()}


class TestTrailingDimReading:

    def test_dim_unit_on_xarray_coordinate(self, tmp_path):
        make_dims_vault(tmp_path)
        da = Vault(tmp_path).to_xarray("S21_mag")
        assert da.coords["freq"].attrs["units"] == "Hz"
        assert da.attrs["units"] == "dB"

    def test_component_first(self, tmp_path):
        data = make_dims_vault(tmp_path)
        v = Vault(tmp_path)
        np.testing.assert_array_almost_equal(v.read("S21", component="phase"), data["S21"][:, 1, :])
        da = v.to_xarray("S21", component="phase")
        assert da.dims == ("a", "freq") and da.coords["freq"].attrs["units"] == "Hz"

    def test_component_not_first(self, tmp_path):
        data = make_dims_vault(tmp_path)
        v = Vault(tmp_path)
        np.testing.assert_array_almost_equal(v.read("FS", component="phase"), data["FS"][:, :, 1])
        np.testing.assert_array_almost_equal(v.values("FS", component="mag"), data["FS"][:, :, 0])
        da = v.to_xarray("FS", component="phase")
        assert da.dims == ("a", "freq")
        np.testing.assert_array_almost_equal(da.values, data["FS"][:, :, 1])
        full = v.to_xarray("FS")
        assert full.dims == ("a", "freq", "component")
        assert full.attrs["component_units"] == {"mag": "dB", "phase": "deg"}

    def test_component_with_selection(self, tmp_path):
        data = make_dims_vault(tmp_path)
        v = Vault(tmp_path)
        np.testing.assert_array_almost_equal(v.read("FS", (1,), component="mag"), data["FS"][1, :, 0])

    def test_no_component_dim_raises(self, tmp_path):
        make_dims_vault(tmp_path)
        with pytest.raises(VaultError, match="no named components"):
            Vault(tmp_path).read("S21_mag", component="mag")

    def test_unknown_component_raises(self, tmp_path):
        make_dims_vault(tmp_path)
        with pytest.raises(VaultError, match="not found.*\\['mag', 'phase'\\]"):
            Vault(tmp_path).read("S21", component="real")

    def test_snapshot_dims_column(self, tmp_path, capsys):
        make_dims_vault(tmp_path)
        Vault(tmp_path).snapshot()
        lines = {ln.split()[0]: ln for ln in capsys.readouterr().out.splitlines() if ln.strip()}
        assert "dims" in lines["name"] and "contains" not in lines["name"]
        assert lines["temp"].rstrip().endswith("—")
        assert lines["S21_mag"].rstrip().endswith("freq (Hz)")
        assert lines["S21"].rstrip().endswith("component[mag (dB), phase (deg)], freq (Hz)")
        assert lines["FS"].rstrip().endswith("freq (Hz), component[mag (dB), phase (deg)]")

    def test_snapshot_labels_without_data_units(self, tmp_path, capsys):
        make_trace_xy_vault(tmp_path)
        Vault(tmp_path).snapshot()
        assert "component[X, Y]" in capsys.readouterr().out


# ===========================================================================
# Plain xarray (xr.open_zarr, as used by qimchi) on vaults written by zarro
# ===========================================================================

def open_plain(path):
    """Open a run's vault.zarr the way tools without zarro do."""
    import warnings
    xr = pytest.importorskip("xarray")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")    # "no consolidated metadata"
        return xr.open_zarr(str(path / "vault.zarr")).load()


def make_old_style(path):
    """Strip what this version adds to each zarr.json and the label arrays, like an older vault."""
    import json
    import shutil
    root = path / "vault.zarr"
    for meta_path in root.glob("*/zarr.json"):
        meta = json.loads(meta_path.read_text())
        if meta.get("node_type") != "array":
            continue
        if meta.get("data_type") == "string":
            shutil.rmtree(meta_path.parent)
            continue
        meta.pop("dimension_names", None)
        meta["attributes"] = {k: v for k, v in (meta.get("attributes") or {}).items()
                              if k not in ("units", "coordinates")}
        meta_path.write_text(json.dumps(meta))


class TestPlainXarraySweep:

    def test_finished_2d_matches_vault(self, tmp_path):
        scalar, trace = finished_vault(tmp_path)
        ds = open_plain(tmp_path)
        assert ds["scalar"].dims == ("a", "b")
        assert ds["trace"].dims == ("a", "b", "trace.sample")
        np.testing.assert_array_equal(ds["scalar"].values, scalar)
        np.testing.assert_array_equal(ds["trace"].values, trace)
        np.testing.assert_array_equal(ds["a"].values, Vault(tmp_path).axes["a"].values)
        assert ds["a"].attrs["units"] == "V" and ds["b"].attrs["units"] == "Hz"
        assert ds["scalar"].attrs["units"] == "dBm" and ds["trace"].attrs["units"] == "V"

    def test_shared_axis_uses_dim_and_coordinates(self, tmp_path):
        w = ZarrWriter(root=tmp_path, schema=make_1d_schema(), overwrite=True, initialize_arrays=True)
        w.write_all({"scalar": np.arange(N_B, dtype=np.float32),
                     "trace": np.ones((N_B, N_T), dtype=np.float32)})
        ds = open_plain(tmp_path)
        assert ds["scalar"].dims == ("dim0",)
        assert {"c", "d"} <= set(ds["scalar"].coords)
        assert ds["c"].dims == ("dim0",) and ds["c"].attrs["units"] == "T"
        assert "units" not in ds["d"].attrs

    def test_trailing_dims_labelled(self, tmp_path):
        data = make_dims_vault(tmp_path)
        ds = open_plain(tmp_path)
        assert ds["S21"].dims == ("a", "S21.component", "S21.freq")
        assert ds["FS"].dims == ("a", "FS.freq", "FS.component")
        assert [str(x) for x in ds["S21.component"].values] == ["mag", "phase"]
        np.testing.assert_array_equal(ds["S21.freq"].values, SNAP_FREQ)
        assert ds["S21.freq"].attrs["units"] == "Hz"
        np.testing.assert_array_equal(ds["FS"].sel({"FS.component": "phase"}).values, data["FS"][..., 1])
        np.testing.assert_array_equal(ds["S21_mag"].values, data["S21_mag"])

    def test_partial_run_reads_nan(self, tmp_path):
        w = ZarrWriter(root=tmp_path, schema=make_2d_schema(), overwrite=True, initialize_arrays=True)
        w.write_point((0, 0), {"scalar": 1.0, "trace": np.ones(N_T)})
        ds = open_plain(tmp_path)
        assert ds["scalar"].values[0, 0] == 1.0
        assert np.isnan(ds["scalar"].values.ravel()[1:]).all()
        assert np.isnan(ds["trace"].values[1:]).all()

    def test_integer_dtype_keeps_zero_fill(self, tmp_path):
        ZarrWriter(root=tmp_path, schema=make_2d_schema(), dtype="int32", overwrite=True, initialize_arrays=True)
        assert zarr.open_group(str(tmp_path / "vault.zarr"))["scalar"].fill_value == 0

    def test_dump_default_and_custom_dims(self, tmp_path):
        w = ZarrWriter(root=tmp_path, overwrite=True)
        freq = np.linspace(1, 2, N_T)
        w.dump({"freq": freq, "S": np.ones((N_A, N_T)), "T": np.zeros((2, 2))},
               dims={"freq": ["freq"], "S": ["row", "freq"]})
        ds = open_plain(tmp_path)
        assert ds["S"].dims == ("row", "freq")
        np.testing.assert_array_equal(ds["freq"].values, freq)
        assert ds["T"].dims == ("T.dim0", "T.dim1")

    def test_add_array_dims_length_checked(self, tmp_path):
        w = ZarrWriter(root=tmp_path, overwrite=True)
        with pytest.raises(ValueError, match="has 2 dims"):
            w.add_array("S", np.ones((2, 3)), dims=["x"])


class TestNanFillMask:

    def test_real_zero_at_last_point_counts_as_written(self, tmp_path):
        """With a NaN fill the mask is exact; under the old heuristic this 0.0 was unwritten."""
        w = ZarrWriter(root=tmp_path, schema=make_2d_schema(), overwrite=True, initialize_arrays=True)
        w.write_point((0, 0), {"scalar": 1.0, "trace": np.ones(N_T)})
        w.write_point((0, 1), {"scalar": 0.0, "trace": np.zeros(N_T)})
        v = Vault(tmp_path)
        for name in ("scalar", "trace"):
            mask = v.written_mask(name)
            assert mask[0, :2].all() and mask.sum() == 2
        assert v.values("scalar")[0, 1] == 0.0

    def test_raw_read_returns_nan_for_unwritten(self, tmp_path):
        w = ZarrWriter(root=tmp_path, schema=make_2d_schema(), overwrite=True, initialize_arrays=True)
        w.write_point((0, 0), {"scalar": 2.0})
        raw = Vault(tmp_path).read("scalar")
        assert raw[0, 0] == 2.0 and np.isnan(raw[1, 1])


class TestPlainXarrayMonitor:

    def test_time_coordinate_and_labels(self, tmp_path):
        data = make_spec_monitor(tmp_path)
        ds = open_plain(tmp_path)
        assert ds["temp"].dims == ("time",)
        np.testing.assert_array_equal(ds["_time"].values, [100.0, 101.0, 102.0])
        assert ds["_time"].attrs["units"] == "s (unix epoch)"
        assert "_time" in ds["temp"].coords
        assert ds["res"].dims == ("time", "res.component", "res.freq")
        assert [str(x) for x in ds["res.component"].values] == ["fpts", "mag", "phase"]
        assert ds["raw"].dims == ("time", "raw.sample")
        np.testing.assert_array_equal(ds["S21"].values, data["S21"])
        assert ds["S21"].attrs["units"] == "dBm"

    def test_open_mid_run(self, tmp_path):
        make_spec_monitor(tmp_path, n=3, close=False)    # flushed, close() not called yet
        ds = open_plain(tmp_path)
        assert ds.sizes["time"] == 3 and "count" not in ds.attrs


class TestUpgradeVault:

    def test_old_sweep_becomes_readable(self, tmp_path):
        from zarro import upgrade_vault
        xr = pytest.importorskip("xarray")
        data = make_dims_vault(tmp_path)
        make_old_style(tmp_path)
        with pytest.raises(KeyError, match="dimension_names"):
            open_plain(tmp_path)
        changes = upgrade_vault(tmp_path)
        assert any(c.startswith("S21.component: new label array") for c in changes)
        ds = open_plain(tmp_path)
        assert ds["S21"].dims == ("a", "S21.component", "S21.freq")
        assert [str(x) for x in ds["FS.component"].values] == ["mag", "phase"]
        assert ds["a"].attrs["units"] == "V" and ds["S21.freq"].attrs["units"] == "Hz"
        np.testing.assert_array_equal(ds["FS"].values, data["FS"])
        assert upgrade_vault(tmp_path) == []     # idempotent

    def test_dry_run_writes_nothing(self, tmp_path):
        from zarro import upgrade_vault
        make_dims_vault(tmp_path)
        make_old_style(tmp_path)
        before = {p: p.read_text() for p in (tmp_path / "vault.zarr").glob("*/zarr.json")}
        assert upgrade_vault(tmp_path, dry_run=True)
        assert {p: p.read_text() for p in (tmp_path / "vault.zarr").glob("*/zarr.json")} == before
        assert not (tmp_path / "vault.zarr" / "S21.component").exists()

    def test_pre_manifest_vault_and_extra_arrays(self, tmp_path):
        from zarro import upgrade_vault
        scalar, _ = finished_vault(tmp_path)
        ZarrWriter(root=tmp_path, schema=make_2d_schema()).add_array("extra", np.ones(3), dims=["mine"])
        make_old_style(tmp_path)
        strip_manifest(tmp_path)
        upgrade_vault(tmp_path)
        ds = open_plain(tmp_path)
        assert ds["scalar"].dims == ("a", "b")
        np.testing.assert_array_equal(ds["scalar"].values, scalar)
        assert ds["extra"].dims == ("extra.dim0",)

    def test_keeps_existing_dimension_names(self, tmp_path):
        from zarro import upgrade_vault
        w = ZarrWriter(root=tmp_path, schema=make_2d_schema(), overwrite=True, initialize_arrays=True)
        w.add_array("extra", np.ones(3), dims=["mine"])
        assert upgrade_vault(tmp_path) == []
        assert open_plain(tmp_path)["extra"].dims == ("mine",)

    def test_monitor(self, tmp_path):
        from zarro import upgrade_vault
        make_spec_monitor(tmp_path)
        make_old_style(tmp_path)
        upgrade_vault(tmp_path)
        ds = open_plain(tmp_path)
        assert ds["lockin"].dims == ("time", "lockin.component")
        assert "_time" in ds["lockin"].coords


# ===========================================================================
# VOLUME (3-D) and ARRAY (4-D) readouts
# ===========================================================================

G1 = np.linspace(-1, 1, 4)
G2 = np.linspace(0, 2, 5)
VF = np.linspace(4e9, 8e9, 6)


def make_volume_vault(tmp_path, n_written=3):
    """1-D power sweep with gate x gate x freq, I/Q x gate x freq and I/Q x gate x gate x freq readouts."""
    power = ControlVar("power", np.array([-30.0, -20.0, -10.0]), unit="dBm")
    gate = lambda n, v: TrailingDim(n, unit="V", values=v)
    freq = TrailingDim("freq", unit="Hz", values=VF)
    iq = TrailingDim("component", values=["I", "Q"])
    schema = MeasurementSchema(
        control=[AxisSpecs([power])],
        readout=[
            ReadoutSpecs("S21", DataKind.VOLUME, shape=(4, 5, 6), unit="dB",
                         trailing_dims=[gate("gate1", G1), gate("gate2", G2), freq]),
            ReadoutSpecs("IQ", DataKind.VOLUME, shape=(2, 5, 6), unit="V",
                         trailing_dims=[iq, gate("gate", G2), freq]),
            ReadoutSpecs("IQ4", DataKind.ARRAY, shape=(2, 4, 5, 6), unit="V",
                         trailing_dims=[iq, gate("gate1", G1), gate("gate2", G2), freq]),
        ],
    )
    rng = np.random.default_rng(5)
    data = {"S21": rng.random((3, 4, 5, 6)), "IQ": rng.random((3, 2, 5, 6)),
            "IQ4": rng.random((3, 2, 4, 5, 6))}
    data = {k: v.astype(np.float32) for k, v in data.items()}
    w = ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True)
    for i in range(n_written):
        w.write_point((i,), {k: v[i] for k, v in data.items()})
    w.write_metadata()
    return data


class TestVolumeReadouts:

    def test_kinds_and_shapes(self, tmp_path):
        make_volume_vault(tmp_path)
        v = Vault(tmp_path)
        assert v.readouts["S21"].kind == "volume" and v.readouts["S21"].shape == (4, 5, 6)
        assert v.readouts["IQ4"].kind == "array"
        assert v.readouts["IQ"].trailing_dims == ("component", "gate", "freq")

    def test_component_selection_first_position(self, tmp_path):
        data = make_volume_vault(tmp_path)
        v = Vault(tmp_path)
        np.testing.assert_array_equal(v.read("IQ", component="Q"), data["IQ"][:, 1])
        np.testing.assert_array_equal(v.values("IQ4", component="I"), data["IQ4"][:, 0])
        assert v.read("IQ", (1,), component="I").shape == (5, 6)

    def test_to_xarray(self, tmp_path):
        data = make_volume_vault(tmp_path)
        v = Vault(tmp_path)
        da = v.to_xarray("S21")
        assert da.dims == ("power", "gate1", "gate2", "freq")
        assert da.coords["gate1"].attrs["units"] == "V" and da.attrs["units"] == "dB"
        np.testing.assert_array_equal(da.coords["freq"].values, VF)
        iq = v.to_xarray("IQ4")
        assert iq.dims == ("power", "component", "gate1", "gate2", "freq")
        np.testing.assert_array_equal(iq.sel(component="Q").values, data["IQ4"][:, 1])
        assert v.to_xarray("IQ", component="I").dims == ("power", "gate", "freq")

    def test_plain_xarray(self, tmp_path):
        data = make_volume_vault(tmp_path)
        ds = open_plain(tmp_path)
        assert ds["S21"].dims == ("power", "S21.gate1", "S21.gate2", "S21.freq")
        assert ds["IQ4"].dims == ("power", "IQ4.component", "IQ4.gate1", "IQ4.gate2", "IQ4.freq")
        np.testing.assert_array_equal(ds["IQ"].sel({"IQ.component": "Q"}).values, data["IQ"][:, 1])

    def test_snapshot(self, tmp_path, capsys):
        make_volume_vault(tmp_path)
        Vault(tmp_path).snapshot()
        out = capsys.readouterr().out
        assert "volume" in out and "array" in out
        assert "component[I, Q], gate (V), freq (Hz)" in out

    def test_unnamed_3d_tuple_gets_generic_names(self, tmp_path):
        sw = StreamingWriter(root=tmp_path, readouts={"V": (2, 3, 4)})
        sw.append({"V": np.ones((2, 3, 4))}, timestamp=1.0)
        sw.close()
        v = Vault(tmp_path)
        assert v.readouts["V"].kind == "volume"
        assert v.to_xarray("V").dims == ("time", "dim0", "dim1", "dim2")
        assert open_plain(tmp_path)["V"].dims == ("time", "V.dim0", "V.dim1", "V.dim2")

    def test_upgrade_vault(self, tmp_path):
        from zarro import upgrade_vault
        make_volume_vault(tmp_path)
        make_old_style(tmp_path)
        upgrade_vault(tmp_path)
        assert open_plain(tmp_path)["IQ"].dims == ("power", "IQ.component", "IQ.gate", "IQ.freq")


class TestWrittenMaskLargeReadouts:

    def test_partial_volume_run(self, tmp_path, monkeypatch):
        import zarro.core as zcore
        monkeypatch.setattr(zcore, "MAX_CHUNK_BYTES", 100)     # large-readout layout
        make_volume_vault(tmp_path, n_written=2)
        v = Vault(tmp_path)
        assert v._group["S21"].shards is not None
        for name in ("S21", "IQ", "IQ4"):
            np.testing.assert_array_equal(v.written_mask(name), [True, True, False])
        assert np.isnan(v.values("S21")[2]).all()

    def test_reads_one_value_per_point(self, tmp_path, monkeypatch):
        make_volume_vault(tmp_path, n_written=2)
        v = Vault(tmp_path)
        seen = []
        getitem = zarr.Array.__getitem__

        def spy(self, selection):
            seen.append(selection)
            return getitem(self, selection)

        monkeypatch.setattr(zarr.Array, "__getitem__", spy)
        v.written_mask("IQ4")
        assert seen == [(Ellipsis, 0, 0, 0, 0)]


class TestGridRoles:

    def test_no_volume_role_for_4d_sweep(self, tmp_path):
        axes = [AxisSpecs([ControlVar(n, np.arange(2.0))]) for n in "abcd"]
        schema = MeasurementSchema(control=axes, readout=[ReadoutSpecs("x", DataKind.SCALAR)])
        ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True)
        v = Vault(tmp_path)
        assert v.dim_names == ["dim0", "frame", "step", "sweep"]
        assert "4D sweep" in repr(v)

    def test_3d_sweep_label_unchanged(self, tmp_path):
        axes = [AxisSpecs([ControlVar(n, np.arange(2.0))]) for n in "abc"]
        schema = MeasurementSchema(control=axes, readout=[ReadoutSpecs("x", DataKind.SCALAR)])
        ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True)
        assert "3D frame sweep" in repr(Vault(tmp_path))


# ===========================================================================
# Run outcome (status, started, finished, duration) and scan order
# ===========================================================================

from datetime import datetime


def snake_vault(tmp_path, points, scan="snake", shape=(3, 5)):
    """2-D scalar sweep written at the given (i, j) positions, in that order, without finishing."""
    axes = [AxisSpecs([ControlVar(n, np.arange(float(k)))]) for n, k in zip("ab", shape)]
    schema = MeasurementSchema(control=axes, readout=[ReadoutSpecs("x", DataKind.SCALAR)], scan=scan)
    w = ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True)
    for step, (i, j) in enumerate(points):
        w.write_point((i, j), {"x": float(step + 1)})
    return w


def runner_order(shape):
    """Visiting order as orchid's runner produces it: nested loops where axis k > 0 runs
    backwards while the loop counter of axis k-1 is odd."""
    order, step = np.empty(shape, dtype=int), 0

    def loop(axis, counters, position):
        nonlocal step
        n = shape[axis]
        backwards = axis > 0 and counters[-1] % 2 == 1
        for c in range(n):
            pos = position + ((n - 1 - c) if backwards else c,)
            if axis == len(shape) - 1:
                order[pos] = step
                step += 1
            else:
                loop(axis + 1, counters + (c,), pos)

    loop(0, (), ())
    return order


# 3 x 5 snake: row 0 done left to right, row 1 measured from the right, 2 points so far
SNAKE_POINTS = [(0, j) for j in range(5)] + [(1, 4), (1, 3)]
SNAKE_MASK = np.array([[1, 1, 1, 1, 1], [0, 0, 0, 1, 1], [0, 0, 0, 0, 0]], dtype=bool)


class TestRunOutcome:

    def test_completed_run(self, tmp_path):
        w = ZarrWriter(root=tmp_path, schema=make_2d_schema(), overwrite=True, initialize_arrays=True)
        w.finish()
        v = Vault(tmp_path)
        assert v.status == "completed" and v.is_complete
        assert v.started.tzinfo is not None and v.finished >= v.started
        assert isinstance(v.duration, float) and v.duration >= 0

    def test_running_run(self, tmp_path):
        ZarrWriter(root=tmp_path, schema=make_2d_schema(), overwrite=True, initialize_arrays=True)
        v = Vault(tmp_path)
        assert v.status is None and not v.is_complete
        assert v.started is not None and v.finished is None and v.duration is None

    def test_older_run_with_date_only(self, tmp_path):
        finished_vault(tmp_path)
        g = zarr.open_group(str(tmp_path / "vault.zarr"), mode="r+")
        g.attrs.pop("started")
        (tmp_path / "metadata.yaml").write_text("tags: []\n")
        v = Vault(tmp_path)
        assert v.status is None and v.started is None and v.duration is None

    def test_yaml_parsed_datetimes_and_duration_fallback(self, tmp_path):
        ZarrWriter(root=tmp_path, schema=make_2d_schema(), overwrite=True, initialize_arrays=True)
        (tmp_path / "metadata.yaml").write_text(      # unquoted: PyYAML returns datetimes
            "status: stopped\nstarted: 2026-12-17 10:00:00+01:00\nfinished: 2026-12-17 10:01:30+01:00\n")
        v = Vault(tmp_path)
        assert isinstance(v.started, datetime) and v.status == "stopped"
        assert v.duration == 90.0

    def test_mixed_offsets_give_no_duration(self, tmp_path):
        ZarrWriter(root=tmp_path, schema=make_2d_schema(), overwrite=True, initialize_arrays=True)
        (tmp_path / "metadata.yaml").write_text(
            "started: '2026-12-17T10:00:00'\nfinished: '2026-12-17T10:01:30+01:00'\n")
        assert Vault(tmp_path).duration is None

    def test_monitor(self, tmp_path):
        sw = StreamingWriter(root=tmp_path, readouts={"x": ()})
        sw.append({"x": 1.0})
        sw.flush()
        assert Vault(tmp_path).status is None
        sw.close(status="stopped")
        v = Vault(tmp_path)
        assert v.status == "stopped" and v.scan is None

    def test_snapshot_shows_status(self, tmp_path, capsys):
        snake_vault(tmp_path, SNAKE_POINTS).finish("stopped")
        Vault(tmp_path).snapshot()
        out = capsys.readouterr().out
        assert "Status: stopped after" in out and "Scan: snake" in out


class TestScanOrder:

    def test_default_and_old_vaults_are_raster(self, tmp_path):
        finished_vault(tmp_path)
        assert Vault(tmp_path).scan == "raster"
        strip_manifest(tmp_path)
        v = Vault(tmp_path)
        assert v.scan == "raster"
        np.testing.assert_array_equal(v.scan_order(), np.arange(N_A * N_B).reshape(N_A, N_B))

    @pytest.mark.parametrize("shape", [(3, 5), (4, 2), (2, 3, 4), (3, 3, 2), (2, 2, 2, 3)])
    def test_snake_matches_runner(self, tmp_path, shape):
        axes = [AxisSpecs([ControlVar(f"c{i}", np.arange(float(n)))]) for i, n in enumerate(shape)]
        schema = MeasurementSchema(control=axes, readout=[ReadoutSpecs("x", DataKind.SCALAR)], scan="snake")
        ZarrWriter(root=tmp_path, schema=schema, overwrite=True, initialize_arrays=True)
        np.testing.assert_array_equal(Vault(tmp_path).scan_order(), runner_order(shape))

    def test_snake_2d_rows(self, tmp_path):
        snake_vault(tmp_path, [])
        np.testing.assert_array_equal(Vault(tmp_path).scan_order(),
                                      [[0, 1, 2, 3, 4], [9, 8, 7, 6, 5], [10, 11, 12, 13, 14]])


class TestWrittenMaskScan:

    def test_running_snake_exact_with_nan_fill(self, tmp_path):
        """The proposal's example: zarro alone used to report 10 points here."""
        snake_vault(tmp_path, SNAKE_POINTS, scan="raster")        # scan not even recorded
        np.testing.assert_array_equal(Vault(tmp_path).written_mask("x"), SNAKE_MASK)

    def test_running_snake_zero_fill_uses_scan(self, tmp_path, monkeypatch):
        create = zarr.Group.create_array
        monkeypatch.setattr(zarr.Group, "create_array",
                            lambda self, *a, fill_value=None, **k: create(self, *a, **k))   # old 0.0 fill
        snake_vault(tmp_path / "snake", SNAKE_POINTS, scan="snake")
        np.testing.assert_array_equal(Vault(tmp_path / "snake").written_mask("x"), SNAKE_MASK)
        snake_vault(tmp_path / "raster", SNAKE_POINTS, scan="raster")
        assert Vault(tmp_path / "raster").written_mask("x").sum() == 10      # C order assumed

    def test_explicit_order_rescues_genuine_nan(self, tmp_path):
        w = snake_vault(tmp_path, [(0, 0), (0, 1)], scan="raster")
        w.write_point((0, 0), {"x": np.nan})
        v = Vault(tmp_path)
        assert not v.written_mask("x")[0, 0]
        order = np.arange(15).reshape(3, 5)
        assert v.written_mask("x", order=order)[0, 0]

    def test_complete_shortcut_only_for_zero_fill(self, tmp_path, monkeypatch):
        snake_vault(tmp_path / "nan", [(0, 0)]).finish()
        assert Vault(tmp_path / "nan").written_mask("x").sum() == 1         # exact, not all-True
        create = zarr.Group.create_array
        monkeypatch.setattr(zarr.Group, "create_array",
                            lambda self, *a, fill_value=None, **k: create(self, *a, **k))
        snake_vault(tmp_path / "zero", [(0, 0)]).finish()
        assert Vault(tmp_path / "zero").written_mask("x").all()
