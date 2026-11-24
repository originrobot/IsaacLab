"""N02 author-side tests: CPU array contract and real Host entity transform apply/readback.

This is not an independent verifier result. It does not start GameLauncher, does
not connect to TCP 7432, does not open the legacy pose shm channel, and does not
connect SceneDataProvider. A Python stand-in apply is not acceptance evidence.

Frozen before run (see .verify_n02_impl/PLAN.md):
- meters, right-handed Z-up, world poses, xyzw quaternions, identity axis map
- matrix compare tolerance 1e-4
- quaternion rejected when |||q|| - 1| > 1e-4; accepted quats are normalized
"""

from __future__ import annotations

import ctypes
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

EVIDENCE = Path(
    os.environ.get(
        "N02_EVIDENCE",
        r"C:\Users\cloud.jin\Workspace\IsaacLab\.verify_n02_endian_lifecycle_20261123",
    )
)
PROJECT = Path(r"C:\Users\cloud.jin\Workspace\IsaacLabO3DEProject-ptc17")
ENGINE = Path(r"C:\Users\cloud.jin\Workspace\o3de")
TRANSFORM_TOLERANCE = 1e-4
QUAT_NORM_TOLERANCE = 1e-4
PROBE_IDS = np.array([1, 2], dtype=np.int64)
READY_TICK_LIMIT = 300

# Asymmetric positions (meters) and non-identity rotations, frozen as expected values.
POS_A = np.array([0.30, -1.25, 2.00], dtype=np.float32)
POS_B = np.array([4.00, 0.50, -0.75], dtype=np.float32)
POS_A2 = np.array([-2.10, 0.40, 1.30], dtype=np.float32)


def _quat_xyzw_from_axis_angle(axis: np.ndarray, radians: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    half = 0.5 * radians
    s = math.sin(half)
    q = np.array([axis[0] * s, axis[1] * s, axis[2] * s, math.cos(half)], dtype=np.float32)
    return q


QUAT_A = _quat_xyzw_from_axis_angle(np.array([0.0, 0.0, 1.0]), math.radians(30.0))
QUAT_B = _quat_xyzw_from_axis_angle(np.array([1.0, 0.0, 0.0]), math.radians(20.0))
QUAT_A2 = _quat_xyzw_from_axis_angle(np.array([0.0, 1.0, 0.0]), math.radians(-45.0))


def _log(path: Path, message: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = time.strftime("%Y-%m-%d %H:%M:%S") + " " + message
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    print(line, flush=True)


def expected_world_matrix(position: np.ndarray, quat_xyzw: np.ndarray) -> np.ndarray:
    """Column-vector 4x4 from world meters + xyzw, after explicit normalize."""
    x, y, z, w = [float(c) for c in quat_xyzw]
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    rot = np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float32,
    )
    matrix = np.eye(4, dtype=np.float32)
    matrix[:3, :3] = rot
    matrix[:3, 3] = np.asarray(position, dtype=np.float32)
    return matrix


def identity_matrix() -> np.ndarray:
    return np.eye(4, dtype=np.float32)


def as_matrices(raw) -> np.ndarray:
    return np.asarray(raw, dtype=np.float32)


def assert_matrices_close(actual: np.ndarray, expected: np.ndarray, name: str) -> None:
    delta = np.max(np.abs(actual.astype(np.float64) - expected.astype(np.float64)))
    if delta > TRANSFORM_TOLERANCE:
        raise AssertionError(f"{name}: max abs delta {delta} exceeds frozen tolerance {TRANSFORM_TOLERANCE}")



def buffer_format(obj) -> str:
    return memoryview(obj).format


def ctypes_le_int64(ids: np.ndarray):
    """C-contiguous int64 buffer whose PEP 3118 format is explicit little-endian '<q'."""
    values = [int(v) for v in np.asarray(ids, dtype=np.int64).reshape(-1)]
    owner = (ctypes.c_int64 * len(values))(*values)
    view = memoryview(owner)
    if view.format != "<q" or view.ndim != 1 or view.shape != (len(values),) or not view.c_contiguous:
        raise RuntimeError(f"unexpected ctypes ids buffer: format={view.format!r} shape={view.shape}")
    return view, owner


def ctypes_le_f32(matrix: np.ndarray):
    """C-contiguous float32 buffer whose PEP 3118 format is explicit little-endian '<f'."""
    array = np.asarray(matrix, dtype=np.float32)
    if array.ndim != 2:
        raise RuntimeError(f"ctypes_le_f32 expects 2-D, got {array.shape}")
    rows, cols = array.shape
    row_t = ctypes.c_float * cols
    grid_t = row_t * rows
    owner = grid_t(*[row_t(*[float(v) for v in row]) for row in array])
    view = memoryview(owner)
    if view.format != "<f" or view.ndim != 2 or view.shape != (rows, cols) or not view.c_contiguous:
        raise RuntimeError(f"unexpected ctypes float buffer: format={view.format!r} shape={view.shape}")
    return view, owner

def load_module():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from isaaclab_o3de.native import (  # pylint: disable=import-outside-toplevel
        HOST_OUTPUT,
        PROFILE_BIN,
        ensure_curated_deps,
        load_native,
    )

    ensure_curated_deps()
    return load_native(), HOST_OUTPUT, PROFILE_BIN


REQUIRED_API = (
    "load_scene",
    "update_transforms",
    "get_world_transforms",
    "scene_ready",
    "scene_generation",
    "last_tick_receipt",
)


def test_native_module_exports_n02_api():
    native, _, _ = load_module()
    missing = [name for name in REQUIRED_API if not hasattr(native, name)]
    if missing:
        raise AssertionError(f"native module is missing N02 API: {missing}")


def _create(native, evidence: Path, profile_bin: Path) -> None:
    native.create(
        engine_path=str(ENGINE),
        project_path=str(PROJECT),
        profile_bin_path=str(profile_bin),
        project_build_path="build/windows",
        log_path=str(evidence / "o3de_logs"),
    )
    if not native.is_open():
        raise RuntimeError("host did not open")
    if native.pid() != os.getpid():
        raise RuntimeError(f"host pid {native.pid()} != python pid {os.getpid()}")


def open_scene(native, evidence: Path, profile_bin: Path):
    _create(native, evidence, profile_bin)
    # level_requested is not the ready barrier; load_scene must wait for the
    # final root-spawnable generation before creating entity handles.
    handle = native.load_scene(PROBE_IDS)
    if not native.scene_ready():
        raise RuntimeError("load_scene returned but scene_ready is false")
    if int(native.scene_generation()) < 1:
        raise RuntimeError("scene_generation is not a positive final generation")
    return handle


def test_native_host_transforms():
    evidence = EVIDENCE
    evidence.mkdir(parents=True, exist_ok=True)
    log_path = evidence / "author_test.log"
    native, host_output, profile_bin = load_module()
    test_native_module_exports_n02_api()
    result: dict = {"pid": os.getpid(), "tolerance": TRANSFORM_TOLERANCE, "steps": []}
    pyd = host_output / "isaaclab_o3de_native.pyd"
    _log(log_path, f"N02 author test start pyd={pyd}")

    try:
        handle = open_scene(native, evidence, profile_bin)
        _log(log_path, f"load_scene handle={handle} ready={native.scene_ready()} gen={native.scene_generation()}")
        result["scene_generation"] = int(native.scene_generation())
        result["level_requested"] = bool(native.level_requested())

        # Public load_min_scene is not a second LoadLevel. The first request already
        # happened inside create. This is post-fix coverage of the once-only guard;
        # it was not executed against the unfixed pyd because that call would itself
        # issue another LoadLevel.
        try:
            native.load_min_scene()
            raise AssertionError("repeat load_min_scene was accepted")
        except RuntimeError as exc:
            _log(log_path, f"rejected repeat load_min_scene: {exc}")
            result["steps"].append({"reject": "repeat_load_min_scene", "ok": True, "error": str(exc)})
        if (not native.scene_ready()) or int(native.scene_generation()) != result["scene_generation"]:
            raise RuntimeError("repeat load_min_scene changed ready/generation")

        initial = as_matrices( native.get_world_transforms(PROBE_IDS))
        if initial.shape != (2, 4, 4):
            raise AssertionError(f"unexpected initial shape {initial.shape}")
        assert_matrices_close(initial[0], identity_matrix(), "id1 initial")
        assert_matrices_close(initial[1], identity_matrix(), "id2 initial")

        # --- illegal input: must not pollute entities ---
        def expect_reject(label: str, exc_types, **kwargs) -> None:
            try:
                native.update_transforms(**kwargs)
            except exc_types as exc:
                _log(log_path, f"rejected {label}: {type(exc).__name__}: {exc}")
                result["steps"].append({"reject": label, "ok": True})
                return
            raise AssertionError(f"{label} was accepted")

        good_ids = PROBE_IDS.copy()
        good_pos = np.stack([POS_A, POS_B]).copy()
        good_quat = np.stack([QUAT_A, QUAT_B]).copy()
        expect_reject(
            "wrong_ids_dtype",
            (TypeError, ValueError),
            frame_id=1,
            ids=np.array([1, 2], dtype=np.int32),
            positions=good_pos,
            quaternions=good_quat,
        )
        expect_reject(
            "wrong_pos_shape",
            (TypeError, ValueError),
            frame_id=1,
            ids=good_ids,
            positions=np.zeros((2, 2), dtype=np.float32),
            quaternions=good_quat,
        )
        expect_reject(
            "non_contiguous_pos",
            (TypeError, ValueError),
            frame_id=1,
            ids=good_ids,
            positions=np.asfortranarray(good_pos),
            quaternions=good_quat,
        )
        nan_pos = good_pos.copy()
        nan_pos[0, 1] = np.nan
        expect_reject("nan_position", (TypeError, ValueError), frame_id=1, ids=good_ids, positions=nan_pos, quaternions=good_quat)
        inf_pos = good_pos.copy()
        inf_pos[1, 2] = np.inf
        expect_reject("inf_position", (TypeError, ValueError), frame_id=1, ids=good_ids, positions=inf_pos, quaternions=good_quat)
        expect_reject(
            "unknown_id",
            (TypeError, ValueError),
            frame_id=1,
            ids=np.array([1, 99], dtype=np.int64),
            positions=good_pos,
            quaternions=good_quat,
        )
        expect_reject(
            "duplicate_id",
            (TypeError, ValueError),
            frame_id=1,
            ids=np.array([1, 1], dtype=np.int64),
            positions=good_pos,
            quaternions=good_quat,
        )
        bad_q = good_quat.copy()
        bad_q[0] = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32)  # ||q|| = sqrt(2)
        expect_reject("quat_norm", (TypeError, ValueError), frame_id=1, ids=good_ids, positions=good_pos, quaternions=bad_q)
        expect_reject(
            "negative_frame",
            (TypeError, ValueError),
            frame_id=-1,
            ids=good_ids,
            positions=good_pos,
            quaternions=good_quat,
        )

        polluted = as_matrices( native.get_world_transforms(PROBE_IDS))
        assert_matrices_close(polluted[0], identity_matrix(), "id1 after rejects")
        assert_matrices_close(polluted[1], identity_matrix(), "id2 after rejects")


        # --- native-endian contract: non-native prefixes must be rejected atomically ---
        # Independent accept reproduced '>f4' positions and '>i8' ids being accepted because
        # Acquire stripped endian prefixes. Legal same-frame retry of frame 0 follows these
        # rejects (the existing frame-0 submit). Do not byteswap; do not consume the frame.
        def expect_endian_reject(label: str, **kwargs) -> None:
            before = as_matrices(native.get_world_transforms(PROBE_IDS))
            try:
                receipt = native.update_transforms(**kwargs)
            except ValueError as exc:
                after = as_matrices(native.get_world_transforms(PROBE_IDS))
                assert_matrices_close(after[0], before[0], f"id1 after {label}")
                assert_matrices_close(after[1], before[1], f"id2 after {label}")
                _log(log_path, f"rejected {label}: {type(exc).__name__}: {exc}")
                result["steps"].append({"reject": label, "ok": True, "error": str(exc)})
                return
            raise AssertionError(f"{label} was accepted: {receipt}")

        be_pos = np.ascontiguousarray(np.array([[1.5, -2.25, 3.125], [1.5, -2.25, 3.125]], dtype=">f4"))
        be_ids = np.ascontiguousarray(good_ids.astype(">i8", copy=True))
        be_quat = np.ascontiguousarray(good_quat.astype(">f4", copy=True))
        _log(
            log_path,
            "endian formats: "
            f"be_pos={buffer_format(be_pos)!r} be_ids={buffer_format(be_ids)!r} "
            f"be_quat={buffer_format(be_quat)!r} "
            f"default_pos={buffer_format(good_pos)!r} default_ids={buffer_format(good_ids)!r} "
            f"eq_pos={buffer_format(np.ascontiguousarray(good_pos.astype('=f4', copy=True)))!r} "
            f"eq_ids={buffer_format(np.ascontiguousarray(good_ids.astype('=i8', copy=True)))!r}",
        )
        expect_endian_reject(
            "be_positions_>f4",
            frame_id=0,
            ids=good_ids,
            positions=be_pos,
            quaternions=good_quat,
        )
        expect_endian_reject(
            "be_ids_>i8",
            frame_id=0,
            ids=be_ids,
            positions=good_pos,
            quaternions=good_quat,
        )
        expect_endian_reject(
            "be_quaternions_>f4",
            frame_id=0,
            ids=good_ids,
            positions=good_pos,
            quaternions=be_quat,
        )
        still = as_matrices(native.get_world_transforms(PROBE_IDS))
        assert_matrices_close(still[0], identity_matrix(), "id1 after endian rejects")
        assert_matrices_close(still[1], identity_matrix(), "id2 after endian rejects")

        # --- frame 0: update only id 1; id 2 stays identity ---
        pos1 = POS_A.copy()
        quat1 = QUAT_A.copy()
        receipt0 = native.update_transforms(
            frame_id=0,
            ids=np.array([1], dtype=np.int64),
            positions=pos1.reshape(1, 3),
            quaternions=quat1.reshape(1, 4),
        )
        if receipt0["accepted_count"] != 1 or receipt0["copied_bytes"] != 36 or receipt0["frame_id"] != 0:
            raise AssertionError(f"unexpected submit receipt 0: {receipt0}")
        # copy ownership: mutate inputs after return, before tick
        pos1[:] = 99.0
        quat1[:] = 0.0
        del pos1, quat1
        gc.collect()
        expect_reject(
            "pending_second_update",
            (RuntimeError, ValueError),
            frame_id=1,
            ids=np.array([2], dtype=np.int64),
            positions=POS_B.reshape(1, 3),
            quaternions=QUAT_B.reshape(1, 4),
        )
        native.tick()
        rec0 = native.last_tick_receipt()
        if rec0["last_applied_frame_id"] != 0 or rec0["applied_count"] != 1:
            raise AssertionError(f"tick receipt 0 mismatch: {rec0}")
        after0 = as_matrices( native.get_world_transforms(PROBE_IDS))
        assert_matrices_close(after0[0], expected_world_matrix(POS_A, QUAT_A), "id1 frame0 (must use copied pose)")
        assert_matrices_close(after0[1], identity_matrix(), "id2 unlisted at frame0")
        expect_reject(
            "repeat_frame_id",
            (TypeError, ValueError, RuntimeError),
            frame_id=0,
            ids=np.array([2], dtype=np.int64),
            positions=POS_B.reshape(1, 3),
            quaternions=QUAT_B.reshape(1, 4),
        )

        # empty batch occupies the pending slot and must not change entities
        empty_receipt = native.update_transforms(
            frame_id=1,
            ids=np.zeros((0,), dtype=np.int64),
            positions=np.zeros((0, 3), dtype=np.float32),
            quaternions=np.zeros((0, 4), dtype=np.float32),
        )
        if empty_receipt["accepted_count"] != 0 or empty_receipt["copied_bytes"] != 0:
            raise AssertionError(f"empty receipt: {empty_receipt}")
        native.tick()
        after_empty = as_matrices( native.get_world_transforms(PROBE_IDS))
        assert_matrices_close(after_empty[0], expected_world_matrix(POS_A, QUAT_A), "id1 after empty")
        assert_matrices_close(after_empty[1], identity_matrix(), "id2 after empty")

        # --- frame 2: update both to new / first poses ---
        receipt2 = native.update_transforms(
            frame_id=2,
            ids=PROBE_IDS.copy(),
            positions=np.stack([POS_A2, POS_B]).copy(),
            quaternions=np.stack([QUAT_A2, QUAT_B]).copy(),
        )
        if receipt2["accepted_count"] != 2 or receipt2["copied_bytes"] != 72:
            raise AssertionError(f"unexpected submit receipt 2: {receipt2}")
        native.tick()
        rec2 = native.last_tick_receipt()
        if rec2["last_applied_frame_id"] != 2 or rec2["applied_count"] != 2:
            raise AssertionError(f"tick receipt 2 mismatch: {rec2}")
        after2 = as_matrices( native.get_world_transforms(PROBE_IDS))
        assert_matrices_close(after2[0], expected_world_matrix(POS_A2, QUAT_A2), "id1 frame2")
        assert_matrices_close(after2[1], expected_world_matrix(POS_B, QUAT_B), "id2 frame2")

        # Explicit little-endian ('<f' / '<q' via ctypes) is native on this Windows host
        # and must be accepted. numpy dtype '=f4'/'=i8' is also legal native-endian; this
        # venv reports those as bare 'f'/'q' (same as the default format).
        eq_ids = np.ascontiguousarray(PROBE_IDS.astype("=i8", copy=True))
        eq_pos = np.ascontiguousarray(np.stack([POS_A, POS_A2]).astype("=f4", copy=True))
        eq_quat = np.ascontiguousarray(np.stack([QUAT_A, QUAT_A2]).astype("=f4", copy=True))
        _log(
            log_path,
            "legal native formats: "
            f"eq_ids={buffer_format(eq_ids)!r} eq_pos={buffer_format(eq_pos)!r} "
            f"eq_quat={buffer_format(eq_quat)!r}",
        )
        receipt3 = native.update_transforms(frame_id=3, ids=eq_ids, positions=eq_pos, quaternions=eq_quat)
        if receipt3["accepted_count"] != 2 or receipt3["copied_bytes"] != 72 or receipt3["frame_id"] != 3:
            raise AssertionError(f"unexpected submit receipt 3 (explicit = dtypes): {receipt3}")
        native.tick()
        after3 = as_matrices(native.get_world_transforms(PROBE_IDS))
        assert_matrices_close(after3[0], expected_world_matrix(POS_A, QUAT_A), "id1 frame3 eq-dtype")
        assert_matrices_close(after3[1], expected_world_matrix(POS_A2, QUAT_A2), "id2 frame3 eq-dtype")

        le_ids, le_ids_owner = ctypes_le_int64(PROBE_IDS)
        le_pos, le_pos_owner = ctypes_le_f32(np.stack([POS_A2, POS_B]))
        le_quat, le_quat_owner = ctypes_le_f32(np.stack([QUAT_A2, QUAT_B]))
        _log(
            log_path,
            "legal explicit LE formats: "
            f"le_ids={buffer_format(le_ids)!r} le_pos={buffer_format(le_pos)!r} "
            f"le_quat={buffer_format(le_quat)!r}",
        )
        receipt4 = native.update_transforms(frame_id=4, ids=le_ids, positions=le_pos, quaternions=le_quat)
        if receipt4["accepted_count"] != 2 or receipt4["copied_bytes"] != 72 or receipt4["frame_id"] != 4:
            raise AssertionError(f"unexpected submit receipt 4 (explicit < prefix): {receipt4}")
        del le_ids, le_pos, le_quat, le_ids_owner, le_pos_owner, le_quat_owner
        gc.collect()
        native.tick()
        after4 = as_matrices(native.get_world_transforms(PROBE_IDS))
        assert_matrices_close(after4[0], expected_world_matrix(POS_A2, QUAT_A2), "id1 frame4 explicit-LE")
        assert_matrices_close(after4[1], expected_world_matrix(POS_B, QUAT_B), "id2 frame4 explicit-LE")

        result["frames"] = [
            {"frame_id": 0, "updated": [1], "unchanged": [2]},
            {"frame_id": 2, "updated": [1, 2]},
            {"frame_id": 3, "updated": [1, 2], "format": "numpy_=native_reported_as_default"},
            {"frame_id": 4, "updated": [1, 2], "format": "ctypes_explicit_le"},
        ]

        # second load_scene is a state error (one scene load per context)
        try:
            native.load_scene(PROBE_IDS)
            raise AssertionError("second load_scene was accepted")
        except RuntimeError as exc:
            _log(log_path, f"rejected second load_scene: {exc}")

        native.close()
        if native.is_open():
            raise RuntimeError("host still open after close")
        native.close()  # idempotent
        try:
            native.update_transforms(
                frame_id=3,
                ids=np.array([1], dtype=np.int64),
                positions=POS_A.reshape(1, 3),
                quaternions=QUAT_A.reshape(1, 4),
            )
            raise AssertionError("update after close was accepted")
        except RuntimeError as exc:
            _log(log_path, f"rejected update after close: {exc}")
        try:
            native.tick()
            raise AssertionError("tick after close was accepted")
        except RuntimeError as exc:
            _log(log_path, f"rejected tick after close: {exc}")
        result["ok"] = True
        _log(log_path, "N02 author tests passed")
    finally:
        try:
            native.close()
        except Exception:
            pass

    (evidence / "author_result.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return result


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--api-only":
        test_native_module_exports_n02_api()
        print("N02 API present")
    else:
        test_native_host_transforms()
