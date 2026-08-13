from __future__ import annotations

import argparse
import asyncio
from collections import deque
import json
import logging
import re
import socket
import struct
import zlib
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from aiohttp import WSMsgType, web


REPO_ROOT = Path(__file__).resolve().parents[1]
DEX_ROOT = REPO_ROOT / "dex-retargeting"
DEX_SRC = DEX_ROOT / "src"
DEX_VECTOR_EXAMPLE = DEX_ROOT / "example" / "vector_retargeting"
STATIC_DIR = Path(__file__).resolve().parent / "static"

for path in (DEX_SRC, DEX_VECTOR_EXAMPLE):
    if path.exists():
        sys.path.insert(0, str(path))

from dex_retargeting.retargeting_config import RetargetingConfig  # noqa: E402
from single_hand_detector import SingleHandDetector  # noqa: E402


LOGGER = logging.getLogger("remote_camera_teleop")
SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

def _colorize_depth(depth_m: np.ndarray, min_depth_m: float, max_depth_m: float) -> np.ndarray:
    valid = np.isfinite(depth_m) & (depth_m >= min_depth_m) & (depth_m <= max_depth_m)
    normalized = np.clip((depth_m - min_depth_m) / (max_depth_m - min_depth_m), 0.0, 1.0)
    depth_u8 = ((1.0 - normalized) * 255.0).astype(np.uint8)
    colored = cv2.applyColorMap(depth_u8, cv2.COLORMAP_TURBO)
    colored[~valid] = 0
    cv2.putText(colored, f"near {min_depth_m:.2f}m", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(colored, f"far {max_depth_m:.2f}m", (12, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return colored


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


class SharedTeleopState:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latest: dict[str, Any] = {
            "ok": True,
            "status": "waiting_for_camera",
            "hand_detected": False,
            "frame_id": 0,
            "server_time": time.time(),
            "joint_names": [],
            "qpos": None,
            "input": {"source": "waiting"},
        }
        self._preview_jpeg: bytes | None = None
        self._depth_preview_jpeg: bytes | None = None

    @staticmethod
    def _encode_preview(preview_bgr: np.ndarray | None, quality: int) -> bytes | None:
        if preview_bgr is None:
            return None
        ok, encoded = cv2.imencode(
            ".jpg",
            preview_bgr,
            [int(cv2.IMWRITE_JPEG_QUALITY), quality],
        )
        return encoded.tobytes() if ok else None

    def update(
        self,
        payload: dict[str, Any],
        preview_bgr: np.ndarray | None,
        depth_preview_bgr: np.ndarray | None = None,
    ) -> None:
        preview_jpeg = self._encode_preview(preview_bgr, 75)
        depth_preview_jpeg = self._encode_preview(depth_preview_bgr, 85)
        with self._lock:
            self._latest = payload
            if preview_jpeg is not None:
                self._preview_jpeg = preview_jpeg
            if depth_preview_jpeg is not None:
                self._depth_preview_jpeg = depth_preview_jpeg

    def latest(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._latest)

    def preview_jpeg(self) -> bytes | None:
        with self._lock:
            return self._preview_jpeg

    def depth_preview_jpeg(self) -> bytes | None:
        with self._lock:
            return self._depth_preview_jpeg

    def reset(self, status: str = "waiting_for_camera") -> None:
        with self._lock:
            self._latest = {
                "ok": True,
                "status": status,
                "hand_detected": False,
                "frame_id": 0,
                "server_time": time.time(),
                "joint_names": [],
                "qpos": None,
                "input": {"source": "waiting"},
            }
            self._preview_jpeg = None
            self._depth_preview_jpeg = None


class BrowserSessionRegistry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._states: dict[str, SharedTeleopState] = {}
        self._owners: dict[str, object] = {}

    def get(self, session_id: str) -> SharedTeleopState:
        with self._lock:
            state = self._states.get(session_id)
            if state is None:
                state = SharedTeleopState()
                self._states[session_id] = state
            return state

    def claim(self, session_id: str, owner: object) -> SharedTeleopState | None:
        with self._lock:
            if session_id in self._owners:
                return None
            state = self._states.get(session_id)
            if state is None:
                state = SharedTeleopState()
                self._states[session_id] = state
            self._owners[session_id] = owner
            state.reset()
            return state

    def release(self, session_id: str, owner: object, state: SharedTeleopState) -> None:
        with self._lock:
            if self._owners.get(session_id) is not owner:
                return
            self._owners.pop(session_id, None)
        state.reset("disconnected")

    def count(self) -> int:
        with self._lock:
            return len(self._owners)


@dataclass
class PinholeIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    ppx: float
    ppy: float


@dataclass
class FrameProcessor:
    config_path: Path | None
    urdf_dir: Path
    hand_type: str
    selfie: bool
    rgb_only: bool = False
    rgbd_only: bool = False
    hybrid_wrist_rgbd_hand_rgb: bool = False
    draw_preview: bool = True
    depth_sample_radius: int = 3
    min_depth_landmarks: int = 15
    min_depth_m: float = 0.12
    max_depth_m: float = 1.5
    finger_curl_open_ratio: float = 0.95
    finger_curl_closed_ratio: float = 0.50
    finger_curl_gamma: float = 0.60
    finger_filter_alpha: float = 0.25
    finger_deadband_rad: float = 0.025
    finger_max_step_rad: float = 0.08
    finger_median_window: int = 5

    def __post_init__(self) -> None:
        self._lock = threading.Lock()
        self.frame_id = 0
        self.detector = SingleHandDetector(hand_type=self.hand_type, selfie=self.selfie)
        self.retargeting = None
        self.config_path_str = None
        self.joint_names: list[str] = []
        self.target_joint_names: list[str] = []
        self.retargeting_type = None
        self._finger_qpos: dict[str, float] = {}
        self._finger_qpos_history: dict[str, deque[float]] = {}

        if self.config_path is not None:
            RetargetingConfig.set_default_urdf_dir(str(self.urdf_dir))
            config = RetargetingConfig.load_from_file(self.config_path)
            self.retargeting = config.build()
            self.config_path_str = str(self.config_path)
            self.joint_names = list(self.retargeting.joint_names)
            self.target_joint_names = list(self.retargeting.optimizer.target_joint_names)
            self.retargeting_type = self.retargeting.optimizer.retargeting_type
            LOGGER.info("Loaded retargeting config: %s", self.config_path)
            LOGGER.info("Retargeting joint names: %s", self.joint_names)
        else:
            LOGGER.warning("No retargeting config provided; serving landmarks only.")

    def process_jpeg(self, jpeg_bytes: bytes) -> tuple[dict[str, Any], np.ndarray | None]:
        start = time.perf_counter()
        arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        frame_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame_bgr is None:
            raise ValueError("Could not decode JPEG frame from browser")
        payload, preview = self.process_bgr(frame_bgr, input_source="browser_rgb")
        payload["decode_and_process_ms"] = round((time.perf_counter() - start) * 1000, 2)
        return payload, preview

    def process_bgr(
        self,
        frame_bgr: np.ndarray,
        *,
        input_source: str = "rgb",
        depth_m: np.ndarray | None = None,
        intrinsics: PinholeIntrinsics | None = None,
    ) -> tuple[dict[str, Any], np.ndarray | None]:
        with self._lock:
            return self._process_bgr(
                frame_bgr,
                input_source=input_source,
                depth_m=depth_m,
                intrinsics=intrinsics,
            )

    def _process_bgr(
        self,
        frame_bgr: np.ndarray,
        *,
        input_source: str,
        depth_m: np.ndarray | None,
        intrinsics: PinholeIntrinsics | None,
    ) -> tuple[dict[str, Any], np.ndarray | None]:
        start = time.perf_counter()
        self.frame_id += 1
        height, width = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        num_box, joint_pos, keypoint_2d, wrist_rot = self.detector.detect(rgb)
        landmark_source = "mediapipe_world"
        depth_info = None if self.rgb_only else self._build_depth_frame_info(depth_m)
        landmarks_camera_m = None
        wrist_camera_m = None

        if (
            not self.rgb_only
            and joint_pos is not None
            and depth_m is not None
            and intrinsics is not None
        ):
            if self.hybrid_wrist_rgbd_hand_rgb:
                wrist_camera_m, wrist_depth_info = self._build_rgbd_wrist(
                    keypoint_2d, depth_m, intrinsics
                )
                depth_info = {**(depth_info or {}), **wrist_depth_info}
            else:
                rgbd_result = self._build_rgbd_joint_pos(keypoint_2d, depth_m, intrinsics)
                if rgbd_result is not None:
                    joint_pos, wrist_rot, landmarks_camera_m, landmark_depth_info = rgbd_result
                    wrist_camera_m = landmarks_camera_m[0]
                    depth_info = {**(depth_info or {}), **landmark_depth_info}
                    landmark_source = "realsense_depth"

        preview = frame_bgr.copy() if self.draw_preview else None
        if preview is not None and keypoint_2d is not None:
            preview = self.detector.draw_skeleton_on_image(
                preview,
                keypoint_2d,
                style="default",
            )

        payload: dict[str, Any] = {
            "ok": True,
            "status": "no_hand",
            "frame_id": self.frame_id,
            "server_time": time.time(),
            "hand_type": self.hand_type,
            "selfie": self.selfie,
            "image": {"width": width, "height": height},
            "hand_detected": joint_pos is not None,
            "num_boxes": int(num_box),
            "joint_names": self.joint_names,
            "target_joint_names": self.target_joint_names,
            "qpos": None,
            "wrist": None,
            "landmarks_mano": None,
            "landmarks_camera_m": None,
            "wrist_rotation": None,
            "input": {
                "source": input_source,
                "landmarks": landmark_source,
                "depth": None if self.rgb_only else depth_info,
                "control_mode": (
                    "rgb_only"
                    if self.rgb_only
                    else "hybrid_wrist_rgbd_hand_rgb"
                    if self.hybrid_wrist_rgbd_hand_rgb
                    else "rgbd_only"
                    if self.rgbd_only
                    else "rgb_or_rgbd"
                ),
                "wrist": (
                    "realsense_depth"
                    if self.hybrid_wrist_rgbd_hand_rgb and wrist_camera_m is not None
                    else "depth_unavailable"
                    if self.hybrid_wrist_rgbd_hand_rgb
                    else landmark_source
                ),
            },
            "retargeting": {
                "config_path": self.config_path_str,
                "type": self.retargeting_type,
            },
        }

        payload["process_ms"] = round((time.perf_counter() - start) * 1000, 2)
        if joint_pos is None:
            return payload, preview

        payload["status"] = "hand_detected"
        payload["landmarks_mano"] = joint_pos
        payload["landmarks_camera_m"] = landmarks_camera_m
        payload["wrist_rotation"] = wrist_rot
        payload["wrist"] = self._build_wrist_payload(
            keypoint_2d,
            joint_pos,
            width,
            height,
            wrist_camera_m=wrist_camera_m,
            rgbd_wrist_target=self.hybrid_wrist_rgbd_hand_rgb,
        )

        if self.retargeting is None:
            return payload, preview

        ref_value = self._build_ref_value(joint_pos)
        qpos = self.retargeting.retarget(ref_value)
        qpos, finger_control = self._apply_finger_curl_control(qpos, joint_pos)
        payload["finger_control"] = finger_control
        payload["status"] = "retargeted"
        payload["qpos"] = qpos
        payload["qpos_by_name"] = {
            name: float(value) for name, value in zip(self.joint_names, qpos)
        }
        return payload, preview
    def _build_depth_frame_info(self, depth_m: np.ndarray | None) -> dict[str, Any] | None:
        if depth_m is None:
            return None
        valid = (
            np.isfinite(depth_m)
            & (depth_m >= self.min_depth_m)
            & (depth_m <= self.max_depth_m)
        )
        valid_count = int(np.count_nonzero(valid))
        total_count = int(depth_m.size)
        return {
            "frame_valid_ratio": round(valid_count / max(total_count, 1), 4),
            "frame_median_m": round(float(np.median(depth_m[valid])), 4) if valid_count else None,
            "visualization_range_m": [self.min_depth_m, self.max_depth_m],
        }

    def _build_rgbd_wrist(
        self,
        keypoint_2d: Any,
        depth_m: np.ndarray,
        intrinsics: PinholeIntrinsics,
    ) -> tuple[np.ndarray | None, dict[str, Any]]:
        """Back-project only the wrist while keeping hand landmarks RGB-based."""
        points_px = self.detector.parse_keypoint_2d(
            keypoint_2d,
            (intrinsics.height, intrinsics.width),
        )
        wrist_u, wrist_v = points_px[0]
        wrist_depth_m = self._sample_depth_m(depth_m, float(wrist_u), float(wrist_v))
        info: dict[str, Any] = {
            "wrist_valid": wrist_depth_m is not None,
            "wrist_sample_radius_px": self.depth_sample_radius,
        }
        if wrist_depth_m is None:
            return None, info

        wrist_camera_m = np.array(
            [
                (wrist_u - intrinsics.ppx) / intrinsics.fx * wrist_depth_m,
                (wrist_v - intrinsics.ppy) / intrinsics.fy * wrist_depth_m,
                wrist_depth_m,
            ],
            dtype=np.float32,
        )
        info["wrist_depth_m"] = round(wrist_depth_m, 4)
        return wrist_camera_m, info


    def _build_rgbd_joint_pos(
        self,
        keypoint_2d: Any,
        depth_m: np.ndarray,
        intrinsics: PinholeIntrinsics,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]] | None:
        points_px = self.detector.parse_keypoint_2d(
            keypoint_2d,
            (intrinsics.height, intrinsics.width),
        )
        sampled_depth = np.full(21, np.nan, dtype=np.float32)

        for idx, (u, v) in enumerate(points_px):
            depth = self._sample_depth_m(depth_m, float(u), float(v))
            if depth is not None:
                sampled_depth[idx] = depth

        valid = np.isfinite(sampled_depth)
        valid_count = int(np.count_nonzero(valid))
        if valid_count < self.min_depth_landmarks:
            return None

        fallback_depth = float(np.nanmedian(sampled_depth))
        sampled_depth = np.where(valid, sampled_depth, fallback_depth)

        x = (points_px[:, 0] - intrinsics.ppx) / intrinsics.fx * sampled_depth
        y = (points_px[:, 1] - intrinsics.ppy) / intrinsics.fy * sampled_depth
        z = sampled_depth
        camera_points = np.stack([x, y, z], axis=1).astype(np.float32)
        camera_points_rel = camera_points - camera_points[0:1, :]

        try:
            wrist_rot = self.detector.estimate_frame_from_hand_points(camera_points_rel)
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            return None

        joint_pos = camera_points_rel @ wrist_rot @ self.detector.operator2mano
        depth_info = {
            "valid_landmarks": valid_count,
            "fallback_landmarks": int(21 - valid_count),
            "sample_radius_px": self.depth_sample_radius,
            "median_depth_m": fallback_depth,
        }
        return joint_pos, wrist_rot, camera_points, depth_info

    def _sample_depth_m(self, depth_m: np.ndarray, u: float, v: float) -> float | None:
        x = int(round(u))
        y = int(round(v))
        if x < 0 or y < 0 or x >= depth_m.shape[1] or y >= depth_m.shape[0]:
            return None

        radius = max(0, self.depth_sample_radius)
        x0 = max(0, x - radius)
        x1 = min(depth_m.shape[1], x + radius + 1)
        y0 = max(0, y - radius)
        y1 = min(depth_m.shape[0], y + radius + 1)
        patch = depth_m[y0:y1, x0:x1]
        valid = np.isfinite(patch) & (patch >= self.min_depth_m) & (patch <= self.max_depth_m)
        if not np.any(valid):
            return None
        return float(np.median(patch[valid]))

    @staticmethod
    def _build_wrist_payload(
        keypoint_2d: Any,
        joint_pos: np.ndarray,
        width: int,
        height: int,
        *,
        wrist_camera_m: np.ndarray | None = None,
        rgbd_wrist_target: bool = False,
    ) -> dict[str, Any]:
        wrist = keypoint_2d.landmark[0]
        middle_mcp = keypoint_2d.landmark[9]
        wrist_px = np.array([wrist.x * width, wrist.y * height], dtype=np.float32)
        middle_px = np.array([middle_mcp.x * width, middle_mcp.y * height], dtype=np.float32)
        palm_px = float(np.linalg.norm(middle_px - wrist_px))
        palm_3d = float(np.linalg.norm(joint_pos[9] - joint_pos[0]))

        # Single RGB camera landmarks are not metric camera poses. This maps image
        # motion into a conservative SO-ARM101 workspace for live visualization.
        x_norm = float(np.clip(wrist.x, 0.0, 1.0))
        y_norm = float(np.clip(wrist.y, 0.0, 1.0))
        palm_norm = palm_px / max(float(min(width, height)), 1.0)
        depth_delta = np.clip((0.22 - palm_norm) * 0.70, -0.11, 0.11)

        target_pos = np.array(
            [
                0.29 + depth_delta,
                (0.5 - x_norm) * 0.36,
                0.24 + (0.58 - y_norm) * 0.36,
            ],
            dtype=np.float32,
        )
        target_pos[0] = np.clip(target_pos[0], 0.18, 0.40)
        target_pos[1] = np.clip(target_pos[1], -0.18, 0.18)
        target_pos[2] = np.clip(target_pos[2], 0.12, 0.38)

        payload: dict[str, Any] = {
            "image_norm": [x_norm, y_norm],
            "image_px": wrist_px,
            "palm_px": palm_px,
            "palm_3d": palm_3d,
        }
        if rgbd_wrist_target:
            if wrist_camera_m is None:
                payload["target_pos"] = None
                payload["target_source"] = "depth_unavailable"
                return payload

            # RealSense optical frame is +x right, +y down, +z forward.
            target_pos = np.array(
                [wrist_camera_m[2], -wrist_camera_m[0], 0.24 - wrist_camera_m[1]],
                dtype=np.float32,
            )
            target_pos[0] = np.clip(target_pos[0], 0.18, 0.40)
            target_pos[1] = np.clip(target_pos[1], -0.18, 0.18)
            target_pos[2] = np.clip(target_pos[2], 0.12, 0.38)
            payload["target_pos"] = target_pos
            payload["target_source"] = "realsense_depth"
        else:
            payload["target_pos"] = target_pos
            payload["target_source"] = "rgb_image_heuristic"
        if wrist_camera_m is not None:
            payload["camera_xyz_m"] = wrist_camera_m
        return payload

    def _apply_finger_curl_control(
        self,
        qpos: np.ndarray,
        joint_pos: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, dict[str, float | str]]]:
        finger_specs = {
            "index": ([5, 6, 7, 8], "Index_Finger_Joint2"),
            "middle": ([9, 10, 11, 12], "Middle_Finger_Joint3"),
            "ring": ([13, 14, 15, 16], "Ring_Finger_Joint4"),
            "pinky": ([17, 18, 19, 20], "Pinky_Finger_Joint5"),
        }
        result = np.asarray(qpos, dtype=np.float64).copy()
        diagnostics: dict[str, dict[str, float | str]] = {}

        ratio_range = self.finger_curl_open_ratio - self.finger_curl_closed_ratio
        for finger_name, (landmark_ids, joint_prefix) in finger_specs.items():
            finger = joint_pos[landmark_ids, :]
            segment_lengths = np.linalg.norm(np.diff(finger, axis=0), axis=1)
            chain_length = float(np.sum(segment_lengths))
            direct_length = float(np.linalg.norm(finger[-1] - finger[0]))
            straightness = direct_length / max(chain_length, 1e-6)

            normalized_curl = float(
                np.clip(
                    (self.finger_curl_open_ratio - straightness) / ratio_range,
                    0.0,
                    1.0,
                )
            )
            curl = normalized_curl ** self.finger_curl_gamma
            target_qpos = curl * 1.57
            for suffix in ("1", "2", "3"):
                joint_name = f"{joint_prefix}{suffix}"
                if joint_name in self.joint_names:
                    result[self.joint_names.index(joint_name)] = target_qpos

            diagnostics[finger_name] = {
                "source": "landmark_straightness",
                "straightness": round(straightness, 4),
                "normalized_curl": round(normalized_curl, 4),
                "target_qpos": round(target_qpos, 4),
            }

        result = self._stabilize_finger_qpos(result)
        for finger_name, (_, joint_prefix) in finger_specs.items():
            controlled_joint = next(
                (
                    f"{joint_prefix}{suffix}"
                    for suffix in ("1", "2", "3")
                    if f"{joint_prefix}{suffix}" in self.joint_names
                ),
                None,
            )
            if controlled_joint is not None:
                diagnostics[finger_name]["filtered_qpos"] = round(
                    float(result[self.joint_names.index(controlled_joint)]), 4
                )

        return result, diagnostics

    def _stabilize_finger_qpos(self, qpos: np.ndarray) -> np.ndarray:
        """Reject landmark spikes and suppress servo chatter for every hand joint."""
        result = np.asarray(qpos, dtype=np.float64).copy()
        for joint_id, joint_name in enumerate(self.joint_names):
            raw_value = float(result[joint_id])
            history = self._finger_qpos_history.get(joint_name)
            if history is None:
                history = deque(maxlen=self.finger_median_window)
                self._finger_qpos_history[joint_name] = history
            history.append(raw_value)
            median_value = float(np.median(history))

            previous = self._finger_qpos.get(joint_name, median_value)
            delta = median_value - previous
            if abs(delta) <= self.finger_deadband_rad:
                stabilized = previous
            else:
                smoothed = (
                    self.finger_filter_alpha * median_value
                    + (1.0 - self.finger_filter_alpha) * previous
                )
                stabilized = previous + float(
                    np.clip(
                        smoothed - previous,
                        -self.finger_max_step_rad,
                        self.finger_max_step_rad,
                    )
                )

            self._finger_qpos[joint_name] = stabilized
            result[joint_id] = stabilized
        return result


    def _build_ref_value(self, joint_pos: np.ndarray) -> np.ndarray:
        assert self.retargeting is not None
        retargeting_type = self.retargeting.optimizer.retargeting_type
        indices = self.retargeting.optimizer.target_link_human_indices
        if retargeting_type == "POSITION":
            return joint_pos[indices, :]

        origin_indices = indices[0, :]
        task_indices = indices[1, :]
        return joint_pos[task_indices, :] - joint_pos[origin_indices, :]



class RealSenseCameraWorker:
    def __init__(
        self,
        processor: FrameProcessor,
        state: SharedTeleopState,
        *,
        serial: str | None,
        width: int,
        height: int,
        fps: int,
    ) -> None:
        self.processor = processor
        self.state = state
        self.serial = serial
        self.width = width
        self.height = height
        self.fps = fps
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="realsense-camera", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _publish_error(self, error: str) -> None:
        self.state.update(
            {
                "ok": False,
                "status": "realsense_error",
                "error": error,
                "hand_detected": False,
                "frame_id": 0,
                "server_time": time.time(),
                "joint_names": self.processor.joint_names,
                "qpos": None,
                "input": {"source": "realsense_rgbd"},
            },
            None,
        )

    def _run(self) -> None:
        try:
            import pyrealsense2 as rs
        except ImportError:
            self._publish_error(
                "pyrealsense2 is not installed. Install remote_camera_teleop/requirements-realsense.txt to use --input-source realsense."
            )
            return

        devices = list(rs.context().query_devices())
        available_devices = [
            {
                "name": device.get_info(rs.camera_info.name),
                "serial": device.get_info(rs.camera_info.serial_number),
            }
            for device in devices
        ]
        available_serials = {device["serial"] for device in available_devices}
        if not available_devices:
            self._publish_error("No RealSense device was found on this machine.")
            return
        if self.serial and self.serial not in available_serials:
            self._publish_error(
                f"RealSense serial {self.serial!r} was not found. Available devices: {available_devices}"
            )
            return
        if self.serial is None and len(available_devices) > 1:
            self._publish_error(
                "Multiple RealSense devices were found. Select one with "
                f"--realsense-serial SERIAL. Available devices: {available_devices}"
            )
            return

        pipeline = rs.pipeline()
        config = rs.config()
        if self.serial:
            config.enable_device(self.serial)
        config.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
        config.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
        align = rs.align(rs.stream.color)
        started = False

        try:
            profile = pipeline.start(config)
            started = True
            depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
            color_profile = profile.get_stream(rs.stream.color).as_video_stream_profile()
            rs_intrinsics = color_profile.get_intrinsics()
            intrinsics = PinholeIntrinsics(
                width=rs_intrinsics.width,
                height=rs_intrinsics.height,
                fx=rs_intrinsics.fx,
                fy=rs_intrinsics.fy,
                ppx=rs_intrinsics.ppx,
                ppy=rs_intrinsics.ppy,
            )
            LOGGER.info(
                "RealSense started: %sx%s@%s serial=%s",
                self.width,
                self.height,
                self.fps,
                self.serial or "auto",
            )

            while not self._stop.is_set():
                frames = pipeline.wait_for_frames(timeout_ms=1000)
                aligned_frames = align.process(frames)
                color_frame = aligned_frames.get_color_frame()
                depth_frame = aligned_frames.get_depth_frame()
                if not color_frame or not depth_frame:
                    continue

                frame_bgr = np.asanyarray(color_frame.get_data())
                depth_m = np.asanyarray(depth_frame.get_data()).astype(np.float32) * depth_scale
                payload, preview = self.processor.process_bgr(
                    frame_bgr,
                    input_source="realsense_rgbd",
                    depth_m=depth_m,
                    intrinsics=intrinsics,
                )
                depth_preview = _colorize_depth(
                    depth_m,
                    self.processor.min_depth_m,
                    self.processor.max_depth_m,
                )
                self.state.update(payload, preview, depth_preview)
        except Exception as exc:  # noqa: BLE001
            LOGGER.exception("RealSense camera worker failed")
            self._publish_error(str(exc))
        finally:
            if started:
                pipeline.stop()


async def start_realsense(app: web.Application) -> None:
    worker: RealSenseCameraWorker = app["realsense_worker"]
    worker.start()


async def stop_realsense(app: web.Application) -> None:
    worker: RealSenseCameraWorker = app["realsense_worker"]
    worker.stop()

async def index(_: web.Request) -> web.FileResponse:
    return web.FileResponse(STATIC_DIR / "index.html")


def _get_session_id(request: web.Request) -> str | None:
    session_id = request.query.get("session")
    if session_id is None:
        return None
    if not SESSION_ID_RE.fullmatch(session_id):
        raise web.HTTPBadRequest(text="session must match [A-Za-z0-9_-]{1,64}")
    return session_id


def _state_for_request(request: web.Request) -> SharedTeleopState:
    global_state: SharedTeleopState = request.app["state"]
    if request.app["input_source"] == "realsense":
        return global_state

    session_id = _get_session_id(request)
    if session_id is None:
        return global_state
    sessions: BrowserSessionRegistry = request.app["sessions"]
    return sessions.get(session_id)


def _decode_remote_rgbd_packet(
    packet: bytes,
) -> tuple[np.ndarray, np.ndarray, PinholeIntrinsics]:
    if len(packet) < 4:
        raise ValueError("RGB-D packet is missing its header length")
    header_size = struct.unpack("!I", packet[:4])[0]
    if header_size < 2 or header_size > 16 * 1024 or len(packet) < 4 + header_size:
        raise ValueError("RGB-D packet has an invalid header")

    header_end = 4 + header_size
    header = json.loads(packet[4:header_end].decode("utf-8"))
    jpeg_size = int(header["jpeg_size"])
    width = int(header["width"])
    height = int(header["height"])
    depth_scale = float(header["depth_scale"])
    if jpeg_size <= 0 or width <= 0 or height <= 0 or width * height > 1920 * 1080:
        raise ValueError("RGB-D packet dimensions are invalid")

    jpeg_end = header_end + jpeg_size
    if jpeg_end >= len(packet):
        raise ValueError("RGB-D packet payload is incomplete")
    frame_bgr = cv2.imdecode(
        np.frombuffer(packet[header_end:jpeg_end], dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )
    if frame_bgr is None:
        raise ValueError("Could not decode RGB-D color frame")
    if frame_bgr.shape[:2] != (height, width):
        raise ValueError("RGB-D color and depth dimensions do not match")

    expected_depth_bytes = width * height * np.dtype(np.uint16).itemsize
    decompressor = zlib.decompressobj()
    depth_raw = decompressor.decompress(packet[jpeg_end:], expected_depth_bytes + 1)
    if len(depth_raw) != expected_depth_bytes or not decompressor.eof:
        raise ValueError("RGB-D depth payload has an invalid size")
    depth_u16 = np.frombuffer(depth_raw, dtype=np.uint16).reshape(height, width)
    depth_m = depth_u16.astype(np.float32) * depth_scale
    intrinsics = PinholeIntrinsics(
        width=width,
        height=height,
        fx=float(header["fx"]),
        fy=float(header["fy"]),
        ppx=float(header["ppx"]),
        ppy=float(header["ppy"]),
    )
    return frame_bgr, depth_m, intrinsics


async def health(request: web.Request) -> web.Response:
    state: SharedTeleopState = request.app["state"]
    latest_payload = state.latest()
    sessions: BrowserSessionRegistry = request.app["sessions"]
    return web.json_response(
        {
            "ok": True,
            "status": latest_payload.get("status"),
            "frame_id": latest_payload.get("frame_id"),
            "hand_detected": latest_payload.get("hand_detected"),
            "input": latest_payload.get("input"),
            "configured_input_source": request.app["input_source"],
            "control_mode": (
                "rgb_only"
                if request.app["rgb_only"]
                else "hybrid_wrist_rgbd_hand_rgb"
                if request.app["hybrid_wrist_rgbd_hand_rgb"]
                else "rgbd_only"
                if request.app["rgbd_only"]
                else "rgb_or_rgbd"
            ),
            "active_browser_sessions": sessions.count(),
        }
    )


async def latest(request: web.Request) -> web.Response:
    state = _state_for_request(request)
    return web.json_response(state.latest(), dumps=lambda obj: json.dumps(obj, default=_json_default))


async def camera_ws(request: web.Request) -> web.WebSocketResponse:
    ws = web.WebSocketResponse(max_msg_size=8 * 1024 * 1024)
    await ws.prepare(request)

    if request.app["rgbd_only"] or request.app["hybrid_wrist_rgbd_hand_rgb"]:
        await ws.send_json(
            {
                "ok": False,
                "status": "rgbd_input_required",
                "error": "Browser RGB upload is disabled because this mode requires RGB-D input.",
            }
        )
        await ws.close(code=1008, message=b"rgbd only")
        return ws

    if request.app["input_source"] != "browser":
        await ws.send_json(
            {"ok": False, "status": "wrong_input_source", "error": "Browser camera upload is disabled."}
        )
        await ws.close(code=1008, message=b"browser input disabled")
        return ws

    session_id = _get_session_id(request)
    if session_id is None:
        await ws.send_json({"ok": False, "status": "missing_session", "error": "A session is required."})
        await ws.close(code=1008, message=b"missing session")
        return ws

    sessions: BrowserSessionRegistry = request.app["sessions"]
    owner = object()
    state = sessions.claim(session_id, owner)
    if state is None:
        await ws.send_json(
            {
                "ok": False,
                "status": "session_in_use",
                "error": f"Session {session_id!r} already has an active camera producer.",
            }
        )
        await ws.close(code=1008, message=b"session in use")
        return ws
    global_state: SharedTeleopState = request.app["state"]
    LOGGER.info("Browser camera websocket connected from %s session=%s", request.remote, session_id)

    await ws.send_json({"ok": True, "status": "initializing", "session": session_id})
    processor: FrameProcessor = await asyncio.to_thread(request.app["processor_factory"])
    await ws.send_json({"ok": True, "status": "connected", "session": session_id})

    try:
        async for msg in ws:
            if msg.type == WSMsgType.BINARY:
                try:
                    payload, preview = await asyncio.to_thread(processor.process_jpeg, msg.data)
                    payload["session"] = session_id
                    state.update(payload, preview)
                    global_state.update(payload, preview)
                    await ws.send_str(json.dumps(payload, default=_json_default))
                except Exception as exc:  # noqa: BLE001
                    LOGGER.exception("Failed to process browser frame session=%s", session_id)
                    error_payload = {
                        "ok": False,
                        "status": "error",
                        "error": str(exc),
                        "server_time": time.time(),
                        "session": session_id,
                    }
                    state.update(error_payload, None)
                    await ws.send_json(error_payload)
            elif msg.type == WSMsgType.TEXT and msg.data == "ping":
                await ws.send_json({"ok": True, "status": "pong", "server_time": time.time()})
            elif msg.type == WSMsgType.ERROR:
                LOGGER.warning("Camera websocket error: %s", ws.exception())
    finally:
        sessions.release(session_id, owner, state)
        LOGGER.info("Browser camera websocket disconnected session=%s", session_id)
    return ws


async def remote_realsense_ws(request: web.Request) -> web.WebSocketResponse:
    ws = web.WebSocketResponse(max_msg_size=16 * 1024 * 1024)
    await ws.prepare(request)

    if request.app["rgb_only"]:
        await ws.send_json(
            {
                "ok": False,
                "status": "rgb_only",
                "error": "RGB-D upload is disabled by --rgb-only.",
            }
        )
        await ws.close(code=1008, message=b"rgb only")
        return ws

    if request.app["input_source"] != "browser":
        await ws.send_json(
            {"ok": False, "status": "wrong_input_source", "error": "Remote RGB-D upload is disabled."}
        )
        await ws.close(code=1008, message=b"remote input disabled")
        return ws

    session_id = _get_session_id(request)
    if session_id is None:
        await ws.send_json({"ok": False, "status": "missing_session", "error": "A session is required."})
        await ws.close(code=1008, message=b"missing session")
        return ws

    sessions: BrowserSessionRegistry = request.app["sessions"]
    owner = object()
    state = sessions.claim(session_id, owner)
    if state is None:
        await ws.send_json(
            {
                "ok": False,
                "status": "session_in_use",
                "error": f"Session {session_id!r} already has an active camera producer.",
            }
        )
        await ws.close(code=1008, message=b"session in use")
        return ws
    global_state: SharedTeleopState = request.app["state"]
    LOGGER.info("Remote RealSense connected from %s session=%s", request.remote, session_id)

    await ws.send_json({"ok": True, "status": "initializing", "session": session_id})
    processor: FrameProcessor = await asyncio.to_thread(request.app["processor_factory"])
    await ws.send_json({"ok": True, "status": "connected", "session": session_id})

    try:
        async for msg in ws:
            if msg.type == WSMsgType.BINARY:
                try:
                    frame_bgr, depth_m, intrinsics = await asyncio.to_thread(
                        _decode_remote_rgbd_packet, msg.data
                    )
                    payload, preview = await asyncio.to_thread(
                        processor.process_bgr,
                        frame_bgr,
                        input_source="remote_realsense_rgbd",
                        depth_m=depth_m,
                        intrinsics=intrinsics,
                    )
                    payload["session"] = session_id
                    depth_preview = await asyncio.to_thread(
                        _colorize_depth,
                        depth_m,
                        processor.min_depth_m,
                        processor.max_depth_m,
                    )
                    state.update(payload, preview, depth_preview)
                    global_state.update(payload, preview, depth_preview)
                    await ws.send_str(json.dumps(payload, default=_json_default))
                except Exception as exc:  # noqa: BLE001
                    LOGGER.exception("Failed to process remote RGB-D frame session=%s", session_id)
                    error_payload = {
                        "ok": False,
                        "status": "error",
                        "error": str(exc),
                        "server_time": time.time(),
                        "session": session_id,
                    }
                    state.update(error_payload, None)
                    await ws.send_json(error_payload)
            elif msg.type == WSMsgType.TEXT and msg.data == "ping":
                await ws.send_json({"ok": True, "status": "pong", "server_time": time.time()})
            elif msg.type == WSMsgType.ERROR:
                LOGGER.warning("Remote RealSense websocket error: %s", ws.exception())
    finally:
        sessions.release(session_id, owner, state)
        LOGGER.info("Remote RealSense disconnected session=%s", session_id)
    return ws


async def mjpeg(request: web.Request) -> web.StreamResponse:
    state = _state_for_request(request)
    response = web.StreamResponse(
        status=200,
        reason="OK",
        headers={
            "Content-Type": "multipart/x-mixed-replace; boundary=frame",
            "Cache-Control": "no-store",
        },
    )
    await response.prepare(request)

    while True:
        jpeg = state.preview_jpeg()
        if jpeg is not None:
            await response.write(b"--frame\r\n")
            await response.write(b"Content-Type: image/jpeg\r\n\r\n")
            await response.write(jpeg)
            await response.write(b"\r\n")
        await asyncio.sleep(0.05)


async def mjpeg_depth(request: web.Request) -> web.StreamResponse:
    state = _state_for_request(request)
    response = web.StreamResponse(
        status=200,
        reason="OK",
        headers={
            "Content-Type": "multipart/x-mixed-replace; boundary=frame",
            "Cache-Control": "no-store",
        },
    )
    await response.prepare(request)

    while True:
        jpeg = state.depth_preview_jpeg()
        if jpeg is not None:
            await response.write(b"--frame\r\n")
            await response.write(b"Content-Type: image/jpeg\r\n\r\n")
            await response.write(jpeg)
            await response.write(b"\r\n")
        await asyncio.sleep(0.05)



def create_app(args: argparse.Namespace) -> web.Application:
    state = SharedTeleopState()

    def processor_factory() -> FrameProcessor:
        return FrameProcessor(
            config_path=args.config_path,
            urdf_dir=args.urdf_dir,
            hand_type=args.hand_type,
            selfie=args.selfie,
            rgb_only=args.rgb_only,
            rgbd_only=args.rgbd_only,
            hybrid_wrist_rgbd_hand_rgb=args.hybrid_wrist_rgbd_hand_rgb,
            draw_preview=not args.no_preview,
            depth_sample_radius=args.depth_sample_radius,
            min_depth_landmarks=args.min_depth_landmarks,
            min_depth_m=args.min_depth_m,
            max_depth_m=args.max_depth_m,
            finger_curl_open_ratio=args.finger_curl_open_ratio,
            finger_curl_closed_ratio=args.finger_curl_closed_ratio,
            finger_curl_gamma=args.finger_curl_gamma,
            finger_filter_alpha=args.finger_filter_alpha,
            finger_deadband_rad=args.finger_deadband_rad,
            finger_max_step_rad=args.finger_max_step_rad,
            finger_median_window=args.finger_median_window,
        )

    app = web.Application()
    app["state"] = state
    app["sessions"] = BrowserSessionRegistry()
    app["processor_factory"] = processor_factory
    app["input_source"] = args.input_source
    app["rgb_only"] = args.rgb_only
    app["rgbd_only"] = args.rgbd_only
    app["hybrid_wrist_rgbd_hand_rgb"] = args.hybrid_wrist_rgbd_hand_rgb
    if args.input_source == "realsense":
        processor = processor_factory()
        app["processor"] = processor
        app["realsense_worker"] = RealSenseCameraWorker(
            processor,
            state,
            serial=args.realsense_serial,
            width=args.realsense_width,
            height=args.realsense_height,
            fps=args.realsense_fps,
        )
        app.on_startup.append(start_realsense)
        app.on_cleanup.append(stop_realsense)
    app.router.add_get("/", index)
    app.router.add_get("/health", health)
    app.router.add_get("/latest", latest)
    app.router.add_get("/mjpeg", mjpeg)
    app.router.add_get("/mjpeg/depth", mjpeg_depth)
    app.router.add_get("/ws/camera", camera_ws)
    app.router.add_get("/ws/realsense", remote_realsense_ws)
    app.router.add_static("/static/", STATIC_DIR)
    return app


def parse_args() -> argparse.Namespace:
    default_config = Path(__file__).resolve().parent / "config" / "zwhand_b06_right_vector.yml"
    parser = argparse.ArgumentParser(
        description="Remote RGB or RGB-D camera teleop gateway"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument(
        "--auto-port",
        action="store_true",
        help="Use the next free port when --port is already occupied.",
    )
    parser.add_argument("--input-source", choices=("browser", "realsense"), default="browser")
    parser.add_argument(
        "--rgb-only",
        action="store_true",
        help="Force MediaPipe RGB landmarks for both arm and hand; reject RGB-D uploads.",
    )
    parser.add_argument(
        "--rgbd-only",
        action="store_true",
        help="Accept RGB-D producers only and mark output for strict RGB-D consumers.",
    )
    parser.add_argument(
        "--hybrid-wrist-rgbd-hand-rgb",
        action="store_true",
        help="Use RGB-D only for the wrist target and MediaPipe RGB landmarks for hand retargeting.",
    )
    parser.add_argument("--realsense-serial", default=None)
    parser.add_argument("--realsense-width", type=int, default=640)
    parser.add_argument("--realsense-height", type=int, default=480)
    parser.add_argument("--realsense-fps", type=int, default=30)
    parser.add_argument("--depth-sample-radius", type=int, default=3)
    parser.add_argument("--min-depth-landmarks", type=int, default=15)
    parser.add_argument("--min-depth-m", type=float, default=0.12)
    parser.add_argument("--max-depth-m", type=float, default=1.5)
    parser.add_argument("--finger-curl-open-ratio", type=float, default=0.95)
    parser.add_argument("--finger-curl-closed-ratio", type=float, default=0.50)
    parser.add_argument("--finger-curl-gamma", type=float, default=0.60)
    parser.add_argument("--finger-filter-alpha", type=float, default=0.25)
    parser.add_argument("--finger-deadband-rad", type=float, default=0.025)
    parser.add_argument("--finger-max-step-rad", type=float, default=0.08)
    parser.add_argument("--finger-median-window", type=int, default=5)
    parser.add_argument("--config-path", type=Path, default=default_config)
    parser.add_argument("--urdf-dir", type=Path, default=REPO_ROOT)
    parser.add_argument("--hand-type", choices=("Right", "Left"), default="Right")
    parser.add_argument(
        "--selfie",
        action="store_true",
        help="Use MediaPipe handedness labels as selfie/mirrored input.",
    )
    parser.add_argument("--no-preview", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    mode_flags = (args.rgb_only, args.rgbd_only, args.hybrid_wrist_rgbd_hand_rgb)
    if sum(mode_flags) > 1:
        parser.error(
            "--rgb-only, --rgbd-only, and --hybrid-wrist-rgbd-hand-rgb are mutually exclusive"
        )
    if args.rgb_only and args.input_source != "browser":
        parser.error("--rgb-only requires --input-source browser")
    if not 0.0 <= args.finger_curl_closed_ratio < args.finger_curl_open_ratio <= 1.0:
        parser.error("finger curl ratios must satisfy 0 <= closed < open <= 1")
    if args.finger_curl_gamma <= 0.0:
        parser.error("--finger-curl-gamma must be positive")
    if not 0.0 < args.finger_filter_alpha <= 1.0:
        parser.error("--finger-filter-alpha must be in (0, 1]")
    if args.finger_deadband_rad < 0.0:
        parser.error("--finger-deadband-rad must be non-negative")
    if args.finger_max_step_rad <= 0.0:
        parser.error("--finger-max-step-rad must be positive")
    if args.finger_median_window <= 0 or args.finger_median_window % 2 == 0:
        parser.error("--finger-median-window must be a positive odd integer")

    if args.config_path is not None:
        args.config_path = args.config_path.expanduser().resolve()
        if not args.config_path.exists():
            raise FileNotFoundError(args.config_path)
    args.urdf_dir = args.urdf_dir.expanduser().resolve()
    return args


def _port_is_available(host: str, port: int) -> bool:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((host, port))
        except OSError:
            return False
    return True


def _resolve_port(host: str, requested_port: int, auto_port: bool) -> int:
    if requested_port == 0 or _port_is_available(host, requested_port):
        return requested_port
    if not auto_port:
        raise SystemExit(
            f"Port {host}:{requested_port} is already in use. Stop the existing service, "
            "choose another --port, or add --auto-port."
        )

    for candidate in range(requested_port + 1, min(requested_port + 101, 65536)):
        if _port_is_available(host, candidate):
            LOGGER.warning("Port %s is occupied; using port %s", requested_port, candidate)
            return candidate
    raise SystemExit(f"No free port found between {requested_port + 1} and {requested_port + 100}.")


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # Isaac Lab polls /latest at control rate; INFO access logs would print one
    # line per frame and hide useful detector/controller messages.
    logging.getLogger("aiohttp.access").setLevel(logging.WARNING)
    args.port = _resolve_port(args.host, args.port, args.auto_port)
    app = create_app(args)
    LOGGER.info("Serving camera teleop UI at http://%s:%s input_source=%s", args.host, args.port, args.input_source)
    web.run_app(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
