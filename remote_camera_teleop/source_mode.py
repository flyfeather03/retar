from __future__ import annotations

from typing import Any


CAMERA_MODES = ("any", "rgb", "rgbd")


def payload_matches_camera(payload: dict[str, Any], required_camera: str) -> bool:
    """Return whether a gateway packet belongs to the requested camera mode."""
    if required_camera == "any":
        return True
    if required_camera not in CAMERA_MODES:
        raise ValueError(f"Unknown camera mode: {required_camera}")

    input_info = payload.get("input") or {}
    if required_camera == "rgb":
        return (
            input_info.get("control_mode") == "rgb_only"
            and input_info.get("source") == "browser_rgb"
            and input_info.get("landmarks") == "mediapipe_world"
        )

    return (
        input_info.get("control_mode") == "rgbd_only"
        and input_info.get("source") in {"realsense_rgbd", "remote_realsense_rgbd"}
        and input_info.get("landmarks") == "realsense_depth"
    )
