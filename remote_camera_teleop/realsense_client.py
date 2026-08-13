from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
import socket
import struct
import time
import zlib
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import aiohttp
import cv2
import numpy as np


LOGGER = logging.getLogger("realsense_client")
SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _default_session() -> str:
    session = re.sub(r"[^A-Za-z0-9_-]", "_", socket.gethostname())[:64]
    return session or "realsense_client"


def _websocket_url(server_url: str, session_id: str) -> str:
    parts = urlsplit(server_url)
    if parts.scheme not in {"ws", "wss"}:
        raise ValueError("--server-url must start with ws:// or wss://")
    path = parts.path or "/ws/realsense"
    query = dict(parse_qsl(parts.query, keep_blank_values=True))
    query["session"] = session_id
    return urlunsplit((parts.scheme, parts.netloc, path, urlencode(query), parts.fragment))


def _encode_rgbd_packet(
    frame_bgr: np.ndarray,
    depth_u16: np.ndarray,
    *,
    depth_scale: float,
    intrinsics: object,
    jpeg_quality: int,
) -> bytes:
    ok, encoded = cv2.imencode(
        ".jpg",
        frame_bgr,
        [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality],
    )
    if not ok:
        raise RuntimeError("Could not encode RealSense color frame")

    jpeg = encoded.tobytes()
    height, width = depth_u16.shape
    header = json.dumps(
        {
            "width": width,
            "height": height,
            "fx": float(intrinsics.fx),
            "fy": float(intrinsics.fy),
            "ppx": float(intrinsics.ppx),
            "ppy": float(intrinsics.ppy),
            "depth_scale": depth_scale,
            "jpeg_size": len(jpeg),
        },
        separators=(",", ":"),
    ).encode("utf-8")
    compressed_depth = zlib.compress(depth_u16.tobytes(order="C"), level=1)
    return struct.pack("!I", len(header)) + header + jpeg + compressed_depth


def _query_devices(rs: object) -> list[dict[str, str]]:
    context = rs.context()
    return [
        {
            "name": device.get_info(rs.camera_info.name),
            "serial": device.get_info(rs.camera_info.serial_number),
        }
        for device in context.query_devices()
    ]


async def run(args: argparse.Namespace) -> None:
    try:
        import pyrealsense2 as rs
    except ImportError as exc:
        raise SystemExit(
            "pyrealsense2 is not installed. Run: python -m pip install -r "
            "remote_camera_teleop/requirements-realsense.txt"
        ) from exc

    devices = _query_devices(rs)
    if args.list_devices:
        print(json.dumps(devices, indent=2))
        return
    if not devices:
        raise SystemExit("No RealSense device was found on this computer.")
    available_serials = {device["serial"] for device in devices}
    if args.serial and args.serial not in available_serials:
        raise SystemExit(f"RealSense serial {args.serial!r} was not found. Available: {devices}")
    if args.serial is None and len(devices) > 1:
        raise SystemExit(f"Multiple RealSense devices found; pass --serial. Available: {devices}")

    pipeline = rs.pipeline()
    config = rs.config()
    if args.serial:
        config.enable_device(args.serial)
    config.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
    config.enable_stream(rs.stream.depth, args.width, args.height, rs.format.z16, args.fps)
    align = rs.align(rs.stream.color)
    profile = pipeline.start(config)

    try:
        depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
        color_profile = profile.get_stream(rs.stream.color).as_video_stream_profile()
        intrinsics = color_profile.get_intrinsics()
        url = _websocket_url(args.server_url, args.session)
        LOGGER.info(
            "Streaming RealSense %sx%s@%s session=%s to %s",
            args.width,
            args.height,
            args.fps,
            args.session,
            url,
        )

        timeout = aiohttp.ClientTimeout(total=None, sock_connect=10)
        async with aiohttp.ClientSession(timeout=timeout) as client:
            async with client.ws_connect(url, max_msg_size=16 * 1024 * 1024) as ws:
                while True:
                    message = await ws.receive(timeout=60)
                    if message.type != aiohttp.WSMsgType.TEXT:
                        raise RuntimeError("Server closed before RealSense session was ready")
                    status = json.loads(message.data)
                    if not status.get("ok"):
                        raise RuntimeError(status.get("error", "Server rejected RealSense session"))
                    if status.get("status") == "connected":
                        break

                frame_count = 0
                while not ws.closed:
                    frames = await asyncio.to_thread(pipeline.wait_for_frames, 1000)
                    aligned = align.process(frames)
                    color_frame = aligned.get_color_frame()
                    depth_frame = aligned.get_depth_frame()
                    if not color_frame or not depth_frame:
                        continue

                    frame_bgr = np.asanyarray(color_frame.get_data())
                    depth_u16 = np.asanyarray(depth_frame.get_data())
                    packet = await asyncio.to_thread(
                        _encode_rgbd_packet,
                        frame_bgr,
                        depth_u16,
                        depth_scale=depth_scale,
                        intrinsics=intrinsics,
                        jpeg_quality=args.jpeg_quality,
                    )
                    sent_at = time.perf_counter()
                    await ws.send_bytes(packet)
                    message = await ws.receive(timeout=60)
                    if message.type != aiohttp.WSMsgType.TEXT:
                        raise RuntimeError("RealSense server connection closed")
                    result = json.loads(message.data)
                    if not result.get("ok"):
                        raise RuntimeError(result.get("error", "Remote RGB-D processing failed"))

                    frame_count += 1
                    if frame_count == 1 or frame_count % 30 == 0:
                        LOGGER.info(
                            "frame=%s status=%s landmarks=%s roundtrip_ms=%.1f",
                            result.get("frame_id"),
                            result.get("status"),
                            result.get("input", {}).get("landmarks"),
                            (time.perf_counter() - sent_at) * 1000,
                        )
    finally:
        pipeline.stop()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stream local RealSense RGB-D to remote retargeting server")
    parser.add_argument(
        "--server-url",
        default="ws://127.0.0.1:8080/ws/realsense",
        help="Remote websocket URL, usually reached through an SSH tunnel.",
    )
    parser.add_argument("--session", default=_default_session())
    parser.add_argument("--serial", default=None)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--jpeg-quality", type=int, choices=range(30, 96), default=75)
    parser.add_argument("--list-devices", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    if not SESSION_ID_RE.fullmatch(args.session):
        parser.error("--session must match [A-Za-z0-9_-]{1,64}")
    return args


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        LOGGER.info("RealSense streaming stopped")


if __name__ == "__main__":
    main()
