from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SERVER = REPO_ROOT / "remote_camera_teleop" / "server.py"
REALSENSE_CLIENT = REPO_ROOT / "remote_camera_teleop" / "realsense_client.py"
HAND_SIM = REPO_ROOT / "scripts" / "run_zwhand_latest_isaaclab.py"
HAND_ARM_SIM = REPO_ROOT / "scripts" / "run_soarm101_zwhand_latest_isaaclab.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified RGB/RGB-D teleoperation launcher for zwhand and SO-ARM101.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--camera", choices=("rgb", "rgbd", "hybrid"), required=True)
    parser.add_argument("--control", choices=("hand", "hand-arm"), required=True)
    parser.add_argument(
        "--stage",
        choices=("all", "gateway", "sim", "client"),
        default="all",
        help="all starts gateway + simulation; client runs the remote RealSense sender.",
    )
    parser.add_argument("--display", choices=("xpra", "livestream", "headless"), default="xpra")
    parser.add_argument("--display-number", default="101")
    parser.add_argument("--host", default="127.0.0.1", help="Gateway bind address.")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--session", default=None)
    parser.add_argument("--hand", choices=("right", "left"), default="right")
    parser.add_argument(
        "--rgbd-source",
        choices=("remote", "server"),
        default="remote",
        help="remote streams a locally attached RealSense through --stage client; server opens it in the gateway.",
    )
    parser.add_argument("--server-url", default=None, help="RealSense client websocket URL.")
    parser.add_argument("--serial", default=None, help="RealSense serial when more than one is connected.")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--jpeg-quality", type=int, default=75)
    parser.add_argument("--list-devices", action="store_true")
    parser.add_argument("--no-preview", action="store_true")
    parser.add_argument("--dry-run-seconds", type=float, default=0.0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--finger-curl-open-ratio", type=float, default=0.95)
    parser.add_argument("--finger-curl-closed-ratio", type=float, default=0.50)
    parser.add_argument("--finger-curl-gamma", type=float, default=0.60)
    parser.add_argument("--finger-filter-alpha", type=float, default=0.25)
    parser.add_argument("--finger-deadband-rad", type=float, default=0.025)
    parser.add_argument("--finger-max-step-rad", type=float, default=0.08)
    parser.add_argument("--finger-median-window", type=int, default=5)
    parser.add_argument(
        "--sim-arg",
        action="append",
        default=[],
        help="Extra simulator argument; repeat for multiple arguments.",
    )
    parser.add_argument("--print-only", action="store_true", help="Print subprocess commands without running them.")
    args = parser.parse_args()

    if args.control == "hand-arm" and args.hand != "right":
        parser.error("SO-ARM101 + zwhand currently supports --hand right only")
    if args.camera == "hybrid" and args.control != "hand-arm":
        parser.error("--camera hybrid requires --control hand-arm")
    if args.stage == "client" and args.camera not in {"rgbd", "hybrid"}:
        parser.error("--stage client is only valid with --camera rgbd or hybrid")
    if args.stage == "client" and args.rgbd_source != "remote":
        parser.error("--stage client requires --rgbd-source remote")
    if args.camera == "rgb" and args.rgbd_source != "remote":
        parser.error("--rgbd-source only applies to --camera rgbd or hybrid")
    if args.port is not None and not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    return args


def resolved_values(args: argparse.Namespace) -> tuple[int, str]:
    default_ports = {"rgb": 8080, "rgbd": 8081, "hybrid": 8082}
    port = args.port if args.port is not None else default_ports[args.camera]
    session = args.session or f"{args.camera}_{args.control.replace('-', '_')}"
    return port, session


def gateway_command(args: argparse.Namespace, port: int) -> list[str]:
    config = REPO_ROOT / "remote_camera_teleop" / "config" / f"zwhand_b06_{args.hand}_vector.yml"
    command = [
        sys.executable,
        str(SERVER),
        "--host",
        args.host,
        "--port",
        str(port),
        "--input-source",
        "realsense" if args.camera != "rgb" and args.rgbd_source == "server" else "browser",
        (
            "--rgb-only"
            if args.camera == "rgb"
            else "--rgbd-only"
            if args.camera == "rgbd"
            else "--hybrid-wrist-rgbd-hand-rgb"
        ),
        "--config-path",
        str(config),
        "--urdf-dir",
        str(REPO_ROOT),
        "--hand-type",
        args.hand.title(),
        "--finger-curl-open-ratio",
        str(args.finger_curl_open_ratio),
        "--finger-curl-closed-ratio",
        str(args.finger_curl_closed_ratio),
        "--finger-curl-gamma",
        str(args.finger_curl_gamma),
        "--finger-filter-alpha",
        str(args.finger_filter_alpha),
        "--finger-deadband-rad",
        str(args.finger_deadband_rad),
        "--finger-max-step-rad",
        str(args.finger_max_step_rad),
        "--finger-median-window",
        str(args.finger_median_window),
    ]
    if args.no_preview:
        command.append("--no-preview")
    if args.serial and args.camera != "rgb" and args.rgbd_source == "server":
        command.extend(("--realsense-serial", args.serial))
    if args.camera != "rgb" and args.rgbd_source == "server":
        command.extend(
            (
                "--realsense-width",
                str(args.width),
                "--realsense-height",
                str(args.height),
                "--realsense-fps",
                str(args.fps),
            )
        )
    return command


def simulation_command(args: argparse.Namespace, port: int, session: str) -> list[str]:
    script = HAND_SIM if args.control == "hand" else HAND_ARM_SIM
    command = [
        sys.executable,
        "-u",
        str(script),
        "--port",
        str(port),
        "--session",
        session,
        "--require-camera",
        args.camera,
    ]
    if args.control == "hand":
        command.extend(("--hand", args.hand))
    if args.display == "xpra":
        command.extend(("--rendering_mode", "performance"))
    elif args.display == "livestream":
        command.extend(("--headless", "--livestream", "2", "--rendering_mode", "performance"))
    else:
        command.append("--headless")
    if args.dry_run_seconds > 0:
        command.extend(("--dry-run-seconds", str(args.dry_run_seconds)))
    if args.device:
        command.extend(("--device", args.device))
    command.extend(args.sim_arg)
    return command


def client_command(args: argparse.Namespace, port: int, session: str) -> list[str]:
    server_url = args.server_url or f"ws://127.0.0.1:{port}/ws/realsense"
    command = [
        sys.executable,
        str(REALSENSE_CLIENT),
        "--server-url",
        server_url,
        "--session",
        session,
        "--width",
        str(args.width),
        "--height",
        str(args.height),
        "--fps",
        str(args.fps),
        "--jpeg-quality",
        str(args.jpeg_quality),
    ]
    if args.serial:
        command.extend(("--serial", args.serial))
    if args.list_devices:
        command.append("--list-devices")
    return command


def print_command(label: str, command: list[str]) -> None:
    print(f"[{label}] {shlex.join(command)}", flush=True)


def call_command(command: list[str], *, env: dict[str, str] | None = None) -> int:
    try:
        return subprocess.call(command, cwd=REPO_ROOT, env=env)
    except KeyboardInterrupt:
        return 130


def print_connection_help(args: argparse.Namespace, port: int, session: str) -> None:
    if args.camera == "rgb":
        print(f"[INPUT] Open http://127.0.0.1:{port}/?session={session} and click Start.", flush=True)
    elif args.rgbd_source == "remote":
        print(
            "[INPUT] On the RealSense computer run: "
            + shlex.join(
                [
                    "bash",
                    "scripts/run_teleop.sh",
                    "--camera",
                    args.camera,
                    "--control",
                    args.control,
                    "--stage",
                    "client",
                    "--port",
                    str(port),
                    "--session",
                    session,
                ]
            ),
            flush=True,
        )
        print(f"[PREVIEW] http://127.0.0.1:{port}/?session={session} (do not click Start).", flush=True)
    else:
        print(f"[PREVIEW] http://127.0.0.1:{port}/ (server-attached RealSense).", flush=True)


def wait_for_gateway(process: subprocess.Popen[bytes], port: int, timeout: float = 90.0) -> None:
    deadline = time.monotonic() + timeout
    health_url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() < deadline:
        return_code = process.poll()
        if return_code is not None:
            raise SystemExit(f"Gateway exited before becoming ready (exit code {return_code}).")
        try:
            with urllib.request.urlopen(health_url, timeout=1.0) as response:
                if response.status == 200:
                    return
        except Exception:
            time.sleep(0.25)
    raise SystemExit(f"Gateway did not become ready within {timeout:.0f}s: {health_url}")


def run() -> int:
    args = parse_args()
    port, session = resolved_values(args)
    gateway = gateway_command(args, port)
    simulation = simulation_command(args, port, session)
    client = client_command(args, port, session)

    if args.stage == "gateway":
        print_command("GATEWAY", gateway)
        print_connection_help(args, port, session)
        return 0 if args.print_only else call_command(gateway)
    if args.stage == "sim":
        print_command("SIM", simulation)
        return 0 if args.print_only else call_command(simulation, env=simulation_env(args))
    if args.stage == "client":
        print_command("CLIENT", client)
        return 0 if args.print_only else call_command(client)

    print_command("GATEWAY", gateway)
    print_command("SIM", simulation)
    print_connection_help(args, port, session)
    if args.print_only:
        return 0

    gateway_process = subprocess.Popen(gateway, cwd=REPO_ROOT)
    try:
        wait_for_gateway(gateway_process, port)
        return subprocess.call(simulation, cwd=REPO_ROOT, env=simulation_env(args))
    except KeyboardInterrupt:
        return 130
    finally:
        if gateway_process.poll() is None:
            gateway_process.terminate()
            try:
                gateway_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                gateway_process.kill()
                gateway_process.wait()


def simulation_env(args: argparse.Namespace) -> dict[str, str]:
    env = os.environ.copy()
    if args.display == "xpra":
        env.setdefault("DISPLAY", f":{args.display_number}")
    return env


if __name__ == "__main__":
    raise SystemExit(run())
