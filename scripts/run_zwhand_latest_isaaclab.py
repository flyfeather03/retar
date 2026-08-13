from __future__ import annotations

"""Visualize zwhand_b06 in IsaacLab and drive it from remote_camera_teleop /latest.

Example:
    ./isaaclab.sh -p "$RETAR_ROOT/scripts/run_zwhand_latest_isaaclab.py" --headless --livestream 2
"""

import argparse
import json
import sys
import time
import urllib.request
import urllib.parse
from pathlib import Path

from isaaclab.app import AppLauncher
from zwhand_urdf import make_isaac_urdf


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from remote_camera_teleop.source_mode import CAMERA_MODES, payload_matches_camera

DEFAULT_URDFS = {
    "right": REPO_ROOT / "zwhand_b06_right" / "urdf" / "zwhand_b06_right.urdf",
    "left": REPO_ROOT / "zwhand_b06_left" / "urdf" / "zwhand_b06_left.urdf",
}
DEFAULT_ENDPOINT = "http://127.0.0.1:8080/latest"


parser = argparse.ArgumentParser(description="Drive zwhand_b06 in IsaacLab from remote_camera_teleop /latest.")
parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT, help="remote_camera_teleop /latest URL.")
parser.add_argument("--port", type=int, default=None, help="Override the teleop endpoint port.")
parser.add_argument("--session", default=None, help="Camera session used by /latest.")
parser.add_argument(
    "--require-camera",
    choices=CAMERA_MODES,
    default="any",
    help="Only accept packets from this camera mode.",
)
parser.add_argument("--hand", choices=("right", "left"), default="right", help="Hand model to visualize.")
parser.add_argument("--urdf", type=Path, default=None, help="Override the URDF selected by --hand.")
parser.add_argument("--hz", type=float, default=60.0, help="Simulation/control update rate.")
parser.add_argument("--scale", type=float, default=1.0, help="Visual/import scale.")
parser.add_argument("--prim-path", default="/World/ZwHand", help="Robot prim path.")
parser.add_argument("--dry-run-seconds", type=float, default=0.0, help="Exit after N seconds; 0 means run until closed.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if args_cli.port is not None:
    endpoint_parts = urllib.parse.urlsplit(args_cli.endpoint)
    endpoint_host = endpoint_parts.hostname or "127.0.0.1"
    endpoint_netloc = f"{endpoint_host}:{args_cli.port}"
    args_cli.endpoint = urllib.parse.urlunsplit(
        (endpoint_parts.scheme, endpoint_netloc, endpoint_parts.path, endpoint_parts.query, endpoint_parts.fragment)
    )
if args_cli.session:
    separator = "&" if "?" in args_cli.endpoint else "?"
    args_cli.endpoint = f"{args_cli.endpoint}{separator}session={urllib.parse.quote(args_cli.session)}"

if args_cli.urdf is None:
    args_cli.urdf = DEFAULT_URDFS[args_cli.hand]


app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.actuators import ImplicitActuatorCfg  # noqa: E402
from isaaclab.assets import Articulation  # noqa: E402
from isaaclab.assets.articulation import ArticulationCfg  # noqa: E402
from isaaclab.sim import SimulationContext  # noqa: E402


def fetch_latest(
    endpoint: str,
    timeout: float = 0.03,
    *,
    required_camera: str = "any",
) -> dict | None:
    try:
        with urllib.request.urlopen(endpoint, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception:
        return None
    return payload if payload_matches_camera(payload, required_camera) else None


def create_robot(urdf_path: Path, prim_path: str, scale: float) -> Articulation:
    isaac_urdf = make_isaac_urdf(urdf_path)
    print(f"[INFO] Using Isaac URDF: {isaac_urdf}")

    cfg = ArticulationCfg(
        prim_path=prim_path,
        spawn=sim_utils.UrdfFileCfg(
            asset_path=str(isaac_urdf),
            usd_dir=str(REPO_ROOT / "generated" / "isaaclab"),
            usd_file_name=f"{isaac_urdf.stem}.usd",
            fix_base=True,
            scale=(scale, scale, scale),
            activate_contact_sensors=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,
                retain_accelerations=False,
                max_depenetration_velocity=1000.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=0,
                sleep_threshold=0.005,
                stabilization_threshold=0.0005,
            ),
            joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
                gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=8.0, damping=0.2)
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.5),
            rot=(0.7071, 0.0, 0.0, 0.7071),
            joint_pos={".*": 0.0},
        ),
        actuators={
            "fingers": ImplicitActuatorCfg(
                joint_names_expr=[".*"],
                effort_limit_sim=5.0,
                velocity_limit_sim=20.0,
                stiffness=8.0,
                damping=0.2,
                friction=0.01,
            )
        },
        soft_joint_pos_limit_factor=1.0,
    )
    return Articulation(cfg)


def run() -> None:
    sim_dt = 1.0 / args_cli.hz
    sim = SimulationContext(sim_utils.SimulationCfg(dt=sim_dt, device=args_cli.device, log_dir=str(REPO_ROOT / "logs" / "isaaclab")))
    sim.set_camera_view(eye=[0.18, -0.38, 0.82], target=[0.0, 0.0, 0.48])

    sim_utils.GroundPlaneCfg(size=(2.0, 2.0), color=(0.08, 0.09, 0.10)).func("/World/defaultGroundPlane", sim_utils.GroundPlaneCfg())
    sim_utils.DomeLightCfg(intensity=2500.0, color=(0.8, 0.8, 0.8)).func("/World/Light", sim_utils.DomeLightCfg())

    robot = create_robot(args_cli.urdf, args_cli.prim_path, args_cli.scale)
    sim.reset()

    print("[INFO] IsaacLab zwhand viewer is ready.")
    print(f"[INFO] Hand model: {args_cli.hand} ({args_cli.urdf})")
    print(f"[INFO] Reading qpos from: {args_cli.endpoint}")
    print(f"[INFO] Isaac joint order: {robot.joint_names}")

    joint_name_to_id = {name: idx for idx, name in enumerate(robot.joint_names)}
    target = robot.data.default_joint_pos.clone()
    last_frame_id = -1
    start_time = time.monotonic()
    last_wait_log = 0.0

    while simulation_app.is_running():
        if args_cli.dry_run_seconds > 0.0 and time.monotonic() - start_time > args_cli.dry_run_seconds:
            print("[INFO] Dry run complete.")
            break

        payload = fetch_latest(
            args_cli.endpoint,
            required_camera=args_cli.require_camera,
        )
        has_qpos = (
            payload is not None
            and payload.get("hand_detected")
            and payload.get("qpos") is not None
        )
        if has_qpos and payload.get("frame_id", -1) != last_frame_id:
            last_frame_id = payload["frame_id"]
            qpos_by_name = payload.get("qpos_by_name") or dict(zip(payload["joint_names"], payload["qpos"]))
            for joint_name, value in qpos_by_name.items():
                joint_id = joint_name_to_id.get(joint_name)
                if joint_id is not None:
                    target[:, joint_id] = float(value)
        elif payload is not None and time.monotonic() - last_wait_log >= 2.0:
            input_info = payload.get("input") or {}
            print(
                "[INFO] Waiting for qpos: "
                f"status={payload.get('status')} "
                f"source={input_info.get('source')} "
                f"session={payload.get('session')}"
            )
            last_wait_log = time.monotonic()

        robot.set_joint_position_target(target)
        robot.write_data_to_sim()
        sim.step()
        robot.update(sim_dt)

    sim.stop()



if __name__ == "__main__":
    try:
        run()
    finally:
        simulation_app.close()
