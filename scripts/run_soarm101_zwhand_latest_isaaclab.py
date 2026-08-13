from __future__ import annotations

"""Drive a SO-ARM101 arm and zwhand hand from remote_camera_teleop /latest.

SO-ARM101 tracks the wrist target with Differential IK. By default the zwhand
root is mounted in the arm's gripper frame, while its finger joints follow
dex-retargeting qpos.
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

DEFAULT_URDF = REPO_ROOT / "zwhand_b06_right" / "urdf" / "zwhand_b06_right.urdf"
DEFAULT_ARM_URDF = REPO_ROOT / "third_party" / "so_arm101" / "so101_new_calib.urdf"
DEFAULT_ENDPOINT = "http://127.0.0.1:8080/latest"

parser = argparse.ArgumentParser(description="Drive SO-ARM101 + zwhand from remote_camera_teleop /latest.")
parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
parser.add_argument("--port", type=int, default=None, help="Override the teleop endpoint port.")
parser.add_argument("--session", default=None, help="Camera session used by /latest.")
parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
parser.add_argument("--arm-urdf", type=Path, default=DEFAULT_ARM_URDF)
parser.add_argument(
    "--require-camera",
    choices=CAMERA_MODES,
    default="any",
    help="Only accept packets from this camera mode.",
)
parser.add_argument("--hz", type=float, default=60.0)
parser.add_argument("--scale", type=float, default=1.0)
parser.add_argument(
    "--hand-offset",
    nargs=3,
    type=float,
    default=(0.0, 0.0, 0.0),
    help="zwhand root offset in the selected anchor frame, meters.",
)
parser.add_argument(
    "--hand-mount-rpy",
    nargs=3,
    type=float,
    default=(0.0, 0.0, 0.0),
    help="zwhand root rotation relative to the selected anchor frame, radians.",
)
parser.add_argument(
    "--hand-anchor",
    choices=("ee", "target"),
    default="ee",
    help="Attach zwhand root to the SO-ARM101 end effector, or directly to the wrist target.",
)
parser.add_argument(
    "--show-soarm-gripper",
    action="store_true",
    help="Keep the stock SO-ARM101 gripper visible. By default its visual prims are hidden.",
)
parser.add_argument("--dry-run-seconds", type=float, default=0.0)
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

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.actuators import ImplicitActuatorCfg  # noqa: E402
from isaaclab.assets import Articulation  # noqa: E402
from isaaclab.assets.articulation import ArticulationCfg  # noqa: E402
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg  # noqa: E402
from isaaclab.sim import SimulationContext  # noqa: E402
from isaaclab.utils.math import quat_apply, quat_from_euler_xyz, quat_mul, subtract_frame_transforms  # noqa: E402
from pxr import UsdGeom  # noqa: E402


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
    if not payload.get("hand_detected") or payload.get("qpos") is None:
        return None
    return payload if payload_matches_camera(payload, required_camera) else None


def create_zwhand(urdf_path: Path, scale: float) -> Articulation:
    isaac_urdf = make_isaac_urdf(urdf_path)
    print(f"[INFO] Using Isaac URDF: {isaac_urdf}")
    cfg = ArticulationCfg(
        prim_path="/World/ZwHand",
        spawn=sim_utils.UrdfFileCfg(
            asset_path=str(isaac_urdf),
            usd_dir=str(REPO_ROOT / "generated" / "isaaclab"),
            usd_file_name=f"{isaac_urdf.stem}.usd",
            fix_base=False,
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
            pos=(0.48, 0.0, 0.42),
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


def create_soarm101(urdf_path: Path) -> Articulation:
    if not urdf_path.exists():
        raise FileNotFoundError(
            f"SO-ARM101 URDF not found: {urdf_path}. Run scripts/fetch_soarm101_assets.sh first."
        )
    cfg = ArticulationCfg(
        prim_path="/World/SOArm101",
        spawn=sim_utils.UrdfFileCfg(
            asset_path=str(urdf_path),
            usd_dir=str(REPO_ROOT / "generated" / "isaaclab"),
            usd_file_name="so101_new_calib.usd",
            fix_base=True,
            activate_contact_sensors=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,
                retain_accelerations=False,
                max_depenetration_velocity=5.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=2,
                sleep_threshold=0.005,
                stabilization_threshold=0.0005,
            ),
            joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
                gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
                    stiffness=40.0, damping=4.0
                )
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.0),
            joint_pos={".*": 0.0},
        ),
        actuators={
            "arm": ImplicitActuatorCfg(
                joint_names_expr=[
                    "shoulder_pan",
                    "shoulder_lift",
                    "elbow_flex",
                    "wrist_flex",
                    "wrist_roll",
                ],
                effort_limit_sim=10.0,
                velocity_limit_sim=4.0,
                stiffness=40.0,
                damping=4.0,
                friction=0.01,
            ),
            "gripper": ImplicitActuatorCfg(
                joint_names_expr=["gripper"],
                effort_limit_sim=5.0,
                velocity_limit_sim=2.0,
                stiffness=20.0,
                damping=2.0,
                friction=0.01,
            ),
        },
        soft_joint_pos_limit_factor=0.95,
    )
    return Articulation(cfg)


def hide_soarm_gripper_visuals() -> None:
    """Hide the stock gripper so zwhand visually replaces it."""
    stage = sim_utils.get_current_stage()
    name_tokens = ("gripper_link", "moving_jaw_so101_v1_link")
    for prim in stage.Traverse():
        if not prim.GetPath().pathString.startswith("/World/SOArm101"):
            continue
        if any(token in prim.GetName() for token in name_tokens):
            imageable = UsdGeom.Imageable(prim)
            if imageable:
                imageable.MakeInvisible()


def payload_target_pos(payload: dict | None, fallback: torch.Tensor, device: str) -> torch.Tensor:
    if payload is None:
        return fallback
    wrist = payload.get("wrist") or {}
    target = wrist.get("target_pos")
    if target is None:
        return fallback
    return torch.tensor(target, dtype=torch.float32, device=device).unsqueeze(0)


def run() -> None:
    sim_dt = 1.0 / args_cli.hz
    sim = SimulationContext(sim_utils.SimulationCfg(dt=sim_dt, device=args_cli.device, log_dir=str(REPO_ROOT / "logs" / "isaaclab")))
    sim.set_camera_view(eye=[1.25, -1.15, 1.25], target=[0.45, 0.0, 0.45])

    ground_cfg = sim_utils.GroundPlaneCfg(size=(3.0, 3.0), color=(0.08, 0.09, 0.10))
    ground_cfg.func("/World/defaultGroundPlane", ground_cfg)
    light_cfg = sim_utils.DomeLightCfg(intensity=2800.0, color=(0.8, 0.8, 0.8))
    light_cfg.func("/World/Light", light_cfg)

    soarm = create_soarm101(args_cli.arm_urdf)
    zwhand = create_zwhand(args_cli.urdf, args_cli.scale)
    sim.reset()

    arm_joint_names = [
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
        "wrist_flex",
        "wrist_roll",
    ]
    arm_joint_ids = [soarm.joint_names.index(name) for name in arm_joint_names]
    ee_body_name = "gripper_link"
    ee_body_id = soarm.body_names.index(ee_body_name)
    ee_jacobi_id = ee_body_id - 1 if soarm.is_fixed_base else ee_body_id

    ik_cfg = DifferentialIKControllerCfg(
        command_type="position",
        use_relative_mode=False,
        ik_method="dls",
        ik_params={"lambda_val": 0.05},
    )
    ik = DifferentialIKController(ik_cfg, num_envs=1, device=sim.device)

    qpos_target = zwhand.data.default_joint_pos.clone()
    zwhand_joint_to_id = {name: idx for idx, name in enumerate(zwhand.joint_names)}
    hand_offset = torch.tensor(args_cli.hand_offset, dtype=torch.float32, device=sim.device).unsqueeze(0)
    hand_mount_rpy = torch.tensor(args_cli.hand_mount_rpy, dtype=torch.float32, device=sim.device)
    hand_mount_quat = quat_from_euler_xyz(
        hand_mount_rpy[0:1],
        hand_mount_rpy[1:2],
        hand_mount_rpy[2:3],
    )
    target_w = soarm.data.body_pose_w[:, ee_body_id, 0:3].clone()
    target_anchor_quat = torch.tensor([[0.7071, 0.0, 0.0, 0.7071]], dtype=torch.float32, device=sim.device)
    last_frame_id = -1
    start_time = time.monotonic()

    if not args_cli.show_soarm_gripper:
        hide_soarm_gripper_visuals()

    print("[INFO] SO-ARM101 + zwhand wrist tracking is ready.")
    print(f"[INFO] Reading /latest from: {args_cli.endpoint}")
    print(f"[INFO] SO-ARM101 EE body: {ee_body_name}, arm joints: {arm_joint_names}")
    print(f"[INFO] zwhand joints: {zwhand.joint_names}")

    while simulation_app.is_running():
        if args_cli.dry_run_seconds > 0.0 and time.monotonic() - start_time > args_cli.dry_run_seconds:
            print("[INFO] Dry run complete.")
            break

        payload = fetch_latest(args_cli.endpoint, required_camera=args_cli.require_camera)
        # A missing or stale detection holds the previous safe command instead of
        # snapping the arm back to a hard-coded fallback pose.
        target_w = payload_target_pos(payload, target_w, sim.device)

        if payload is not None and payload.get("frame_id", -1) != last_frame_id:
            last_frame_id = payload["frame_id"]
            qpos_by_name = payload.get("qpos_by_name") or dict(zip(payload["joint_names"], payload["qpos"]))
            for joint_name, value in qpos_by_name.items():
                joint_id = zwhand_joint_to_id.get(joint_name)
                if joint_id is not None:
                    qpos_target[:, joint_id] = float(value)

        root_pose_w = soarm.data.root_pose_w
        target_b, _ = subtract_frame_transforms(
            root_pose_w[:, 0:3], root_pose_w[:, 3:7], target_w, target_anchor_quat
        )
        ee_pose_w = soarm.data.body_pose_w[:, ee_body_id]
        ee_pos_b, ee_quat_b = subtract_frame_transforms(
            root_pose_w[:, 0:3], root_pose_w[:, 3:7], ee_pose_w[:, 0:3], ee_pose_w[:, 3:7]
        )
        ik.set_command(target_b, ee_quat=ee_quat_b)
        jacobian = soarm.root_physx_view.get_jacobians()[:, ee_jacobi_id, :, arm_joint_ids]
        arm_joint_pos = soarm.data.joint_pos[:, arm_joint_ids]
        arm_joint_pos_des = ik.compute(ee_pos_b, ee_quat_b, jacobian, arm_joint_pos)

        soarm.set_joint_position_target(arm_joint_pos_des, joint_ids=arm_joint_ids)
        # Do not write joint state every frame: that teleports the fingers and
        # causes visible chatter. Let the actuator track the filtered target.
        zwhand.set_joint_position_target(qpos_target)
        if args_cli.hand_anchor == "ee":
            anchor_pos_w = ee_pose_w[:, 0:3]
            anchor_quat_w = ee_pose_w[:, 3:7]
        else:
            anchor_pos_w = target_w
            anchor_quat_w = target_anchor_quat
        hand_pos_w = anchor_pos_w + quat_apply(anchor_quat_w, hand_offset)
        hand_quat_w = quat_mul(anchor_quat_w, hand_mount_quat)
        zwhand.write_root_pose_to_sim(torch.cat((hand_pos_w, hand_quat_w), dim=1))
        zwhand.write_root_velocity_to_sim(torch.zeros((1, 6), dtype=torch.float32, device=sim.device))

        soarm.write_data_to_sim()
        zwhand.write_data_to_sim()
        sim.step()
        soarm.update(sim_dt)
        zwhand.update(sim_dt)

    sim.stop()


if __name__ == "__main__":
    try:
        run()
    finally:
        simulation_app.close()
