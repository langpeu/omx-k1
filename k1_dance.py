"""K1 Rev.1 (ROBOTIS AI Sapiens) dance kinematic replay in Isaac Sim 5.1.

Usage: source ~/omx_isaac51/gpu_env.sh && ~/omx_isaac51/env/bin/python k1_dance.py [dance1|dance2|squat] [--headless]
URDF/meshes/<motion>.csv come from github.com/ROBOTIS-GIT/ai_sapiens (sparse clone in ./ai_sapiens).
"""
import os
import sys

import numpy as np
from isaacsim import SimulationApp

app = SimulationApp({"headless": "--headless" in sys.argv})

import omni.kit.commands  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.prims import SingleArticulation  # noqa: E402
from isaacsim.core.utils.stage import add_reference_to_stage  # noqa: E402
from isaacsim.core.utils.viewports import set_camera_view  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DESC = f"{HERE}/ai_sapiens/ai_sapiens_description"
MOTION = next((a for a in sys.argv[1:] if not a.startswith("--")), "dance1")
CSV = f"{HERE}/ai_sapiens/ai_sapiens_sim2real/assets/k1/mimic/{MOTION}/params/{MOTION}.csv"
USD = f"{HERE}/usd/k1_rev1.usd"
FPS = 50  # ai_sapiens_sim2real/config/k1_config.yaml
# CSV has no header: columns = pos xyz, quat xyzw, then robot_joint_order from k1_config.yaml
JOINTS = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint",
]

# 1) URDF -> USD (once). package:// paths rewritten to the local clone.
if not os.path.exists(USD):
    os.makedirs(os.path.dirname(USD), exist_ok=True)
    src = open(f"{DESC}/urdf/k1_rev1/k1.urdf").read()
    urdf = f"{DESC}/urdf/k1_rev1/k1_abs.urdf"
    open(urdf, "w").write(src.replace("package://ai_sapiens_description/", f"{DESC}/"))
    _, cfg = omni.kit.commands.execute("URDFCreateImportConfig")
    cfg.merge_fixed_joints = False
    cfg.fix_base = False
    cfg.make_default_prim = True
    cfg.self_collision = False
    omni.kit.commands.execute("URDFParseAndImportFile", urdf_path=urdf, import_config=cfg, dest_path=USD)
    print(f"[k1] USD written: {USD}")

# 2) Scene
motion = np.loadtxt(CSV, delimiter=",")
assert motion.shape[1] == 7 + len(JOINTS), motion.shape

world = World(physics_dt=1.0 / FPS, rendering_dt=1.0 / FPS, stage_units_in_meters=1.0)
world.scene.add_default_ground_plane()
add_reference_to_stage(USD, "/World/K1")
robot = world.scene.add(SingleArticulation("/World/K1", name="k1"))
world.reset()
set_camera_view(eye=[2.2, 1.6, 1.3], target=[0.0, 0.0, 0.6])

print(f"[k1] dofs={robot.num_dof} running={app.is_running()}", flush=True)
idx = [robot.dof_names.index(j) for j in JOINTS]  # CSV joint column -> articulation dof index
zeros = np.zeros(robot.num_dof)

# 3) Kinematic replay: teleport root + joints every frame, loop forever.
frame = 0
while app.is_running():
    row = motion[frame]
    q = np.zeros(robot.num_dof)
    q[idx] = row[7:]
    robot.set_world_pose(position=row[:3], orientation=row[[6, 3, 4, 5]])  # xyzw -> wxyz
    robot.set_joint_positions(q)
    robot.set_joint_velocities(zeros)
    robot.set_linear_velocity(np.zeros(3))
    robot.set_angular_velocity(np.zeros(3))
    world.step(render=True)
    frame = (frame + 1) % len(motion)
    if "--headless" in sys.argv and frame == 0:
        print(f"[k1] one full dance loop OK, root z={robot.get_world_pose()[0][2]:.3f}", flush=True)
        break

app.close()
