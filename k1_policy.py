"""K1 Rev.1 physics sim driven by the ROBOTIS ONNX policies (ai_sapiens_sim2real port).

Usage: source ~/omx_isaac51/gpu_env.sh && ~/omx_isaac51/env/bin/python k1_policy.py [dance1|dance2|squat|walk]
         [--cmd vx,vy,wz] [--headless] [--seconds N]
Xbox pad: left stick = walk x/y, right stick x = turn, A = dance1, B = dance2, X = squat, Y = walk (stand).
A dance ends -> back to walk (like on_complete: Velocity in k1_config.yaml).
Observation/action layout mirrors ai_sapiens_sim2real/src/observation/observations.cpp.
"""
import argparse
import os

import numpy as np
import yaml
from isaacsim import SimulationApp

ap = argparse.ArgumentParser()
ap.add_argument("mode", nargs="?", default="dance1", choices=["dance1", "dance2", "squat", "walk"])
ap.add_argument("--cmd", default=None, help="fixed walk command vx,vy,wz (no gamepad)")
ap.add_argument("--headless", action="store_true")
ap.add_argument("--seconds", type=float, default=0.0, help="stop after N sim seconds (0 = forever)")
ap.add_argument("--shot", default=None, help="save a PNG of the scene at --shot-at seconds, then exit")
ap.add_argument("--shot-at", type=float, default=3.0)
args = ap.parse_args()
app = SimulationApp({"headless": args.headless})

import onnxruntime as ort  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.prims import SingleArticulation  # noqa: E402
from isaacsim.core.utils.stage import add_reference_to_stage  # noqa: E402
from isaacsim.core.utils.types import ArticulationAction  # noqa: E402
from isaacsim.core.utils.viewports import set_camera_view  # noqa: E402
from scipy.spatial.transform import Rotation as R  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = f"{HERE}/ai_sapiens/ai_sapiens_sim2real/assets/k1"
USD = f"{HERE}/usd/k1_rev1.usd"  # made by k1_dance.py
STEP_DT, DECIMATION = 0.02, 4  # policy 50 Hz, physics 200 Hz
CSV_JOINTS = [  # robot_joint_order (k1_config.yaml) = CSV column order
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint", "waist_yaw_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint",
]
# armature from cyclo_lab K1_rev1.py (QC080 hips/knees, 0.01 ankles/waist, QC060 arms)
ARMATURE = {"hip": 0.01936542, "knee": 0.01936542, "ankle": 0.01, "waist": 0.01}
ARM_ARMATURE = 0.00564892


def quat(q_wxyz):
    return R.from_quat([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]])


def yaw_only(rot):
    return R.from_euler("z", rot.as_euler("ZYX")[0])


class Policy:
    def __init__(self, name):
        sub = "locomotion/velocity/walk_default" if name == "walk" else f"mimic/{name}"
        cfg = yaml.safe_load(open(f"{ASSETS}/{sub}/params/sim2real.yaml"))
        self.name = name
        self.joints = cfg["policy_joints"]
        props = cfg["joint_properties"]
        self.default = np.array([props[j]["default_position"] for j in self.joints], np.float32)
        self.kp = np.array([props[j]["stiffness"] for j in self.joints], np.float32)
        self.kd = np.array([props[j]["damping"] for j in self.joints], np.float32)
        act = cfg["actions"]["joint_pos"]
        self.scale = np.array(act["scale"], np.float32)
        self.offset = np.array(act["offset"], np.float32)
        self.terms = cfg["observations"]  # dict keeps YAML order
        self.session = ort.InferenceSession(f"{ASSETS}/{sub}/exported/policy.onnx")
        self.hist = {}
        self.last_action = np.zeros(len(self.joints), np.float32)
        if name != "walk":
            m = np.loadtxt(f"{ASSETS}/{sub}/params/{name}.csv", delimiter=",", dtype=np.float32)
            col = [CSV_JOINTS.index(j) for j in self.joints]
            self.ref_quat = m[:, 3:7]  # xyzw
            self.ref_q = m[:, 7:][:, col]  # policy order
            self.ref_dq = np.gradient(self.ref_q, STEP_DT, axis=0)  # central derivative
            self.waist = self.joints.index("waist_yaw_joint")

    def ref_torso(self, i):
        return R.from_quat(self.ref_quat[i]) * R.from_euler("z", self.ref_q[i, self.waist])

    def act(self, obs_terms):
        parts = []
        for name, t in self.terms.items():
            v = np.asarray(obs_terms[name], np.float32) * np.asarray(t["scale"], np.float32)
            h = t.get("history_length", 1)
            buf = self.hist.setdefault(name, [v] * h)  # first sample fills history
            buf.append(v)
            del buf[0]
            parts += buf  # per term, oldest -> newest
        obs = np.concatenate(parts)[None]
        raw = self.session.run(None, {"obs": obs})[0][0]
        if self.name == "walk":
            raw = np.clip(raw, -5.0, 5.0)  # raw_clip
        self.last_action = raw
        return self.offset + self.scale * raw


class Gamepad:
    """pygame joystick, Xbox layout on Linux (xpad): axes 0/1 left stick, 3 right stick x."""

    def __init__(self):
        self.js = None
        try:
            import pygame

            pygame.init()
            pygame.joystick.init()
            if pygame.joystick.get_count():
                self.js = pygame.joystick.Joystick(0)
                self.pg = pygame
                print(f"[k1] gamepad: {self.js.get_name()}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[k1] gamepad unavailable: {e}", flush=True)
        if self.js is None:
            print("[k1] no gamepad found -> walk command fixed (use --cmd)", flush=True)
        self.prev = [0] * 4

    def read(self):
        """Returns (vx, vy, wz) in policy ranges and a newly pressed mode name or None."""
        if self.js is None:
            return None, None
        self.pg.event.pump()
        dz = lambda a: 0.0 if abs(a) < 0.12 else a  # noqa: E731
        lx, ly, rx = dz(self.js.get_axis(0)), dz(self.js.get_axis(1)), dz(self.js.get_axis(3))
        vx = -ly * (1.0 if ly < 0 else 0.5)  # ranges: lin_vel_x [-0.5, 1.0]
        cmd = np.array([vx, -lx * 0.3, -rx * 1.0], np.float32)
        pressed = None
        for b, mode in enumerate(["dance1", "dance2", "squat", "walk"]):  # A B X Y
            now = self.js.get_button(b)
            if now and not self.prev[b]:
                pressed = mode
            self.prev[b] = now
        return cmd, pressed


# ---- scene
world = World(physics_dt=STEP_DT / DECIMATION, rendering_dt=STEP_DT, stage_units_in_meters=1.0)
# Isaac's default ground is friction 0.5 / restitution 0.8 (bouncy); match training instead
world.scene.add_default_ground_plane(static_friction=1.0, dynamic_friction=1.0, restitution=0.0)
add_reference_to_stage(USD, "/World/K1")
import omni.usd  # noqa: E402
from isaacsim.core.api.materials import PhysicsMaterial  # noqa: E402
from pxr import Sdf, UsdPhysics, UsdShade  # noqa: E402

stage = omni.usd.get_context().get_stage()
# Contact setup of cyclo_lab K1 flat training: robot friction 0.8/0.6, ground 1.0 with "multiply"
foot_mat = PhysicsMaterial("/World/Materials/k1", static_friction=0.8, dynamic_friction=0.6, restitution=0.0)
for prim in stage.Traverse():
    # URDF importer makes "acceleration" drives; real servos (and the policy's training) are torque PD
    if prim.HasAttribute("drive:angular:physics:type"):
        prim.GetAttribute("drive:angular:physics:type").Set("force")
    path = str(prim.GetPath())
    if path.startswith("/World/defaultGroundPlane") and prim.HasAPI(UsdPhysics.MaterialAPI):
        prim.CreateAttribute("physxMaterial:frictionCombineMode", Sdf.ValueTypeNames.Token).Set("multiply")
        prim.CreateAttribute("physxMaterial:restitutionCombineMode", Sdf.ValueTypeNames.Token).Set("multiply")
    if path.startswith("/World/K1") and prim.HasAPI(UsdPhysics.CollisionAPI):
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(foot_mat.material, UsdShade.Tokens.weakerThanDescendants, "physics")
robot = world.scene.add(SingleArticulation("/World/K1", name="k1"))
world.reset()
# cyclo_lab K1_rev1.py articulation props
robot.set_solver_position_iteration_count(8)
robot.set_solver_velocity_iteration_count(4)
robot.set_enabled_self_collisions(True)
view = robot._articulation_view
dof = robot.dof_names
arm = np.array([ARM_ARMATURE if any(k in n for k in ("shoulder", "elbow", "wrist")) else
                next(v for k, v in ARMATURE.items() if k in n) for n in dof], np.float32)
view.set_armatures(arm[None])

policies = {}
pad = Gamepad()
fixed_cmd = np.array([float(x) for x in args.cmd.split(",")], np.float32) if args.cmd else np.zeros(3, np.float32)


def torso_world():
    q = robot.get_joint_positions()
    return quat(robot.get_world_pose()[1]) * R.from_euler("z", q[dof.index("waist_yaw_joint")])


def enter(mode):
    """Switch policy: gains, history reset, heading alignment (MimicPolicyRuntime::on_enter)."""
    p = policies.setdefault(mode, Policy(mode))
    p.hist.clear()
    p.last_action[:] = 0
    p.t = 0
    p.idx = [dof.index(j) for j in p.joints]
    kp, kd = np.zeros(len(dof), np.float32), np.zeros(len(dof), np.float32)
    kp[p.idx], kd[p.idx] = p.kp, p.kd
    view.set_gains(kps=kp[None], kds=kd[None])
    if mode != "walk":
        p.init = yaw_only(torso_world() * p.ref_torso(0).inv())
    print(f"[k1] mode -> {mode}", flush=True)
    return p


# start pose: first motion frame for a dance, policy default for walk
first = Policy(args.mode)
start_q = np.zeros(len(dof), np.float32)
start_q[[dof.index(j) for j in first.joints]] = first.ref_q[0] if args.mode != "walk" else first.default
robot.set_world_pose(position=np.array([0.0, 0.0, 0.80]),
                     orientation=np.array([1.0, 0, 0, 0]) if args.mode == "walk" else
                     np.roll(first.ref_quat[0], 1))
robot.set_joint_positions(start_q)
robot.apply_action(ArticulationAction(joint_positions=start_q))
policies[args.mode] = first
pol = enter(args.mode)
set_camera_view(eye=[2.4, 1.8, 1.4], target=[0.0, 0.0, 0.6])
if args.shot:
    import omni.replicator.core as rep

    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb.attach([rep.create.render_product("/OmniverseKit_Persp", (1600, 900))])
if os.environ.get("K1_DBG"):
    import omni.usd
    st = omni.usd.get_context().get_stage()
    print("[k1] masses", np.round(view.get_body_masses()[0], 2), "sum", view.get_body_masses()[0].sum(), flush=True)
    print("[k1] bodies", view.body_names, flush=True)
    for prim in st.Traverse():
        if prim.GetName() in ("left_knee_joint", "waist_yaw_joint"):
            print("[k1] joint", prim.GetPath(), {a.GetName(): a.Get() for a in prim.GetAttributes()
                  if "drive" in a.GetName() or "armature" in a.GetName()}, flush=True)
        if prim.GetName() == "K1" or prim.HasAPI("PhysicsArticulationRootAPI"):
            print("[k1] prim", prim.GetPath(), prim.GetAppliedSchemas(), flush=True)
if os.environ.get("K1_DBG"):
    kps, kds = view.get_gains()
    print("[k1] dof", dof, flush=True)
    print("[k1] kp", np.round(kps[0], 1), "kd", np.round(kds[0], 2), flush=True)
    print("[k1] maxeff", np.round(view.get_max_efforts()[0], 1), flush=True)
    print("[k1] root pose", robot.get_world_pose(), flush=True)

step = 0
fell = False
while app.is_running():
    cmd, pressed = pad.read()
    if pressed and pressed != pol.name:
        pol = enter(pressed)
    if cmd is None or args.cmd:  # --cmd overrides the sticks
        cmd = fixed_cmd
    if os.environ.get("K1_STRESS") and step % 50 == 0:  # test: jump to a random command every 1 s
        rng = getattr(pad, "rng", None) or np.random.default_rng(int(os.environ["K1_STRESS"]))
        pad.rng = rng
        fixed_cmd = rng.uniform([-0.5, -0.3, -1.0], [1.0, 0.3, 1.0]).astype(np.float32)
    if os.environ.get("K1_STRESS"):
        cmd = fixed_cmd

    q, dq = robot.get_joint_positions(), robot.get_joint_velocities()
    pos, q_wxyz = robot.get_world_pose()
    rot = quat(q_wxyz)
    obs = {
        "base_ang_vel": rot.inv().apply(robot.get_angular_velocity()),
        "projected_gravity": rot.inv().apply([0.0, 0.0, -1.0]),
        "velocity_commands": cmd,
        "joint_pos_rel": q[pol.idx] - pol.default,
        "joint_vel_rel": dq[pol.idx],
        "last_action": pol.last_action,
    }
    if pol.name != "walk":
        i = min(pol.t, len(pol.ref_q) - 1)
        obs["motion_command"] = np.concatenate([pol.ref_q[i], pol.ref_dq[i]])
        rel = (pol.init * pol.ref_torso(i)).inv() * torso_world()
        m = rel.as_matrix().T
        obs["motion_anchor_ori_b"] = [m[0, 0], m[0, 1], m[1, 0], m[1, 1], m[2, 0], m[2, 1]]

    target = np.array(q, np.float32)
    target[pol.idx] = pol.default if os.environ.get("K1_NOPOLICY") else pol.act(obs)
    robot.apply_action(ArticulationAction(joint_positions=target))
    for k in range(DECIMATION):
        world.step(render=(k == DECIMATION - 1) and not args.headless)

    pol.t += 1
    step += 1
    if pol.name != "walk" and pol.t >= len(pol.ref_q):
        pol = enter("walk")  # on_complete: Velocity
    if obs["projected_gravity"][2] > -0.5 and not fell:  # torso tilted > 60 deg (squat goes low on purpose)
        fell = True
        print(f"[k1] FELL at t={step * STEP_DT:.2f}s", flush=True)
    if step % 50 == 0 and args.headless:
        print(f"[k1] t={step * STEP_DT:.1f}s mode={pol.name} pos=({pos[0]:.2f},{pos[1]:.2f},{pos[2]:.2f})",
              flush=True)
    if args.seconds and step * STEP_DT >= args.seconds:
        break
    if args.shot and step * STEP_DT >= args.shot_at:
        from PIL import Image

        for _ in range(30):  # let RTX accumulate; physics is not stepped here
            world.render()
        Image.fromarray(rgb.get_data()[..., :3]).save(args.shot)
        print(f"[k1] saved {args.shot} at t={step * STEP_DT:.2f}s", flush=True)
        break

app.close()
