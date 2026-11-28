# twist_body.py
# OP3 humanoid in MuJoCo: the robot stands in a crouch with its FEET PLANTED and twists its
# UPPER BODY to the RIGHT, then to the LEFT, again and again (starts with RIGHT).
# While twisting right the center of mass (COM) is shifted slightly LEFT (and the other way
# round when twisting left) so the robot does not tip over.
#
# How it works (the OP3 has no waist joint):
#   * Both hip_yaw joints get the SAME angle. With the feet fixed on the floor this turns the
#     whole body above the legs (torso, arms, head) = the upper-body twist.
#       hip_yaw  negative -> torso turns to the robot's RIGHT
#       hip_yaw  positive -> torso turns to the robot's LEFT
#   * hip_roll + ank_roll get the SAME value on both legs -> feet stay flat, body slides sideways
#       roll positive -> COM moves to the robot's LEFT
#       roll negative -> COM moves to the robot's RIGHT

import time, math
import mujoco, mujoco.viewer

model = mujoco.MjModel.from_xml_path("scene.xml")
data = mujoco.MjData(model)
dt = model.opt.timestep

def act(name):
    """Actuator id for a joint (actuators are named <joint>_act)."""
    return model.actuator(name + "_act").id

# ---------------- Settings (tested) ----------------
# --- Preset A (default): same speed as the fast walk. Small twist (about 8 degrees each way) ---
TWIST_SPEED = 4.0      # full cycles per second (one cycle = twist right + twist left)
TWIST = 0.8            # hip_yaw command in radians (the real twist is smaller at this speed)
ROLL = 0.04            # sideways COM shift in radians
ROLL_PHASE = 1.57      # timing of the COM shift (radians). Tuned so the COM really ends up on the
                       #   OPPOSITE side of the twist (the motors lag at high speed)
# --- Preset B: slower but a much bigger twist (about 20 degrees each way). To use it, replace
#     the four lines above with:
#       TWIST_SPEED = 2.0 ; TWIST = 0.4 ; ROLL = 0.04 ; ROLL_PHASE = 2.36
CROUCH = 0.5           # knee bend for a stable stance
START_HEIGHT = 0.28    # robot starts already crouched, dropped from just above the floor

FOOT_FRICTION = 2.0    # grippy feet so they do not slide while the body twists
FOOT_TORSION = 0.05    # resistance to the foot spinning on the floor

# ---------------- Make the feet grip the floor ----------------
FEET = [model.body("l_ank_roll_link").id, model.body("r_ank_roll_link").id]
for g in range(model.ngeom):
    if model.geom_bodyid[g] in FEET and model.geom_contype[g] > 0:
        model.geom_friction[g] = [FOOT_FRICTION, FOOT_TORSION, 0.0001]
        model.geom_condim[g] = 4            # 4 = also resist spinning (torsional friction)

def pose(yaw_cmd, roll_cmd):
    """Joint targets: crouch + same hip_yaw on both legs + same roll on both legs."""
    ctrl = {}
    for side, sign in (("l", 1), ("r", -1)):          # right leg joints are mirrored
        hip = -CROUCH / 2
        knee = CROUCH
        ankle = hip + knee                             # keeps the foot flat (correct sign for OP3)
        ctrl[f"{side}_hip_pitch"] = sign * hip
        ctrl[f"{side}_knee"] = sign * knee
        ctrl[f"{side}_ank_pitch"] = sign * ankle
        ctrl[f"{side}_hip_roll"] = roll_cmd
        ctrl[f"{side}_ank_roll"] = roll_cmd
        ctrl[f"{side}_hip_yaw"] = yaw_cmd
    return ctrl

def torso_yaw_deg(q):
    """Torso heading in degrees: negative = turned RIGHT, positive = turned LEFT."""
    w, x, y, z = q
    return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))

# ---------------- Start already crouched (no waiting) ----------------
for joint, angle in pose(0.0, 0.0).items():
    data.qpos[model.joint(joint).qposadr[0]] = angle
    data.ctrl[act(joint)] = angle
data.qpos[2] = START_HEIGHT
mujoco.mj_forward(model, data)

foot0 = None            # feet positions at t = 2 s, used to see if the feet slide
last_print = -1.0
yaw_lo, yaw_hi = 999.0, -999.0      # right / left peaks seen since the last print
com_lo, com_hi = 999.0, -999.0      # COM offset peaks (left = +) since the last print

with mujoco.viewer.launch_passive(model, data) as viewer:
    wall0 = time.time()
    while viewer.is_running():
        t = data.time

        # s > 0 -> twist RIGHT, s < 0 -> twist LEFT. sin() starts at 0 and goes positive, so the
        # first movement is to the RIGHT, then LEFT, and so on forever.
        s = math.sin(2 * math.pi * TWIST_SPEED * t)
        yaw_cmd = -TWIST * s                                         # right twist = negative hip_yaw
        roll_cmd = ROLL * math.sin(2 * math.pi * TWIST_SPEED * t + ROLL_PHASE)   # COM shift
        for joint, angle in pose(yaw_cmd, roll_cmd).items():
            data.ctrl[act(joint)] = angle

        mujoco.mj_step(model, data)
        viewer.sync()

        # Keep track of the peaks (the twist is faster than the print rate, so single samples
        # would be misleading)
        w = data.qpos[3:7]
        yaw = torso_yaw_deg(w)
        com_offset = (data.subtree_com[1][1] - (data.xpos[FEET[0]][1] + data.xpos[FEET[1]][1]) / 2) * 100
        yaw_lo, yaw_hi = min(yaw_lo, yaw), max(yaw_hi, yaw)
        com_lo, com_hi = min(com_lo, com_offset), max(com_hi, com_offset)

        # Debug output twice per second
        if t - last_print >= 0.5:
            last_print = t
            if foot0 is None and t >= 2.0:
                foot0 = [data.xpos[b][:2].copy() for b in FEET]
            slide = 0.0
            if foot0 is not None:
                slide = max(math.dist(data.xpos[b][:2], p) for b, p in zip(FEET, foot0)) * 100
            up = 1 - 2 * (w[1] ** 2 + w[2] ** 2)                     # 1.0 = upright
            print(f"[DEBUG] t={t:5.1f}s  twist: right peak={-yaw_lo:5.1f} deg, left peak={yaw_hi:5.1f} deg  "
                  f"COM: left peak={com_hi:+5.2f} cm, right peak={com_lo:+5.2f} cm  "
                  f"feet_slide={slide:4.1f} cm  upright={up:.2f}  {'FALLEN' if up < 0.6 else 'ok'}")
            yaw_lo, yaw_hi = 999.0, -999.0
            com_lo, com_hi = 999.0, -999.0

        # Run at real-time speed
        ahead = data.time - (time.time() - wall0)
        if ahead > 0:
            time.sleep(ahead)
