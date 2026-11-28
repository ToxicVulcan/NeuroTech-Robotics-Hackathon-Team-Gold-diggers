# twist_big.py   (based on twist_body.py - the original file is not changed)
# OP3 humanoid in MuJoCo: the robot stands in a crouch with its FEET PLANTED and twists its
# UPPER BODY fast: about 54 degrees to the RIGHT, then LEFT, again and again (starts with RIGHT).
# One full right-left cycle takes 1.2 s (the slow version took 12 s).
#
# Why not 90 degrees with the feet planted?
#   Tested in the simulator: at about 58 degrees the left and right hip motor brackets
#   (hip_roll_link / hip_pitch_link) hit each other inside the pelvis. Past that the motors
#   push at full force, the feet get twisted on the floor and the robot only reaches ~77-86
#   degrees with the feet sliding. Wider feet or a lower crouch do not help (still ~57 degrees).
#   So about 55 degrees is the biggest clean twist (no parts touching, feet do not slide).
#
# Why twist_body.py alone cannot do big twists:
#   pose() gives both hip_yaw joints the same angle. That is fine for small twists, but the two
#   hips are 7 cm apart, so when the torso turns far the hips move around in a circle and
#   are no longer above the feet. The legs then have to lean (roll + pitch) as well, otherwise
#   the feet are dragged and slide.
# What this file adds:
#   * leg_ik(): works out all 6 leg joint angles so each foot stays EXACTLY where it was on the
#     floor while the torso turns around the point between the feet (same sign rules as pose()).
#   * twist_pose(): crouch + upper-body twist of any angle, built on leg_ik().
#   * A smooth twist motion with a short hold at full twist (fast twists make the motors lag).
#   Signs kept from twist_body.py:  negative twist = torso turns RIGHT, positive = LEFT.

import time, math
import mujoco, mujoco.viewer

model = mujoco.MjModel.from_xml_path("scene.xml")
data = mujoco.MjData(model)
dt = model.opt.timestep

def act(name):
    """Actuator id for a joint (actuators are named <joint>_act)."""
    return model.actuator(name + "_act").id

# ---------------- Settings (tested) ----------------
TWIST_DEG = 50.0       # twist command each way (degrees). At this speed the torso swings ~4 deg
                       #   further (about 54 deg). Keep <= 50 here: the hips collide at ~58
TWIST_TIME = 0.25      # seconds to go from straight to full twist (or back)  (10x faster)
HOLD_TIME = 0.1        # seconds to hold at full twist
START_DELAY = 0.0      # no waiting: twisting starts the moment the robot is crouched
CROUCH = 0.5           # knee bend for a stable stance (same as twist_body.py)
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

# ---------------- Leg inverse kinematics ----------------
THIGH, SHANK = 0.11015, 0.11     # hip-pitch -> knee, knee -> ankle lengths (from op3.xml)
HIP_Y = 0.035                    # hips sit 3.5 cm left/right of the body centre
ROLL_X = -0.024                  # hip roll axis sits 2.4 cm behind the hip yaw axis
LEG_HEIGHT = 2 * 0.11 * math.cos(CROUCH / 2)    # hip-to-ankle height of the pose() crouch

def leg_ik(side, x, y, z, foot_yaw):
    """Joint targets for one leg so the ankle is at (x, y, z) from the hip roll point
    (body frame, x forward, y left, z up) and the foot is turned foot_yaw (rad) vs the body."""
    sign = 1 if side == "l" else -1                   # right leg joints are mirrored (like pose())
    x += ROLL_X                                        # hip_yaw turns the leg about the yaw axis
    c, s = math.cos(foot_yaw), math.sin(foot_yaw)
    x, y = c * x + s * y, -s * x + c * y
    x -= ROLL_X
    roll = -math.atan2(y, -z)                          # same roll sign rule as pose()
    side_len = math.hypot(y, z)
    d = min(math.hypot(x, side_len), THIGH + SHANK - 1e-4)
    knee = math.pi - math.acos((THIGH**2 + SHANK**2 - d**2) / (2 * THIGH * SHANK))
    hip = -math.atan2(x, side_len) - math.acos((THIGH**2 + d**2 - SHANK**2) / (2 * THIGH * d))
    return {
        f"{side}_hip_yaw": -foot_yaw,
        f"{side}_hip_roll": roll,
        f"{side}_ank_roll": roll,                      # hip_roll = ank_roll -> foot flat
        f"{side}_hip_pitch": sign * hip,
        f"{side}_knee": sign * knee,
        f"{side}_ank_pitch": sign * (hip + knee),      # ankle = hip + knee -> foot flat
    }

def twist_pose(twist):
    """Crouch + upper-body twist of 'twist' radians (- = RIGHT, + = LEFT) with the feet left
    where they are. The torso turns around the point midway between the feet."""
    ctrl = {}
    c, s = math.cos(twist), math.sin(twist)
    for side, sign in (("l", 1), ("r", -1)):
        # foot position (seen from the hip roll point between the feet) in the floor frame...
        fx, fy = 0.0, sign * HIP_Y
        # ...seen from the turned torso (rotate by -twist), relative to this side's hip
        bx, by = c * fx + s * fy, -s * fx + c * fy
        ctrl.update(leg_ik(side, bx, by - sign * HIP_Y, -LEG_HEIGHT, -twist))
    return ctrl

def twist_angle(t):
    """Wanted twist (radians) at time t: 0 -> RIGHT -> hold -> 0 -> LEFT -> hold -> 0 ..."""
    A = math.radians(TWIST_DEG)
    seg = [(-A, TWIST_TIME), (-A, HOLD_TIME), (0, TWIST_TIME), (A, TWIST_TIME), (A, HOLD_TIME), (0, TWIST_TIME)]
    period = sum(d for _, d in seg)
    t = (t - START_DELAY) % period if t > START_DELAY else 0.0   # wait START_DELAY before the first twist
    prev = 0.0
    for target, d in seg:
        if t < d:
            k = (1 - math.cos(math.pi * t / d)) / 2    # smooth start and stop
            return prev + (target - prev) * k
        t -= d
        prev = target
    return 0.0

# ---------------- Start already crouched (no waiting) ----------------
for joint, angle in pose(0.0, 0.0).items():
    data.qpos[model.joint(joint).qposadr[0]] = angle
    data.ctrl[act(joint)] = angle
data.qpos[2] = START_HEIGHT
mujoco.mj_forward(model, data)

def run(viewer=None, duration=None):
    foot0 = None            # feet positions at t = 1 s, used to see if the feet slide
    last_print = -1.0
    yaw_lo, yaw_hi = 999.0, -999.0
    stats = {"right": 0.0, "left": 0.0, "slide": 0.0, "up": 1.0}
    wall0 = time.time()
    while (viewer.is_running() if viewer else data.time < duration):
        t = data.time
        cmd = twist_angle(t)
        for joint, angle in twist_pose(cmd).items():
            data.ctrl[act(joint)] = angle

        mujoco.mj_step(model, data)
        if viewer:
            viewer.sync()

        w = data.qpos[3:7]
        yaw = torso_yaw_deg(w)
        yaw_lo, yaw_hi = min(yaw_lo, yaw), max(yaw_hi, yaw)
        stats["right"], stats["left"] = max(stats["right"], -yaw), max(stats["left"], yaw)
        up = 1 - 2 * (w[1] ** 2 + w[2] ** 2)                         # 1.0 = upright
        stats["up"] = min(stats["up"], up)
        if foot0 is None and t >= START_DELAY + 0.05:
            foot0 = [data.xpos[b][:2].copy() for b in FEET]
        slide = 0.0
        if foot0 is not None:
            slide = max(math.dist(data.xpos[b][:2], p) for b, p in zip(FEET, foot0)) * 100
            stats["slide"] = max(stats["slide"], slide)

        # Debug output twice per second
        if t - last_print >= 0.5:
            last_print = t
            print(f"[DEBUG] t={t:5.1f}s  command={math.degrees(cmd):+6.1f} deg  torso={yaw:+6.1f} deg  "
                  f"(right peak={-yaw_lo:5.1f}, left peak={yaw_hi:5.1f})  feet_slide={slide:4.1f} cm  "
                  f"upright={up:.2f}  {'FALLEN' if up < 0.6 else 'ok'}")
            yaw_lo, yaw_hi = 999.0, -999.0

        if viewer:                                     # run at real-time speed
            ahead = data.time - (time.time() - wall0)
            if ahead > 0:
                time.sleep(ahead)
    return stats

if __name__ == "__main__":
    import sys
    if "--headless" in sys.argv:                       # no window: run 30 s and print a summary
        s = run(duration=30.0)
        print(f"[SUMMARY] max twist right={s['right']:.1f} deg, left={s['left']:.1f} deg, "
              f"max feet slide={s['slide']:.1f} cm, lowest upright={s['up']:.2f}")
    else:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            run(viewer)
