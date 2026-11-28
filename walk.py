# walk_forward.py  (FAST START version)
# OP3 humanoid in MuJoCo: starts ALREADY in the crouch pose and starts stepping immediately.
# Stepping rate: 4 cycles/s (8 steps/s). The stride fades in over 0.8 s so the robot
# can get moving without falling over.
#
# Joint axes in op3.xml:
#   hip_pitch, knee : left = +Y, right = -Y   (so right side uses sign -1)
#   ank_pitch       : opposite of the knee axis -> foot stays flat when ankle = hip + knee
#   hip_roll        : -X on both sides; ank_roll : +X on both sides -> same value on both = foot flat

import time, math
import mujoco, mujoco.viewer

model = mujoco.MjModel.from_xml_path("scene.xml")
data = mujoco.MjData(model)
dt = model.opt.timestep

def act(name):
    """Actuator id for a joint (actuators are named <joint>_act)."""
    return model.actuator(name + "_act").id

# ---------------- Settings (tested) ----------------
SPEED = 4.0          # gait cycles per second (one cycle = left step + right step)
STRIDE = 0.15        # hip swing in radians
LIFT = 0.20          # extra knee bend to lift the swinging foot
CROUCH = 0.5         # base knee bend for a stable stance
LEAN = 0.05          # shifts the center of mass FORWARD (radians, try 0.04 to 0.07)
ROLL = 0.06          # side-to-side weight shift onto the standing foot
ROLL_SIGN = -1       # if the robot leans AWAY from the standing foot, change to +1
ROLL_LEAD = 0.2      # weight shift happens slightly BEFORE the foot lifts (fraction of a cycle)

START_HEIGHT = 0.28  # robot is placed this high (meters) so it drops onto the floor already crouched

# Fade-in times in seconds (how long each part takes to reach full size).
# Shorter = quicker start, but below about 0.7 s the stride made the robot fall in my tests.
RAMP_ROLL = 0.3
RAMP_LIFT = 0.5
RAMP_STRIDE = 0.8

def ramp(t, duration):
    """0 -> 1 over 'duration' seconds."""
    return 1.0 if duration <= 0 else min(1.0, t / duration)

def gait(phase, a_roll, a_lift, a_stride):
    """Joint targets. phase in [0,1): left leg swings in [0,0.5), right leg in [0.5,1).
    a_* are 0..1 amounts for the side shift, foot lift and stride."""
    ctrl = {}
    for side, sign, offset in (("l", 1, 0.0), ("r", -1, 0.5)):
        ph = (phase + offset) % 1.0
        swing = ph < 0.5                       # is this leg in the air?
        s = ph * 2 if swing else (ph - 0.5) * 2
        c = math.cos(math.pi * s)

        # Swinging leg moves from behind to in front; standing leg slides back under the body
        hip_swing = STRIDE * c if swing else -STRIDE * c
        lift = math.sin(math.pi * s) if swing else 0.0   # foot height only while swinging

        hip = -CROUCH / 2 - LEAN + a_stride * hip_swing
        knee = CROUCH + a_lift * LIFT * lift
        ankle = hip + knee                     # keeps the foot flat (correct sign for OP3)

        ctrl[f"{side}_hip_pitch"] = sign * hip
        ctrl[f"{side}_knee"] = sign * knee
        ctrl[f"{side}_ank_pitch"] = sign * ankle

        # Weight shift onto the standing foot (same value on hip and ankle roll, both legs)
        roll = ROLL_SIGN * ROLL * a_roll * math.sin(2 * math.pi * (phase + ROLL_LEAD))
        ctrl[f"{side}_hip_roll"] = roll
        ctrl[f"{side}_ank_roll"] = roll
    return ctrl

# ---------------- Start already crouched (no waiting) ----------------
phase = 0.0
for joint, angle in gait(phase, 0.0, 0.0, 0.0).items():
    data.qpos[model.joint(joint).qposadr[0]] = angle   # put the joint in the crouch pose
    data.ctrl[act(joint)] = angle                      # and make the motor hold it
data.qpos[2] = START_HEIGHT                            # drop the body from just above the floor
mujoco.mj_forward(model, data)

last_print = -1.0

with mujoco.viewer.launch_passive(model, data) as viewer:
    wall0 = time.time()
    while viewer.is_running():
        t = data.time

        # Stepping starts at t = 0. Each part fades in at its own speed.
        phase = (phase + SPEED * dt) % 1.0
        targets = gait(phase, ramp(t, RAMP_ROLL), ramp(t, RAMP_LIFT), ramp(t, RAMP_STRIDE))
        for joint, angle in targets.items():
            data.ctrl[act(joint)] = angle

        mujoco.mj_step(model, data)
        viewer.sync()

        # Debug output twice per second
        if t - last_print >= 0.5:
            last_print = t
            x, y, z, w = data.qpos[0], data.qpos[1], data.qpos[2], data.qpos[3:7]
            up = 1 - 2 * (w[1] ** 2 + w[2] ** 2)                  # 1.0 = upright, 0 = lying down
            status = "FALLEN" if up < 0.6 else "ok"
            print(f"[DEBUG] t={t:5.1f}s  x={x:+.3f}  y={y:+.3f}  height={z:.3f}  upright={up:.2f}  "
                  f"phase={phase:.2f}  {status}")

        # Run at real-time speed
        ahead = data.time - (time.time() - wall0)
        if ahead > 0:
            time.sleep(ahead)
