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
SPEED = 2.0
STRIDE = 0.12
LIFT = 0.35
CROUCH = 0.50
LEAN = 0.05

ROLL = 0.06
ROLL_SIGN = -1
ROLL_LEAD = 0.2

START_HEIGHT = 0.28

RAMP_ROLL = 0.5
RAMP_LIFT = 0.7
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
        lift = math.sin(math.pi * s) ** 1.5 if swing else 0.0   # foot height only while swinging

        hip = -CROUCH / 2 + LEAN + a_stride * hip_swing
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
quat = data.qpos[3:7]

w, x, y, z = quat

up = 1 - 2 * (x*x + y*y)

if up < 0.75:
    print("WARNING: ROBOT LOSING BALANCE")

last_print = -1.0

with mujoco.viewer.launch_passive(model, data) as viewer:
    wall0 = time.time()
    initial_x = data.qpos[0]
    last_check_time = data.time
    last_check_x = initial_x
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

    x, y, z = data.qpos[0], data.qpos[1], data.qpos[2]

    elapsed = data.time - last_check_time
    distance = x - last_check_x

    velocity = distance / elapsed if elapsed > 0 else 0.0

    print(
        f"Time: {t:.2f}s | "
        f"X: {x:.3f}m | "
        f"Distance: {distance:.3f}m | "
        f"Velocity: {velocity:.3f}m/s"
    )

    last_check_time = data.time
    last_check_x = x

        # Run at real-time speed
ahead = data.time - (time.time() - wall0)
if ahead > 0:
            time.sleep(ahead)
