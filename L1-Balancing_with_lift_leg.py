# balance_push.py
# OP3 humanoid in MuJoCo: the robot stands in a crouch and KEEPS ITS BALANCE when you push it.
#
#   * Small push -> the ankles and hips lean the body back over the feet (counter-movement).
#   * Big push   -> the robot catches itself with fast RECOVERY STEPS toward where it is falling:
#                     falling RIGHT    -> RIGHT leg steps out to the right first
#                     falling LEFT     -> LEFT leg steps out to the left first
#                     falling FORWARD  -> a leg steps forward
#                     falling BACKWARD -> a leg steps back
#                   Each step lands a bit FURTHER than the fall would carry the body, so the floor
#                   pushes the robot back the other way (the "counter force" is bigger than the
#                   push). It keeps stepping until it has stopped, then the steps fade out and
#                   it stands still again with no more corrections.
#
# HOW TO PUSH THE ROBOT (in the MuJoCo viewer window):
#   * DOUBLE-CLICK on the robot -> pushes it AWAY from the camera (like poking it)
#     (the passive viewer only reports double-clicks, a single click just rotates the camera)
#   * Arrow keys                -> UP = push forward, DOWN = backward, LEFT = to its left, RIGHT = to its right
#   * Ctrl + right-mouse drag   -> MuJoCo's own drag force (double-click a part first to select it)
#   * DOUBLE-CLICK the LEFT leg  -> LEFT foot lifts ~6 cm, held 5 s, then comes back down
#   * DOUBLE-CLICK the RIGHT leg -> same for the RIGHT foot
#     (while lifting, the body first slides its weight over the other foot, the torso twists a
#      little toward the lifted leg, and the hips keep the weight over the standing foot)
#   PUSH_SPEED below sets how hard a click / key pushes.
#
# RUN:   python balance_push.py            (window: push it yourself)
#        python balance_push.py --test     (no window: pushes in all 4 directions, prints PASS/FAIL)
#
# act(), pose(), torso_yaw_deg(), the crouch start and the foot friction are the same as in
# twist_body.py. leg_ik() and the stepping pattern are the tested ones from the walking script.

import sys, time, math
import numpy as np
import mujoco, mujoco.viewer

model = mujoco.MjModel.from_xml_path("scene.xml")
data = mujoco.MjData(model)
dt = model.opt.timestep

def act(name):
    """Actuator id for a joint (actuators are named <joint>_act)."""
    return model.actuator(name + "_act").id

# ---------------- Push settings ----------------
PUSH_SPEED = 0.4       # how hard one click / arrow key pushes (speed change of the robot, m/s)
                       #   0.4 = it always has to step to save itself (tested in all 4 directions)
PUSH_TIME = 0.1        # push duration (s). Force = robot mass * PUSH_SPEED / PUSH_TIME. Shorter, harder
                       #   kicks (e.g. 0.03) tip it more and repeated pushes then make it fall
FPS = 60               # how many pictures per second the viewer draws
PUSH_CLICKED_PART = False   # False: a click pushes the torso. True: pushes the part you clicked
                            #   (a push on the head tips it much harder)

# ---------------- Settings from twist_body.py (unchanged) ----------------
CROUCH = 0.5
START_HEIGHT = 0.28
FOOT_FRICTION = 2.0
FOOT_TORSION = 0.05

# ---------------- Stepping settings (walking script values, made quicker) ----------------
STEP_TIME = 0.44       # seconds for one full step cycle (left step + right step)
DOUBLE_SUPPORT = 0.25
WALK_HEIGHT = 0.17     # a bit lower than walking: more stable, longer reach
FOOT_LIFT = 0.04
SWAY = 0.022
FOOT_WIDTH = 0.008
FOOT_X = -0.005
LEAN = 0.10
K_PITCH, K_GYRO_PITCH = 0.5, 0.10   # counter-movement: torso pitch angle / pitch rate -> ankles
K_ROLL, K_GYRO_ROLL = 0.5, 0.10     # counter-movement: torso roll angle / roll rate -> ankles

# ---------------- Recovery settings ----------------
STEP_TRIGGER = -0.05   # start stepping when the capture point leaves the feet by this much (m)
                       #   (negative = step a bit before it actually leaves the feet)
STEP_GAIN = 1.0        # landing spot = STEP_GAIN x capture point (>1 = land beyond the fall -> pushed back)
MAX_STEP_X = 0.10     # longest step forward / back from the normal foot spot (m)
MAX_STEP_Y = 0.06     # longest step sideways from the normal foot spot (m)
CALM_SPEED = 0.06      # robot counts as "stopped" below this speed (m/s)
MIN_FOOT_GAP = 0.08    # feet centres never closer than this sideways (m)
STANCE_FOLLOW = 0.8    # standing foot follows the body at this fraction of its speed
MAX_REACH_X = 0.10     # feet stay within this distance in front of / behind the hips (m)

# ---------------- Foot lift settings ----------------
LIFT_HEIGHT = 0.075    # commanded lift (m). The body tilts a little, so the sole ends up ~6 cm up
LIFT_HOLD = 5.0        # seconds the foot is held up, then it comes back down by itself
COM_SHIFT = 0.040      # how far the body slides over the standing foot before lifting (m)
LIFT_TWIST_DEG = 5.0   # small torso twist toward the lifted leg's side (degrees)
K_COM = 1.5            # counter-balance: COM error -> extra slide (1/s, integral)
K_COM_P = 0.6          # counter-balance: COM error -> extra slide (proportional)
T_SHIFT, T_UP = 0.6, 0.35   # seconds to slide the body over / to raise (and lower) the foot

# ---------------- Make the feet grip the floor (unchanged) ----------------
FEET = [model.body("l_ank_roll_link").id, model.body("r_ank_roll_link").id]
for g in range(model.ngeom):
    if model.geom_bodyid[g] in FEET and model.geom_contype[g] > 0:
        model.geom_friction[g] = [FOOT_FRICTION, FOOT_TORSION, 0.0001]
        model.geom_condim[g] = 4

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
THIGH, SHANK = 0.11015, 0.11     # hip-pitch -> knee and knee -> ankle-pitch lengths (from op3.xml)
HIP_Y = 0.035                    # hip joints sit 3.5 cm left/right of the body centre
ROLL_X = -0.024                  # hip roll axis sits 2.4 cm behind the hip yaw axis

def leg_ik(side, x, y, z, foot_yaw, body_roll, body_pitch):
    """Joint targets for one leg.
    x, y, z  : wanted ankle position relative to the hip, in a LEVEL frame turned with the body
               (x forward, y left, z up, so z is negative)
    foot_yaw : wanted foot heading relative to the body (rad, + = left)
    body_roll, body_pitch : torso tilt the leg should hold while the foot stays flat."""
    sign = 1 if side == "l" else -1                   # right leg joints are mirrored (like pose())
    # level frame -> body frame (undo torso pitch, then roll)
    c, s = math.cos(body_pitch), math.sin(body_pitch)
    x, z = c * x - s * z, s * x + c * z
    c, s = math.cos(body_roll), math.sin(body_roll)
    y, z = c * y + s * z, -s * y + c * z
    # hip_yaw turns the leg about the yaw axis (which is ROLL_X in front of the roll axis)
    x += ROLL_X
    c, s = math.cos(foot_yaw), math.sin(foot_yaw)
    x, y = c * x + s * y, -s * x + c * y
    x -= ROLL_X
    # roll: lean the leg sideways; pitch: 2-link leg (thigh + shank) in the leg plane
    a = math.atan2(y, -z)
    side_len = math.hypot(y, z)
    d = min(math.hypot(x, side_len), THIGH + SHANK - 1e-4)
    knee = math.pi - math.acos((THIGH**2 + SHANK**2 - d**2) / (2 * THIGH * SHANK))
    hip = -math.atan2(x, side_len) - math.acos((THIGH**2 + d**2 - SHANK**2) / (2 * THIGH * d))
    roll = -a                                          # same roll sign rule as pose()
    return {
        f"{side}_hip_yaw": -foot_yaw,                  # + hip_yaw = foot turns right vs body
        f"{side}_hip_roll": roll,
        f"{side}_ank_roll": roll - body_roll,          # hip_roll = ank_roll -> foot flat
        f"{side}_hip_pitch": sign * hip,
        f"{side}_knee": sign * knee,
        f"{side}_ank_pitch": sign * (hip + knee + body_pitch),   # ankle = hip + knee -> foot flat
    }

# ---------------- Stepping pattern (from the walking script) ----------------
class Gait:
    """Stepping pattern for recovery. Phase 0..0.5: LEFT foot swings, 0.5..1: RIGHT foot swings.
    Each foot position is kept relative to the body:
      * a standing foot slides back under the body as the body moves (v_stance)
      * a swinging foot is lifted and put down at  normal spot + v_place * time  -> further out
        in the direction of the fall, so the floor pushes the robot back."""
    def __init__(self):
        self.phase = 0.0
        self.amp = 0.0
        self.pos = {"l": [FOOT_X, HIP_Y + FOOT_WIDTH], "r": [FOOT_X, -(HIP_Y + FOOT_WIDTH)]}
        self.lift_from = {}

    def nominal(self, side):
        return [FOOT_X, (1 if side == "l" else -1) * (HIP_Y + FOOT_WIDTH)]

    def feet(self, v_stance, v_place, stepping):
        T, ds = STEP_TIME, DOUBLE_SUPPORT
        t_swing = 0.5 * T * (1 - ds)
        t_stance = T - t_swing
        s0, s1 = ds / 4, 0.5 - ds / 4
        out = {}
        for side, offset in (("l", 0.0), ("r", 0.5)):
            ph = (self.phase - offset) % 1.0
            p = self.pos[side]
            nom = self.nominal(side)
            if s0 <= ph < s1 and self.amp > 0:          # swinging
                k = (ph - s0) / (s1 - s0)
                if side not in self.lift_from:
                    self.lift_from[side] = list(p)
                A = self.lift_from[side]
                B = [nom[0] + v_place[0], nom[1] + v_place[1]]          # v_place = landing offset (m)
                B[0] = max(-MAX_REACH_X, min(MAX_REACH_X, B[0]))
                m = (1 - math.cos(math.pi * min(1.0, k * 1.2))) / 2      # arrive a bit early
                p[0], p[1] = A[0] + (B[0] - A[0]) * m, A[1] + (B[1] - A[1]) * m
                out[side] = (p[0], p[1], FOOT_LIFT * self.amp * math.sin(math.pi * k), 0.0, False)
            else:                                       # standing
                self.lift_from.pop(side, None)
                if stepping:
                    p[0] -= v_stance[0] * dt
                    p[1] -= v_stance[1] * dt
                else:                                   # calm: slowly centre the body over the feet
                    p[0] += (nom[0] - p[0]) * dt / 0.6
                    p[1] += (nom[1] - p[1]) * dt / 0.6
                p[0] = max(-MAX_REACH_X, min(MAX_REACH_X, p[0]))
                out[side] = (p[0], p[1], 0.0, 0.0, True)
        # never let a swinging foot come too close to the other foot sideways (no clashing)
        l, r = out["l"], out["r"]
        if not l[4] and l[1] < r[1] + MIN_FOOT_GAP:
            self.pos["l"][1] = r[1] + MIN_FOOT_GAP; out["l"] = (l[0], r[1] + MIN_FOOT_GAP) + l[2:]
        if not r[4] and r[1] > l[1] - MIN_FOOT_GAP:
            self.pos["r"][1] = l[1] - MIN_FOOT_GAP; out["r"] = (r[0], l[1] - MIN_FOOT_GAP) + r[2:]
        sway = SWAY * self.amp * math.sin(2 * math.pi * self.phase)
        return out, sway

# ---------------- Measurements ----------------
TORSO = model.body("body_link").id
MASS = mujoco.mj_getTotalmass(model)
OMEGA = math.sqrt(9.81 / 0.22)          # how fast the robot tips like a pendulum (COM ~0.22 m high)
SOLE_X = 0.024                          # sole centre is 2.4 cm in front of the ankle
FOOT_HALF_X, FOOT_HALF_Y = 0.06, 0.04   # half size of a sole

def body_angles():
    w, x, y, z = data.qpos[3:7]
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    return roll, pitch

def heading():
    return math.radians(torso_yaw_deg(data.qpos[3:7]))

def upright():
    w = data.qpos[3:7]
    return 1 - 2 * (w[1] ** 2 + w[2] ** 2)            # 1.0 = upright

def to_body(v):
    """World xy -> robot frame (x forward, y left)."""
    c, s = math.cos(heading()), math.sin(heading())
    return np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1]])

def to_world(v):
    c, s = math.cos(heading()), math.sin(heading())
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])

def fall_state():
    """COM speed and how far the capture point (COM + speed/omega = the spot where a foot must go
    to stop the fall) is outside the feet, both in the robot frame."""
    mujoco.mj_subtreeVel(model, data)
    com = data.subtree_com[TORSO][:2]
    vel = to_body(data.subtree_linvel[TORSO][:2])
    cp = to_body(com) + vel / OMEGA
    feet = [to_body(data.xpos[b][:2]) for b in FEET]
    x0 = min(f[0] for f in feet) + SOLE_X - FOOT_HALF_X
    x1 = max(f[0] for f in feet) + SOLE_X + FOOT_HALF_X
    y0 = min(f[1] for f in feet) - FOOT_HALF_Y
    y1 = max(f[1] for f in feet) + FOOT_HALF_Y
    out = np.array([min(0.0, cp[0] - x0) + max(0.0, cp[0] - x1),
                    min(0.0, cp[1] - y0) + max(0.0, cp[1] - y1)])   # + = forward / left
    # margin: how far the capture point is from leaving the feet (negative = still inside)
    margin = np.array([max(x0 - cp[0], cp[0] - x1), max(y0 - cp[1], cp[1] - y1)])
    return vel, out, margin

# ---------------- Balancer = counter-movement + recovery steps ----------------
class Balancer:
    def __init__(self):
        self.gait = Gait()
        self.stepping = False
        self.v = [0.0, 0.0, 0.0]
        self.vs = [0.0, 0.0]
        self.vel_f = np.zeros(2)
        self.t0 = data.time
        self.state = "standing"
        self.calm_since = None
        self.lift = None           # active foot lift: dict(side, t0)
        self.pending = None        # foot lift asked for while the robot was still busy
        self.shift_i = 0.0
        self.cooldown = 0.0

    def start_recovery(self, vel, out):
        """Pick the first stepping leg from the fall direction (as asked):
        right -> right leg, left -> left leg, forward/back -> leg on the side it leans to."""
        if abs(out[1]) >= abs(out[0]):
            first = "r" if out[1] < 0 else "l"
            why = "falling RIGHT" if first == "r" else "falling LEFT"
        else:
            first = "r" if vel[1] < 0 else "l"
            why = "falling FORWARD" if out[0] > 0 else "falling BACKWARD"
        g = self.gait
        g.phase = 0.0 if first == "l" else 0.5         # that leg's swing starts right away
        g.amp = 1.0                                    # full steps immediately (no ramp)
        self.stepping = True
        self.state = why
        print(f"[STEP ] t={data.time:5.2f}s  {why}: {'LEFT' if first == 'l' else 'RIGHT'} leg steps first")

    def start_lift(self, side):
        """Lift one foot ('l' or 'r') for LIFT_HOLD seconds, then put it back down."""
        self.pending = side                           # starts as soon as the robot is ready

    def ready_for_lift(self):
        """Only lift when the robot stands calmly with both feet back in their normal spots
        (right after recovery steps the feet are still out of place)."""
        if self.lift is not None or self.stepping or self.state != "standing":
            return False
        g = self.gait
        off = max(abs(g.pos[s][i] - g.nominal(s)[i]) for s in "lr" for i in (0, 1))
        mujoco.mj_subtreeVel(model, data)
        return off < 0.006 and np.linalg.norm(data.subtree_linvel[TORSO][:2]) < 0.03

    def begin_lift(self, side):
        if True:
            self.pending = None
            self.lift = dict(side=side, t0=data.time)
            self.shift_i = 0.0
            self.state = f"lifting {'LEFT' if side == 'l' else 'RIGHT'}"
            print(f"[LIFT ] t={data.time:5.2f}s  {'LEFT' if side == 'l' else 'RIGHT'} foot: shift weight, lift, hold {LIFT_HOLD:.0f} s")

    def lift_targets(self):
        """(body slide, lift of left foot, lift of right foot, foot yaw) for the active lift.
        Body slide + = feet move left relative to the body = body moves right."""
        L = self.lift
        if L is None:
            return 0.0, 0.0, 0.0, 0.0
        t = data.time - L["t0"]
        s = 1 if L["side"] == "l" else -1             # lifting left -> weight goes onto right foot
        ramp = lambda x: (1 - math.cos(math.pi * max(0.0, min(1.0, x)))) / 2
        t_down = T_SHIFT + T_UP + LIFT_HOLD
        t_end = t_down + T_UP + T_SHIFT
        if t < T_SHIFT:
            k_shift, k_lift = ramp(t / T_SHIFT), 0.0
        elif t < T_SHIFT + T_UP:
            k_shift, k_lift = 1.0, ramp((t - T_SHIFT) / T_UP)
        elif t < t_down:
            k_shift, k_lift = 1.0, 1.0
            left = int(math.ceil(t_down - t))          # countdown while the foot is held up
            if left != L.get("shown"):
                L["shown"] = left
                print(f"[LIFT ] t={data.time:5.2f}s  {'LEFT' if s > 0 else 'RIGHT'} foot up - coming down in {left} s")
        elif t < t_down + T_UP:
            k_shift, k_lift = 1.0, 1 - ramp((t - t_down) / T_UP)
        elif t < t_end:
            k_shift, k_lift = 1 - ramp((t - t_down - T_UP) / T_SHIFT), 0.0
        else:
            self.lift = None
            self.state = "standing"
            self.cooldown = data.time + 0.5
            print(f"[LIFT ] t={data.time:5.2f}s  foot down, back on two feet - ready for the next task")
            return 0.0, 0.0, 0.0, 0.0
        # counter-balance: keep the weight (COM) over the standing foot; if it leans too far one
        # way, the slide changes so the hips push it back the other way
        stance = FEET[1] if s > 0 else FEET[0]
        com_y = to_body(data.subtree_com[TORSO][:2])[1]
        foot_y = to_body(data.xpos[stance][:2])[1]
        err = (com_y - foot_y) * s                     # > 0: weight still on the lifted-leg side
        if k_shift >= 1.0:
            self.shift_i = max(-0.02, min(0.02, self.shift_i + K_COM * err * dt))
        else:
            self.shift_i *= 0.995
        shift = s * k_shift * (COM_SHIFT + self.shift_i + K_COM_P * err)
        twist = math.radians(LIFT_TWIST_DEG) * k_shift * s        # torso turns toward lifted side
        lift = LIFT_HEIGHT * k_lift
        return shift, (lift if s > 0 else 0.0), (lift if s < 0 else 0.0), -twist

    def step(self):
        g = self.gait
        t = data.time
        if self.pending is not None and self.ready_for_lift():
            self.begin_lift(self.pending)
        blend = min(1.0, (t - self.t0) / 0.3)          # quick blend from the pose() crouch
        vel, out, margin = fall_state()
        # speed averaged over about one step (the sideways sway of stepping cancels out)
        self.vel_f += (vel - self.vel_f) * dt / (STEP_TIME / 2)
        falling = margin[0] > STEP_TRIGGER or margin[1] > STEP_TRIGGER
        if falling and not out.any():                  # about to leave: direction from the speed
            out = np.array([vel[0] if margin[0] > STEP_TRIGGER else 0.0,
                            vel[1] if margin[1] > STEP_TRIGGER else 0.0])

        if (not self.stepping and blend >= 1.0 and falling and t - self.t0 > 0.5
                and self.lift is None and t > self.cooldown):
            self.start_recovery(vel, out)
        if self.stepping:
            # standing foot follows the body a little slower than it moves (brakes it);
            # swinging foot lands further out than the fall (STEP_GAIN > 1) -> pushed back
            self.vs = [STANCE_FOLLOW * vel[0], STANCE_FOLLOW * vel[1]]
            # landing spot = STEP_GAIN x (capture point - COM) = STEP_GAIN x speed / omega
            self.v[0] = max(-MAX_STEP_X, min(MAX_STEP_X, STEP_GAIN * vel[0] / OMEGA))
            self.v[1] = max(-MAX_STEP_Y, min(MAX_STEP_Y, STEP_GAIN * vel[1] / OMEGA))
            calm = np.linalg.norm(self.vel_f) < CALM_SPEED and abs(out[0]) <= 0 and abs(out[1]) <= 0
            if calm:
                self.calm_since = self.calm_since or t
                if t - self.calm_since > 0.3:           # stopped and straight -> stop correcting
                    self.stepping = False
                    self.state = "settling"
                    print(f"[STEP ] t={t:5.2f}s  recovered -> stop stepping")
            else:
                self.calm_since = None
        else:
            self.v[0] *= 0.98; self.v[1] *= 0.98       # fade out
            self.vs = [0.0, 0.0]
            g.amp = max(0.0, g.amp - dt / 0.4)
            if g.amp == 0.0:
                g.phase = 0.0
                self.state = "standing"
        if g.amp > 0:
            g.phase = (g.phase + dt / STEP_TIME) % 1.0

        roll, pitch = body_angles()
        gyro = data.qvel[3:6]
        feet, sway = g.feet(self.vs, self.v, self.stepping)
        shift, lift_l, lift_r, twist = self.lift_targets()
        ctrl = {}
        for side, sign in (("l", 1), ("r", -1)):
            x, y, lift, yaw, standing = feet[side]
            up = lift_l if side == "l" else lift_r
            lift += up
            y += shift
            yaw += twist
            if up > 0.005:
                standing = False
            w = 1.0 if standing else 0.0
            hold_pitch = LEAN - w * (K_PITCH * (pitch - LEAN) + K_GYRO_PITCH * gyro[1])
            hold_roll = -w * (K_ROLL * roll + K_GYRO_ROLL * gyro[0])
            if up > 0.005:                             # lifted foot: keep it flat, height measured
                hold_pitch, hold_roll = pitch, roll    #   from the real (tilted) body
            ctrl.update(leg_ik(side, x, y + sway - sign * HIP_Y, -WALK_HEIGHT + lift, yaw,
                               hold_roll, hold_pitch))
        start = pose(0.0, 0.0)
        for joint, angle in ctrl.items():
            data.ctrl[act(joint)] = (1 - blend) * start[joint] + blend * angle

# ---------------- Pushes ----------------
class Pusher:
    def __init__(self):
        self.until = -1.0
        self.force = np.zeros(3)
        self.body = TORSO
    def push(self, direction_world, body=None, speed=None):
        d = np.array([direction_world[0], direction_world[1], 0.0])
        d /= np.linalg.norm(d)
        f = MASS * (PUSH_SPEED if speed is None else speed) / PUSH_TIME
        self.force = d * f
        self.body = TORSO if body is None else body
        self.until = data.time + PUSH_TIME
        print(f"[PUSH ] t={data.time:5.2f}s  {f:.0f} N for {PUSH_TIME:.2f} s on {model.body(self.body).name}")
    def push_robot(self, fwd, left, speed=None):
        self.push(to_world(np.array([fwd, left])), speed=speed)
    def apply(self):
        data.xfrc_applied[:] = 0.0
        if data.time < self.until:
            data.xfrc_applied[self.body, :3] = self.force

def reset_robot():
    mujoco.mj_resetData(model, data)
    for joint, angle in pose(0.0, 0.0).items():
        data.qpos[model.joint(joint).qposadr[0]] = angle
        data.ctrl[act(joint)] = angle
    data.qpos[2] = START_HEIGHT
    mujoco.mj_forward(model, data)

DIRS = {"forward": (1, 0), "backward": (-1, 0), "left": (0, 1), "right": (0, -1)}

LEG_PARTS = {side: [model.body(f"{side}_{n}").id for n in
                    ("hip_yaw_link", "hip_roll_link", "hip_pitch_link", "knee_link", "ank_pitch_link", "ank_roll_link")]
             for side in ("l", "r")}

# ---------------- Foot clearance (lowest point of a sole above the floor) ----------------
FOOT_GEOMS = {i: [g for g in range(model.ngeom) if model.geom_bodyid[g] == b and model.geom_contype[g] > 0]
              for i, b in enumerate(FEET)}
CORNERS = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)

def foot_clearance(i):
    low = 9.0
    for g in FOOT_GEOMS[i]:
        R = data.geom_xmat[g].reshape(3, 3)
        pts = data.geom_xpos[g] + (CORNERS * model.geom_size[g]) @ R.T
        low = min(low, pts[:, 2].min())
    return low

def run_lift_test(side):
    """No window: lift one foot at t = 1 s, measure how long it is >= 5 cm up and if it falls."""
    reset_robot()
    bal = Balancer()
    i = 0 if side == "l" else 1
    up5 = run = high = 0.0
    while data.time < 1.0 + T_SHIFT * 2 + T_UP * 2 + LIFT_HOLD + 2.0:
        if abs(data.time - 1.0) < dt / 2:
            bal.start_lift(side)
        bal.step()
        mujoco.mj_step(model, data)
        if upright() < 0.6:
            return False, f"FELL at t={data.time:.1f}s"
        c = foot_clearance(i)
        high = max(high, c)
        run = run + dt if c >= 0.05 else 0.0
        up5 = max(up5, run)
    ok = up5 >= 4.9 and bal.lift is None and bal.state == "standing" and foot_clearance(i) < 0.005
    return ok, f"foot >= 5 cm for {up5:.2f} s, highest {high*100:.1f} cm, back down: {foot_clearance(i) < 0.005}"

def run_test(direction, speed):
    """No window: push once at t = 1 s, then check the robot is standing still at t = 6 s."""
    reset_robot()
    bal, pusher = Balancer(), Pusher()
    pushed = False
    steps = 0
    while data.time < 6.0:
        if not pushed and data.time >= 1.0:
            pusher.push_robot(*DIRS[direction], speed=speed); pushed = True
        pusher.apply()
        was = bal.stepping
        bal.step()
        steps += (bal.stepping and not was)
        mujoco.mj_step(model, data)
        if upright() < 0.6:
            return False, f"FELL at t={data.time:.1f}s"
    mujoco.mj_subtreeVel(model, data)
    v = np.linalg.norm(data.subtree_linvel[TORSO][:2])
    ok = upright() > 0.95 and v < 0.05 and bal.state == "standing"
    return ok, f"{'stepped' if steps else 'no step needed'}, now {bal.state}, upright={upright():.3f}, speed {v*100:.1f} cm/s"

def main():
    if "--test" in sys.argv:
        for sp in (0.3, 0.4, 0.5):
            for d in DIRS:
                ok, msg = run_test(d, sp)
                print(f"[RESULT] push {d:8s} {sp:.1f} m/s: {'PASS' if ok else 'FAIL'}  {msg}")
        for side in ("l", "r"):
            ok, msg = run_lift_test(side)
            print(f"[RESULT] lift {'LEFT' if side == 'l' else 'RIGHT':5s} foot: {'PASS' if ok else 'FAIL'}  {msg}")
        return

    reset_robot()
    bal, pusher = Balancer(), Pusher()
    keys = []
    def key_callback(keycode):           # called by the viewer: just remember the key
        keys.append(keycode)
    with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
        viewer.perturb.select = 0
        last_print = -1.0
        last_time = data.time
        last_draw = 0.0
        wall0, sim0 = time.time(), data.time
        while viewer.is_running():
            with viewer.lock():
                # MuJoCo "Reset" button / Backspace puts the robot back straight-legged in the
                # air -> start again from the crouch with a fresh controller (no falling)
                if data.time < last_time:
                    reset_robot()
                    bal, pusher = Balancer(), Pusher()
                    wall0, sim0 = time.time(), data.time
                    print("[RESET] robot crouched again")
                # double-click on the robot -> push it away from the camera. The selection is
                # cleared straight away, so every new double-click pushes again
                sel = viewer.perturb.select
                if sel > 0 and not (viewer.perturb.active & mujoco.mjtPertBit.mjPERT_TRANSLATE):
                    if sel in LEG_PARTS["l"]:
                        bal.start_lift("l")            # double-click on the left leg
                    elif sel in LEG_PARTS["r"]:
                        bal.start_lift("r")            # double-click on the right leg
                    else:
                        az = math.radians(viewer.cam.azimuth)
                        pusher.push(np.array([math.cos(az), math.sin(az)]),
                                    body=sel if PUSH_CLICKED_PART else TORSO)
                    viewer.perturb.select = 0
                # arrow keys: 265 = up, 264 = down, 263 = left, 262 = right
                while keys:
                    k = keys.pop(0)
                    if k == 265: pusher.push_robot(1, 0)
                    elif k == 264: pusher.push_robot(-1, 0)
                    elif k == 263: pusher.push_robot(0, 1)
                    elif k == 262: pusher.push_robot(0, -1)
                pusher.apply()
                mujoco.mjv_applyPerturbForce(model, data, viewer.perturb)   # Ctrl + right-drag
                bal.step()
                mujoco.mj_step(model, data)
                last_time = data.time

            # draw the picture FPS times per second (drawing after every 2 ms physics step was
            # what made the viewer slow and laggy)
            now = time.time()
            if now - last_draw >= 1.0 / FPS:
                viewer.sync()
                last_draw = now

            t = data.time
            if t - last_print >= 0.5:                  # debug output twice per second
                last_print = t
                roll, pitch = body_angles()
                print(f"[DEBUG] t={t:6.1f}s  roll={math.degrees(roll):+5.1f} deg  pitch={math.degrees(pitch):+5.1f} deg  "
                      f"state={bal.state:17s} upright={upright():.2f}  {'FALLEN' if upright() < 0.6 else 'ok'}")
            # real-time speed. Only sleep when more than 5 ms ahead: on Windows a tiny sleep
            # lasts ~15 ms, which made the robot react late
            ahead = (data.time - sim0) - (time.time() - wall0)
            if ahead > 0.005:
                time.sleep(ahead)
            elif ahead < -0.1:                         # fell behind (window dragged etc.): catch up
                wall0, sim0 = time.time(), data.time

if __name__ == "__main__":
    main()
