# op3_l3_steer_and_resist.py
# OP3 humanoid in MuJoCo: WALKING controller for the L3 "Steer and resist" tests.
#
#   (a) command course : forward 2 m, turn 90 deg LEFT on the spot, forward 1 m, stop
#                        (the turn is done slowly in 15-degree stages: LEFT foot turns, hips turn,
#                         RIGHT foot turns and squares up, repeat -> see StagedTurner)
#                        -> must finish within 90 s and end within 0.3 m of the target
#   (b) push test      : walk 3 m within 60 s while getting a sideways push of
#                        delta-v = 0.2 m/s every 4 s
#   (c) speed test     : commanded at 0.25 m/s, walk 3 m within 20 s (average >= 0.15 m/s)
#
# HOW TO RUN (same folder as scene.xml and op3.xml):
#     python op3_l3_steer_and_resist.py            -> runs the test chosen in TEST below (demo)
#     python op3_l3_steer_and_resist.py demo       -> short show course: 0.6 m, turn 90 left, 0.4 m
#     python op3_l3_steer_and_resist.py a          -> full competition course: 2 m, turn 90 left, 1 m
#     python op3_l3_steer_and_resist.py b          -> runs test b
#     python op3_l3_steer_and_resist.py all        -> runs a, then b, then c
#     python op3_l3_steer_and_resist.py all --headless   -> no window, runs fast, prints PASS/FAIL
#
# The helpers act(), pose(), torso_yaw_deg(), the CROUCH/START_HEIGHT start and the foot
# friction setup are copied UNCHANGED from twist_body.py. New here:
#   * leg_ik()  : turns a wanted foot position into the 6 leg joint angles (same sign rules
#                 as pose(): right leg joints mirrored, hip_roll = ank_roll keeps the foot flat)
#   * Gait      : the stepping pattern (swing one foot while the body sways over the other)
#   * Walker    : gait + balance feedback (torso tilt and gyro -> ankle/hip corrections)
#   * the three test scripts (course follower, pusher, speed run) with PASS/FAIL checks

import sys, time, math
import numpy as np
import mujoco, mujoco.viewer

model = mujoco.MjModel.from_xml_path("scene.xml")
data = mujoco.MjData(model)
dt = model.opt.timestep

def act(name):
    """Actuator id for a joint (actuators are named <joint>_act)."""
    return model.actuator(name + "_act").id

# ---------------- Choose the test ----------------
TEST = "demo"          # "demo", "a", "b", "c" or "all"   (a command-line argument overrides this)
                       #   demo = short course for showing: forward 0.6 m, turn 90 left, forward 0.4 m

# ---------------- Viewing speed ----------------
PLAYBACK_SPEED = 1.0   # 1.0 = real time. 2.0 = the window plays twice as fast (like fast-forward on
                       #   a video). The physics is exactly the same, only the clock runs faster.
FPS = 60               # pictures per second drawn in the window
COURSE_SPEED = 0.25    # walking speed on the course (m/s). About the fastest the OP3 stays stable

# ---------------- Settings from twist_body.py (unchanged) ----------------
CROUCH = 0.5           # knee bend for a stable stance
START_HEIGHT = 0.28    # robot starts already crouched, dropped from just above the floor
FOOT_FRICTION = 2.0    # grippy feet so they do not slide
FOOT_TORSION = 0.05    # resistance to the foot spinning on the floor

# ---------------- Walking settings (tested) ----------------
STEP_TIME = 0.56       # seconds for one full gait cycle (left step + right step)
DOUBLE_SUPPORT = 0.25  # fraction of the cycle with both feet on the floor
WALK_HEIGHT = 0.185    # hip-to-ankle height while walking (m) -> knees bent
FOOT_LIFT = 0.035      # how high the swing foot is lifted (m)
SWAY = 0.022           # sideways body sway over the standing foot (m)
FOOT_WIDTH = 0.008     # extra sideways gap per foot (m), keeps the feet from touching
FOOT_X = -0.005        # feet slightly behind the hips (m)
LEAN = 0.10            # forward torso lean (rad)
K_PITCH, K_GYRO_PITCH = 0.5, 0.10   # balance feedback: torso pitch angle / pitch rate
K_ROLL, K_GYRO_ROLL = 0.5, 0.10     # balance feedback: torso roll angle / roll rate

# ---------------- Make the feet grip the floor (unchanged) ----------------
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

# ---------------- Gait (stepping pattern) ----------------
class Gait:
    """Phase 0..0.5: LEFT foot swings, 0.5..1: RIGHT foot swings. A standing foot slides
    backwards under the body at the commanded speed; the swing foot is lifted and placed
    ahead. The body sways sideways over the standing foot."""
    def __init__(self):
        self.phase = 0.0
        self.amp = 0.0          # 0 = standing still, 1 = full steps (ramps smoothly)

    def stance_foot(self, tau, nom, v):
        """Where a standing foot is (relative to the body) tau seconds after mid-stance."""
        vx, vy, wz = v
        px, py = nom[0] - vx * tau, nom[1] - vy * tau
        a = -wz * tau
        c, s = math.cos(a), math.sin(a)
        return c * px - s * py, s * px + c * py, a

    def feet(self, v):
        T, ds = STEP_TIME, DOUBLE_SUPPORT
        t_swing = 0.5 * T * (1 - ds)
        t_stance = T - t_swing
        s0, s1 = ds / 4, 0.5 - ds / 4                  # swing window inside each half cycle
        out = {}
        for side, sign, offset in (("l", 1, 0.0), ("r", -1, 0.5)):
            nom = (FOOT_X, sign * (HIP_Y + FOOT_WIDTH))
            ph = (self.phase - offset) % 1.0
            if s0 <= ph < s1 and self.amp > 0:         # swinging
                k = (ph - s0) / (s1 - s0)
                A = self.stance_foot(t_stance / 2, nom, v)      # lift-off
                B = self.stance_foot(-t_stance / 2, nom, v)     # touch-down
                m = (1 - math.cos(math.pi * k)) / 2
                x, y, yaw = (A[i] + (B[i] - A[i]) * m for i in range(3))
                out[side] = (x, y, FOOT_LIFT * self.amp * math.sin(math.pi * k), yaw, False)
            else:                                      # standing
                tau = ((ph - s1) % 1.0) * T - t_stance / 2
                x, y, yaw = self.stance_foot(tau, nom, v)
                out[side] = (x, y, 0.0, yaw, True)
        sway = SWAY * self.amp * math.sin(2 * math.pi * self.phase)   # + = feet move left = body right
        return out, sway

# ---------------- Walker = gait + balance ----------------
def body_angles():
    w, x, y, z = data.qpos[3:7]
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    return roll, pitch

def upright():
    w = data.qpos[3:7]
    return 1 - 2 * (w[1] ** 2 + w[2] ** 2)            # 1.0 = upright

class Walker:
    def __init__(self):
        self.gait = Gait()
        self.walking = False
        self.cmd = [0.0, 0.0, 0.0]      # wanted forward speed (m/s), sideways (m/s), turn (rad/s)
        self.v = [0.0, 0.0, 0.0]        # smoothed command actually used
        self.t0 = data.time

    def step(self):
        if getattr(self, "turner", None) is not None:   # staged turn in progress
            self.turner.step()
            return
        g = self.gait
        blend = min(1.0, (data.time - self.t0) / 1.0)  # 1 s blend from pose() crouch to walk stance
        # start / stop stepping smoothly (only stop when both feet are down)
        if self.walking:
            g.amp = min(1.0, g.amp + dt / 0.6)
        else:
            g.amp = max(0.0, g.amp - dt / 0.6)
        if g.amp > 0:
            g.phase = (g.phase + dt / STEP_TIME) % 1.0
        else:
            g.phase = 0.0
        # smooth the speed commands (accel limits)
        for i, lim in enumerate((0.4, 0.3, 1.2)):
            e = self.cmd[i] * g.amp - self.v[i]
            self.v[i] += max(-lim * dt, min(lim * dt, e))

        roll, pitch = body_angles()
        gyro = data.qvel[3:6]                           # body angular velocity (body frame)
        feet, sway = g.feet(self.v)
        ctrl = {}
        for side, sign in (("l", 1), ("r", -1)):
            x, y, lift, yaw, standing = feet[side]
            w = 1.0 if standing else 0.0               # balance feedback only on standing legs
            hold_pitch = LEAN - w * (K_PITCH * (pitch - LEAN) + K_GYRO_PITCH * gyro[1])
            hold_roll = -w * (K_ROLL * roll + K_GYRO_ROLL * gyro[0])
            ctrl.update(leg_ik(side, x, y + sway - sign * HIP_Y, -WALK_HEIGHT + lift, yaw,
                               hold_roll, hold_pitch))
        start = pose(0.0, 0.0)
        for joint, angle in ctrl.items():
            data.ctrl[act(joint)] = (1 - blend) * start[joint] + blend * angle

# ---------------- Staged turn on the spot ----------------
TURN_STEP_DEG = 30.0   # degrees turned per stage (3 stages = 90 degrees)
TURN_SHIFT = 0.030     # weight shift over the standing foot before a foot is lifted (m)
TURN_LIFT = 0.025      # how high a turning foot is lifted (m)
T_TSHIFT, T_TSWING, T_THIPS = 0.2, 0.25, 0.3      # seconds: weight shift, foot move, hip turn (fast, tested)
                       #   safer against pushes during the turn but slower: 0.35, 0.35, 0.5

class StagedTurner:
    """Turns the robot on the spot in stages, each stage TURN_STEP_DEG:
        1. weight onto the RIGHT foot, LEFT foot lifted, turned left and put down
        2. hips (body) turn to the new heading while the weight moves onto the LEFT foot
        3. RIGHT foot lifted, turned left and put down next to the left foot (squared up)
        4. weight back to the middle
    Everything is planned in a floor frame fixed at the start of the turn; the robot turns
    around the point midway between its feet."""
    def __init__(self, total_deg):
        self.yaw0 = heading()
        self.total = math.radians(total_deg)
        self.c = np.array([FOOT_X, 0.0])            # turning point (between the feet), floor frame
        self.w = HIP_Y + FOOT_WIDTH
        self.feet = {"l": [FOOT_X, self.w, 0.0], "r": [FOOT_X, -self.w, 0.0]}   # x, y, yaw
        self.body_yaw = 0.0
        self.done_angle = 0.0
        self.t0 = data.time
        self.stage_start = None
        self.finished = False
        self.next_stage()

    def next_stage(self):
        left = self.total - self.done_angle
        if abs(left) < math.radians(1.0):
            self.finished = True
            return
        step = math.copysign(min(abs(left), math.radians(TURN_STEP_DEG)), left)
        self.a0, self.a1 = self.done_angle, self.done_angle + step
        self.from_l, self.from_r = list(self.feet["l"]), list(self.feet["r"])
        self.stage_start = data.time
        print(f"[TURN ] t={data.time:5.2f}s  stage: {math.degrees(self.a0):4.0f} -> {math.degrees(self.a1):4.0f} deg")

    def foot_goal(self, sign, a):
        c, s = math.cos(a), math.sin(a)
        return [self.c[0] - s * sign * self.w, self.c[1] + c * sign * self.w, a]

    def step(self):
        ramp = lambda x: (1 - math.cos(math.pi * max(0.0, min(1.0, x)))) / 2
        t = data.time - self.stage_start
        shift = 0.0                   # body slide in the body frame, + = toward the left foot
        lift = {"l": 0.0, "r": 0.0}
        T1 = T_TSHIFT; T2 = T1 + T_TSWING; T3 = T2 + T_THIPS; T4 = T3 + T_TSWING; T5 = T4 + T_TSHIFT
        if t < T1:                                   # 1a weight onto the right foot
            shift = -TURN_SHIFT * ramp(t / T1)
        elif t < T2:                                 # 1b left foot turns
            shift = -TURN_SHIFT
            k = (t - T1) / T_TSWING
            g = self.foot_goal(1, self.a1)
            m = ramp(min(1.0, k * 1.2))
            self.feet["l"] = [self.from_l[i] + (g[i] - self.from_l[i]) * m for i in range(3)]
            lift["l"] = TURN_LIFT * math.sin(math.pi * k)
        elif t < T3:                                 # 2 hips turn, weight moves to the left foot
            k = ramp((t - T2) / T_THIPS)
            self.body_yaw = self.a0 + (self.a1 - self.a0) * k
            shift = -TURN_SHIFT + 2 * TURN_SHIFT * k
        elif t < T4:                                 # 3 right foot turns and squares up
            shift = TURN_SHIFT
            k = (t - T3) / T_TSWING
            g = self.foot_goal(-1, self.a1)
            m = ramp(min(1.0, k * 1.2))
            self.feet["r"] = [self.from_r[i] + (g[i] - self.from_r[i]) * m for i in range(3)]
            lift["r"] = TURN_LIFT * math.sin(math.pi * k)
        elif t < T5:                                 # 4 weight back to the middle
            shift = TURN_SHIFT * (1 - ramp((t - T4) / T_TSHIFT))
        else:
            self.done_angle = self.a1
            self.next_stage()
            if self.finished:
                return self.hold()
            return self.step()
        self.apply(shift, lift)

    def hold(self):
        self.apply(0.0, {"l": 0.0, "r": 0.0})

    def apply(self, shift, lift):
        # body position in the floor frame: turning point + body offset, plus the weight shift
        by = self.body_yaw
        cb, sb = math.cos(by), math.sin(by)
        bx = self.c[0] + cb * (-FOOT_X) - sb * shift
        byy = self.c[1] + sb * (-FOOT_X) + cb * shift
        roll, pitch = body_angles()
        gyro = data.qvel[3:6]
        ctrl = {}
        for side, sign in (("l", 1), ("r", -1)):
            fx, fy, fyaw = self.feet[side]
            dx, dy = fx - bx, fy - byy
            x = cb * dx + sb * dy                    # foot seen from the (turned) body
            y = -sb * dx + cb * dy
            standing = lift[side] == 0.0
            w = 1.0 if standing else 0.0
            hold_pitch = LEAN - w * (K_PITCH * (pitch - LEAN) + K_GYRO_PITCH * gyro[1])
            hold_roll = -w * (K_ROLL * roll + K_GYRO_ROLL * gyro[0])
            ctrl.update(leg_ik(side, x, y - sign * HIP_Y, -WALK_HEIGHT + lift[side], fyaw - by,
                               hold_roll, hold_pitch))
        for joint, angle in ctrl.items():
            data.ctrl[act(joint)] = angle

# ---------------- Robot position helpers ----------------
def heading():
    return math.radians(torso_yaw_deg(data.qpos[3:7]))

def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi

def follow_line(walker, p0, line_yaw, speed):
    """Walk along the line through p0 with direction line_yaw. Returns distance done along it."""
    dx, dy = data.qpos[0] - p0[0], data.qpos[1] - p0[1]
    along = dx * math.cos(line_yaw) + dy * math.sin(line_yaw)
    cross = -dx * math.sin(line_yaw) + dy * math.cos(line_yaw)          # + = left of the line
    want_yaw = line_yaw - max(-0.5, min(0.5, 2.0 * cross))              # steer back onto the line
    err = wrap(want_yaw - heading())
    walker.cmd = [speed * max(0.0, 1 - abs(err) / 0.5), 0.0, max(-0.6, min(0.6, 2.0 * err))]
    return along, cross

# ---------------- The three tests ----------------
class CourseTest:      # (a)
    name = "(a) command course"
    LEG1, LEG2 = 2.0, 1.0      # metres: forward, (turn 90 left), forward
    def __init__(self, walker):
        self.w = walker
        self.stage = "wait"
        self.p0 = None
        self.result = None
    def update(self):
        w, t = self.w, data.time
        if self.stage == "wait" and t >= 0.5:
            self.p0 = (data.qpos[0], data.qpos[1]); self.yaw0 = heading(); self.t_start = t
            c, s = math.cos(self.yaw0), math.sin(self.yaw0)
            self.corner = (self.p0[0] + self.LEG1 * c, self.p0[1] + self.LEG1 * s)
            self.target = (self.corner[0] - self.LEG2 * s, self.corner[1] + self.LEG2 * c)   # to the LEFT
            w.walking = True; self.stage = "forward 2 m"
            w.gait.amp = 0.5                           # get going quickly
            print(f"[TEST a] start. Target = ({self.target[0]:.2f}, {self.target[1]:.2f})")
        elif self.stage == "forward 2 m":
            along, _ = follow_line(w, self.p0, self.yaw0, COURSE_SPEED)
            if along >= self.LEG1 - 0.05:              # stop a bit early, the body coasts ~5 cm
                self.stage = "turn left 90"; print(f"[TEST a] t={t:.1f}s  {self.LEG1:g} m done -> turning")
        elif self.stage == "turn left 90":
            # first stop walking and stand still, then turn in stages
            if w.gait.amp > 0 or w.walking:
                w.cmd = [0.0, 0.0, 0.0]; w.walking = False
            elif getattr(w, "turner", None) is None:
                w.turner = StagedTurner(math.degrees(wrap(self.yaw0 + math.pi / 2 - heading())))
            elif w.turner.finished:
                err = wrap(self.yaw0 + math.pi / 2 - heading())
                if abs(err) > math.radians(3):          # feet slipped a little: one more stage
                    w.turner = StagedTurner(math.degrees(err))
                else:
                    w.turner = None
                    w.gait.phase = 0.0; w.v = [0.0, 0.0, 0.0]
                    w.walking = True
                    self.stage = "forward 1 m"
                    print(f"[TEST a] t={t:.1f}s  turn done ({math.degrees(heading() - self.yaw0):.1f} deg) -> forward {self.LEG2:g} m")
        elif self.stage == "forward 1 m":
            along, _ = follow_line(w, self.corner, self.yaw0 + math.pi / 2, COURSE_SPEED)
            if along >= self.LEG2 - 0.05:
                w.cmd = [0.0, 0.0, 0.0]; w.walking = False; self.t_stop = t
                self.stage = "stop"; print(f"[TEST a] t={t:.1f}s  {self.LEG2:g} m done -> stopping")
        elif self.stage == "stop" and w.gait.amp == 0 and t - self.t_stop > 0.8:
            err = math.dist((data.qpos[0], data.qpos[1]), self.target)
            used = self.t_stop - self.t_start
            ok = used <= 90 and err <= 0.3 and upright() > 0.6
            self.result = (ok, f"time {used:.1f} s (limit 90), final error {err*100:.1f} cm (limit 30)")
            self.stage = "done"
    def status(self):
        return f"stage={self.stage}"

class PushTest:        # (b)
    name = "(b) 3 m with sideways pushes"
    PUSH_DV = 0.2
    PUSH_EVERY = 4.0
    PUSH_SIDE = "alternate"     # "alternate", "left" or "right"
    FIRST_PUSH = 4.0            # seconds after the walk starts
    def __init__(self, walker):
        self.w = walker; self.stage = "wait"; self.result = None; self.pushes = 0
    def update(self):
        w, t = self.w, data.time
        if self.stage == "wait" and t >= 0.5:
            self.p0 = (data.qpos[0], data.qpos[1]); self.yaw0 = heading()
            self.t_start = t; self.next_push = t + self.FIRST_PUSH
            w.walking = True; self.stage = "walking"
            print("[TEST b] start walking 3 m, push every 4 s")
        elif self.stage == "walking":
            along, cross = follow_line(w, self.p0, self.yaw0, 0.15)
            if t >= self.next_push:
                # sideways push: change the whole robot's velocity by 0.2 m/s, alternating
                # left / right, perpendicular to the robot's heading
                if self.PUSH_SIDE == "alternate":
                    d = 1 if self.pushes % 2 == 0 else -1
                else:
                    d = 1 if self.PUSH_SIDE == "left" else -1
                yaw = heading()
                data.qvel[0] += -math.sin(yaw) * self.PUSH_DV * d
                data.qvel[1] += math.cos(yaw) * self.PUSH_DV * d
                self.pushes += 1; self.next_push += self.PUSH_EVERY
                print(f"[PUSH ] t={t:5.1f}s  push #{self.pushes} to the {'LEFT' if d > 0 else 'RIGHT'} (dv=0.2 m/s)")
            if upright() < 0.6:
                self.result = (False, f"FELL at t={t:.1f}s"); self.stage = "done"
            elif along >= 3.0:
                used = t - self.t_start
                self.result = (used <= 60, f"3 m in {used:.1f} s (limit 60), {self.pushes} pushes survived, "
                                           f"{abs(cross)*100:.0f} cm off the line")
                w.walking = False; self.stage = "done"
            elif t - self.t_start > 60:
                self.result = (False, f"only {along:.2f} m in 60 s"); self.stage = "done"
    def status(self):
        return f"stage={self.stage} pushes={self.pushes}"

class SpeedTest:       # (c)
    name = "(c) 3 m at 0.25 m/s command"
    def __init__(self, walker):
        self.w = walker; self.stage = "wait"; self.result = None
    def update(self):
        w, t = self.w, data.time
        if self.stage == "wait" and t >= 0.5:
            self.p0 = (data.qpos[0], data.qpos[1]); self.yaw0 = heading(); self.t_start = t
            w.walking = True; self.stage = "walking"
            print("[TEST c] start, commanded speed 0.25 m/s")
        elif self.stage == "walking":
            along, _ = follow_line(w, self.p0, self.yaw0, 0.25)
            if upright() < 0.6:
                self.result = (False, f"FELL at t={t:.1f}s"); self.stage = "done"
            elif along >= 3.0:
                used = t - self.t_start
                self.result = (used <= 20, f"3 m in {used:.1f} s (limit 20), average {3/used:.3f} m/s (need 0.15)")
                w.walking = False; self.stage = "done"
            elif t - self.t_start > 20:
                self.result = (False, f"only {along:.2f} m in 20 s"); self.stage = "done"
    def status(self):
        return f"stage={self.stage}"

class DemoCourse(CourseTest):   # short version of (a) for showing the judges
    name = "demo: forward 0.6 m, turn 90 left, forward 0.4 m"
    LEG1, LEG2 = 0.6, 0.4

TESTS = {"a": CourseTest, "b": PushTest, "c": SpeedTest, "demo": DemoCourse}
LAST_KEY = None
HOLD_LAST = 1e9        # after the last test the robot keeps standing until you close the window

# ---------------- Start already crouched (same as twist_body.py) ----------------
def reset_robot():
    mujoco.mj_resetData(model, data)
    for joint, angle in pose(0.0, 0.0).items():
        data.qpos[model.joint(joint).qposadr[0]] = angle
        data.ctrl[act(joint)] = angle
    data.qpos[2] = START_HEIGHT
    mujoco.mj_forward(model, data)

def run_one(key, viewer=None):
    reset_robot()
    walker = Walker()
    test = TESTS[key](walker)
    print(f"\n========== TEST {test.name} ==========")
    last_print = -1.0
    last_draw = 0.0
    wall0, sim0 = time.time(), data.time
    while test.result is None:
        if viewer is not None and not viewer.is_running():
            return None
        test.update()
        walker.step()
        mujoco.mj_step(model, data)
        if upright() < 0.6 and test.result is None:
            test.result = (False, f"FELL at t={data.time:.1f}s")
        if viewer is not None and time.time() - last_draw >= 1.0 / FPS:
            viewer.sync()                              # draw FPS times a second, not every 2 ms step
            last_draw = time.time()
        t = data.time
        if t - last_print >= 0.5:                      # debug output twice per second
            if viewer is not None and last_print >= 0:
                rtf = (t - last_print) / max(1e-6, time.time() - last_wall)
            else:
                rtf = 0.0
            last_wall = time.time()
            last_print = t
            roll, pitch = body_angles()
            print(f"[DEBUG] t={t:5.1f}s  pos=({data.qpos[0]:+.2f}, {data.qpos[1]:+.2f}) m  "
                  f"heading={torso_yaw_deg(data.qpos[3:7]):+6.1f} deg  "
                  f"cmd=({walker.v[0]:.2f} m/s, {math.degrees(walker.v[2]):+4.0f} deg/s)  "
                  f"roll={math.degrees(roll):+4.1f} pitch={math.degrees(pitch):+4.1f}  "
                  f"upright={upright():.2f}  " + (f"speed={rtf:4.2f}x  " if viewer is not None else "") + test.status())
        if viewer is not None:
            # keep to PLAYBACK_SPEED x real time. Sleep only when > 5 ms ahead: on Windows every
            # sleep lasts at least ~15 ms, and sleeping after each 2 ms step made it crawl
            ahead = (data.time - sim0) / PLAYBACK_SPEED - (time.time() - wall0)
            if ahead > 0.005:
                time.sleep(ahead)
            elif ahead < -0.2:                         # computer too slow: don't try to catch up
                wall0, sim0 = time.time(), data.time
    ok, msg = test.result
    print(f"[RESULT] TEST {test.name}: {'PASS' if ok else 'FAIL'}  -  {msg}")
    if viewer is not None:                             # keep showing the final pose
        if key == LAST_KEY:
            print("[INFO] All done. The robot keeps standing - close the viewer window to finish.")
        end = time.time() + (HOLD_LAST if key == LAST_KEY else 2.0)
        last_draw = 0.0
        wall0, sim0 = time.time(), data.time
        while time.time() < end and viewer.is_running():
            walker.step(); mujoco.mj_step(model, data)
            if time.time() - last_draw >= 1.0 / FPS:
                viewer.sync(); last_draw = time.time()
            ahead = (data.time - sim0) / PLAYBACK_SPEED - (time.time() - wall0)
            if ahead > 0.005:
                time.sleep(ahead)
    return ok

def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    choice = (args[0] if args else TEST).lower()
    keys = ["a", "b", "c"] if choice == "all" else [choice]
    global LAST_KEY
    LAST_KEY = keys[-1]
    results = {}
    if "--headless" in sys.argv:
        for k in keys:
            results[k] = run_one(k)
    else:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            for k in keys:
                results[k] = run_one(k, viewer)
                if results[k] is None:
                    break
    print("\n========== SUMMARY ==========")
    for k, ok in results.items():
        print(f"  test {k}: {'PASS' if ok else ('stopped' if ok is None else 'FAIL')}")

if __name__ == "__main__":
    main()
