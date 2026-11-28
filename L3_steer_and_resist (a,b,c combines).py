"""
steer_and_resist.py -- OP3 humanoid, MuJoCo, Challenge L3 (steer and resist)

Run (from the folder that contains scene.xml):
    python steer_and_resist.py a            # (a) forward 2 m, turn 90 deg left, forward 1 m, stop
    python steer_and_resist.py b            # (b) 3 m walk while pushed sideways (0.2 m/s every 4 s)
    python steer_and_resist.py c            # (c) 3 m with 0.25 m/s command, must finish in 20 s
    python steer_and_resist.py all          # a, b, c headless, prints a PASS/FAIL summary
    options: --headless (no window, fastest)   --fast (window, not real-time)
If no scenario is given it runs "a".

Each control tick (125 Hz) does:  sense -> task -> speed loop -> heading loop -> balance -> joint targets
See README_steer_and_resist.md for every equation and variable.
"""
import argparse, math, time
from types import SimpleNamespace
import mujoco, mujoco.viewer

SCENE = "scene.xml"

# ============ TUNABLES (units in comments) ============
# gait shape (from walk_forward.py)
STEP_CYCLE_HZ = 4.0      # gait cycles/s (1 cycle = left step + right step -> 8 steps/s)
CROUCH = 0.5             # rad, knee bend of the standing pose
LIFT = 0.20              # rad, extra knee bend to lift the swing foot
LEAN = 0.05              # rad, hip offset that moves the COM forward
ROLL = 0.06              # rad, open-loop sideways weight shift
ROLL_SIGN, ROLL_LEAD = -1, 0.2
START_HEIGHT = 0.28      # m, robot is dropped from here, already crouched
FOOT_FRICTION, FOOT_TORSION = 2.0, 0.05

# speed loop. Open-loop base = the TESTED walk_forward.py values; feedback only trims around them.
STRIDE_NOM = 0.15              # rad, tested stride from walk_forward.py (full speed)
TRIM_MAX = 0.03                # rad, speed loop may change stride by at most +/- this
V_CRUISE, V_MIN = 0.25, 0.06   # m/s
K_APP = 1.5                    # 1/s : v_cmd = K_APP * distance_remaining (slows down near the goal)
KP_V, KI_V = 0.3, 0.5          # rad per m/s, rad per m
STRIDE_SLEW = 0.19             # rad/s = STRIDE_NOM / 0.8 s, the tested fade-in
V_TAU = 0.4                    # s, speed low-pass filter
ENGAGE_T, ENGAGE_RAMP = 1.5, 1.0   # s: after EVERY walk start: pure open-loop walk, then feedback fades in
STAND_T = 0.6                  # s: quiet stand between legs so every walk starts like the tested first one

# heading loop
K_YAW, K_YAWD = 0.3, 0.05      # rad per rad, rad per (rad/s)
Y_WALK, Y_TURN = 0.03, 0.08    # rad, max per-step hip_yaw amplitude (walking / turning in place)
YAW_SLEW = 0.5                 # rad/s
K_CTE = 0.5                    # rad of heading offset per m of sideways path error

# COM balance
TARGET_FRAC = 0.6              # COM target = this fraction of half stance width, toward stance foot
KP_Y, RFB_MAX = 3.0, 0.05      # rad per m ; rad  (lateral COM correction, used against the pushes)
KP_P, KD_P, LFB_MAX = 0.3, 0.03, 0.03  # forward/back (pitch)

CONTROL_EVERY, SYNC_EVERY = 4, 16      # physics steps per control tick / per viewer refresh
PUSH_DV, PUSH_PERIOD = 0.2, 4.0        # m/s, s
T_LIMIT = {"a": 90.0, "b": 60.0, "c": 20.0}
PLAN = {"a": [("walk", 2.0), ("turn", math.pi / 2), ("walk", 1.0)],   # (kind, metres or radians)
        "b": [("walk", 3.05)], "c": [("walk", 3.05)]}   # 3.05 so the robot really covers >= 3.0 m


# ============ small helpers ============
def clamp(v, lo, hi): return max(lo, min(hi, v))
def wrap(a): return (a + math.pi) % (2 * math.pi) - math.pi          # angle -> [-pi, pi)
def slew(cur, target, rate, dt): return cur + clamp(target - cur, -rate * dt, rate * dt)
def yaw_of(q):                                                       # q = (w, x, y, z)
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def gait(phase, a_roll, a_lift, stride, lean, roll_fb, yaw_amp):
    """Joint targets (rad) for the 6 leg joints per side. phase in [0,1): left swings in [0,.5), right in [.5,1).
    stride: hip swing amplitude. yaw_amp > 0 turns the robot LEFT. Right-leg pitch joints are mirrored (sign -1)."""
    out = {}
    for side, sign, offset in (("l", 1, 0.0), ("r", -1, 0.5)):
        ph = (phase + offset) % 1.0
        swing = ph < 0.5
        s = ph * 2 if swing else (ph - 0.5) * 2          # 0..1 progress inside the half cycle
        c = math.cos(math.pi * s)
        hip = -CROUCH / 2 - lean + (stride * c if swing else -stride * c)
        knee = CROUCH + (a_lift * LIFT * math.sin(math.pi * s) if swing else 0.0)
        out[f"{side}_hip_pitch"] = sign * hip
        out[f"{side}_knee"] = sign * knee
        out[f"{side}_ank_pitch"] = sign * (hip + knee)   # keeps the foot flat
        roll = ROLL_SIGN * ROLL * a_roll * math.sin(2 * math.pi * (phase + ROLL_LEAD)) + roll_fb
        out[f"{side}_hip_roll"] = roll                   # + roll moves the COM to the robot's LEFT
        out[f"{side}_ank_roll"] = roll
        out[f"{side}_hip_yaw"] = yaw_amp * (c if swing else -c)   # stance: -Y -> +Y (turns torso), swing: resets
    return out


class Controller:
    def __init__(self, model, data, plan):
        self.m, self.d, self.plan = model, data, plan
        self.dtc = model.opt.timestep * CONTROL_EVERY
        self.lf, self.rf = model.body("l_ank_roll_link").id, model.body("r_ank_roll_link").id
        for g in range(model.ngeom):                     # grippy feet so they do not slide while turning
            if model.geom_bodyid[g] in (self.lf, self.rf) and model.geom_contype[g] > 0:
                model.geom_friction[g] = [FOOT_FRICTION, FOOT_TORSION, 0.0001]
                model.geom_condim[g] = 4
        names = [f"{s}_{j}" for s in "lr" for j in
                 ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ank_pitch", "ank_roll")]
        self.act = {n: model.actuator(n + "_act").id for n in names}
        for n, a in gait(0, 0, 0, 0, LEAN, 0, 0).items():     # start already crouched
            data.qpos[model.joint(n).qposadr[0]] = a
            data.ctrl[self.act[n]] = a
        data.qpos[2] = START_HEIGHT
        mujoco.mj_forward(model, data)
        self.half_width = abs(data.xpos[self.lf][1] - data.xpos[self.rf][1]) / 2   # m (assumes facing +x)
        self.omega = math.sqrt(9.81 / max(data.subtree_com[1][2], 0.1))            # 1/s, LIPM constant
        # state
        self.origin, self.hdg = data.qpos[0:2].copy(), yaw_of(data.qpos[3:7])
        self.phase = self.stride = self.i_term = self.yaw_amp = self.v_fwd = self.pitch_ref = 0.0
        self.a_roll = self.a_lift = 0.0
        self.leg, self.t_settle = 0, None
        self.walk_started, self.t_ready, self.t_walk0 = True, None, 0.0
        self.done, self.t_done, self.t_arrive, self.cross_max = False, None, None, 0.0
        self.st = None
        self.v_cmd = 0.0

    # ---- 1. sense: everything the controller knows about the robot ----
    def sense(self):
        d = self.d
        yaw = yaw_of(d.qpos[3:7])
        c, s = math.cos(yaw), math.sin(yaw)
        R = d.xmat[1].reshape(3, 3)
        vx, vy = d.qvel[0], d.qvel[1]
        self.v_fwd += (vx * c + vy * s - self.v_fwd) * min(1.0, self.dtc / V_TAU)   # filtered forward speed
        com = d.subtree_com[1]
        mid = 0.5 * (d.xpos[self.lf] + d.xpos[self.rf])                              # midpoint of the feet
        lat = -s * (com[0] - mid[0]) + c * (com[1] - mid[1])                         # COM left of feet midpoint (m)
        v_lat = -s * vx + c * vy                                                     # COM leftward speed (m/s)
        self.st = SimpleNamespace(yaw=yaw, pos=d.qpos[0:2].copy(), yaw_rate=d.qvel[5],
                                  xi=lat + v_lat / self.omega,                      # lateral capture point (m)
                                  pitch=-R[2, 0], pitch_rate=d.qvel[4], upright=R[2, 2])
        return self.st

    # ---- 2. task: what should the robot do now? -> (speed cmd, heading target, stepping?, turning?) ----
    def task(self, t, st):
        if self.leg >= len(self.plan):
            return 0.0, self.hdg, False, False
        kind, val = self.plan[self.leg]
        if kind == "walk" and not self.walk_started:
            # stand quietly, then restart the gait from phase 0 (exactly like the tested first start)
            if self.t_ready is None:
                self.t_ready = t + STAND_T
            quiet = (t >= self.t_ready and self.a_lift < 0.02 and self.a_roll < 0.02 and abs(self.yaw_amp) < 0.01)
            if not quiet:
                return 0.0, self.hdg, False, False
            self.phase, self.stride, self.i_term = 0.0, 0.0, 0.0
            self.walk_started, self.t_walk0 = True, t
        settling = self.t_settle is not None
        if kind == "walk":
            hc, hs = math.cos(self.hdg), math.sin(self.hdg)
            rx, ry = st.pos[0] - self.origin[0], st.pos[1] - self.origin[1]
            along, cross = rx * hc + ry * hs, -rx * hs + ry * hc     # distance along / left of the path
            self.cross_max = max(self.cross_max, abs(cross))
            remaining = val - along
            arrived = remaining <= 0.03
            hdg_t = self.hdg if settling else self.hdg - clamp(K_CTE * cross, -0.3, 0.3)
            v_cmd = 0.0 if settling else clamp(K_APP * remaining, V_MIN, V_CRUISE)
            settle_time = 1.0
        else:
            hdg_t, v_cmd = self.hdg + val, 0.0
            arrived = abs(wrap(hdg_t - st.yaw)) < 0.05 and abs(st.yaw_rate) < 0.15
            settle_time = 0.5
        if arrived and not settling:
            self.t_settle = t
            if self.leg == len(self.plan) - 1:
                self.t_arrive = t
        elif settling and t - self.t_settle > settle_time and abs(self.v_fwd) < 0.03:   # leg finished
            if kind == "turn":
                self.hdg += val
            self.origin, self.leg, self.t_settle = st.pos.copy(), self.leg + 1, None
            self.walk_started, self.t_ready = False, None
            if self.leg >= len(self.plan):
                self.done, self.t_done = True, t
        return v_cmd, hdg_t, True, kind == "turn"

    # ---- 3. speed loop: tested stride scaled by v_cmd, plus a small PI trim (only after warm-up) ----
    def speed_loop(self, v_cmd, st, eng):
        if v_cmd > 0:
            base = STRIDE_NOM * clamp(v_cmd / V_CRUISE, 0.3, 1.0)
            e = v_cmd - self.v_fwd
            if st.upright > 0.9:                         # do not wind up while falling
                self.i_term = clamp(self.i_term + KI_V * e * self.dtc, -TRIM_MAX, TRIM_MAX)
            trim = clamp(self.i_term + KP_V * e, -TRIM_MAX, TRIM_MAX)
            target = base + eng * trim
        else:
            self.i_term, target = 0.0, 0.0
        self.stride = slew(self.stride, target, STRIDE_SLEW, self.dtc)

    # ---- 4. heading loop: PD on yaw, output = per-step hip_yaw amplitude ----
    def heading_loop(self, hdg_t, stepping, turning, st, eng):
        ymax = Y_TURN if turning else Y_WALK
        y = eng * clamp(K_YAW * wrap(hdg_t - st.yaw) - K_YAWD * st.yaw_rate, -ymax, ymax) if stepping else 0.0
        self.yaw_amp = slew(self.yaw_amp, y, YAW_SLEW, self.dtc)

    # ---- 5. balance: keep the COM over the support, every tick ----
    def balance(self, st, eng):
        target = -TARGET_FRAC * self.half_width * math.sin(2 * math.pi * (self.phase + ROLL_LEAD)) * self.a_roll
        roll_fb = eng * clamp(-KP_Y * (st.xi - target), -RFB_MAX, RFB_MAX)
        self.pitch_ref += (st.pitch - self.pitch_ref) * min(1.0, self.dtc / 1.0)    # slow average = normal lean
        lean_fb = eng * clamp(-KP_P * (st.pitch - self.pitch_ref) - KD_P * st.pitch_rate, -LFB_MAX, LFB_MAX)
        return roll_fb, lean_fb

    # ---- one control tick ----
    def update(self, t):
        st = self.sense()
        self.v_cmd, hdg_t, stepping, turning = self.task(t, st)
        walking = self.leg < len(self.plan) and self.plan[self.leg][0] == "walk"
        # feedback strength: restarts at every walk start (0 -> 1); full during turns and the final stand
        eng = clamp((t - self.t_walk0 - ENGAGE_T) / ENGAGE_RAMP, 0.0, 1.0) if walking else 1.0
        if st.upright < 0.7:
            eng = 0.0
        self.speed_loop(self.v_cmd, st, eng)
        self.heading_loop(hdg_t, stepping, turning, st, eng)
        # fade rates (1/s): lift fades OUT faster than the weight shift, so no foot is in the air while the COM moves
        self.a_roll = slew(self.a_roll, 1.0 if stepping else 0.0, 1 / 0.3 if stepping else 1 / 0.5, self.dtc)
        self.a_lift = slew(self.a_lift, 1.0 if stepping else 0.0, 1 / 0.5 if stepping else 1 / 0.25, self.dtc)
        self.phase = (self.phase + STEP_CYCLE_HZ * self.dtc) % 1.0
        roll_fb, lean_fb = self.balance(st, eng)
        for n, a in gait(self.phase, self.a_roll, self.a_lift, self.stride,
                         LEAN + lean_fb, roll_fb, self.yaw_amp).items():
            self.d.ctrl[self.act[n]] = a


def course_end(plan, pos0, yaw0):
    p, h = list(pos0), yaw0
    for kind, val in plan:
        if kind == "walk":
            p[0] += val * math.cos(h); p[1] += val * math.sin(h)
        else:
            h += val
    return p


def score(scn, ctl, data, fallen, pushes, target, pos0):
    err = math.dist(data.qpos[0:2], target)
    dist = math.dist(data.qpos[0:2], pos0)
    if fallen:
        ok, why = False, "robot fell"
    elif scn == "a":
        ok = ctl.done and ctl.t_done <= 90 and err <= 0.3
        why = f"end error {err:.2f} m (limit 0.30), finished at {ctl.t_done}"
    elif scn == "b":
        ok = ctl.done and ctl.t_done <= 60 and dist >= 3.0
        why = f"{pushes} pushes, covered {dist:.2f} m, finished at {ctl.t_done} s (limit 60)"
    else:
        ok = ctl.t_arrive is not None and ctl.t_arrive <= 20 and dist >= 3.0
        why = f"covered {dist:.2f} m at {ctl.t_arrive} s (limit 20 s; avg speed {dist / max(ctl.t_arrive or 1e9, 1e-9):.2f} m/s, need >= 0.15)"
    print(f"\n==== L3({scn}) {'PASS' if ok else 'FAIL'}: {why}; max sideways drift {ctl.cross_max:.2f} m ====\n")
    return ok


def run(scn, headless, realtime):
    model = mujoco.MjModel.from_xml_path(SCENE)
    data = mujoco.MjData(model)
    ctl = Controller(model, data, PLAN[scn])
    pos0 = data.qpos[0:2].copy()
    target = course_end(PLAN[scn], pos0, ctl.hdg)
    viewer = None if headless else mujoco.viewer.launch_passive(model, data)
    wall0, n, pushes, sign, next_push = time.time(), 0, 0, 1, PUSH_PERIOD
    fallen, result, last_print = False, None, -1.0
    try:
        while viewer is None or viewer.is_running():
            t = data.time
            if n % CONTROL_EVERY == 0:
                ctl.update(t)
            if scn == "b" and not ctl.done and t >= next_push:       # instantaneous sideways velocity kick
                yaw = yaw_of(data.qpos[3:7])
                data.qvel[0] += -math.sin(yaw) * PUSH_DV * sign
                data.qvel[1] += math.cos(yaw) * PUSH_DV * sign
                pushes, sign, next_push = pushes + 1, -sign, next_push + PUSH_PERIOD
                print(f"   >> push #{pushes} at t={t:.1f}s")
            mujoco.mj_step(model, data)
            n += 1
            if ctl.st is not None and ctl.st.upright < 0.6 and not fallen:
                fallen = True
                print(f"   !! FALLEN at t={data.time:.2f}s")
            if viewer is not None and n % SYNC_EVERY == 0:
                viewer.sync()
                if realtime and data.time - (time.time() - wall0) > 0:
                    time.sleep(data.time - (time.time() - wall0))
            if data.time - last_print >= 1.0 and ctl.st is not None:
                last_print = data.time
                print(f"[{scn}] t={data.time:5.1f} leg={ctl.leg}/{len(ctl.plan)} x={data.qpos[0]:+.2f} "
                      f"y={data.qpos[1]:+.2f} yaw={math.degrees(ctl.st.yaw):+6.1f} v={ctl.v_fwd:+.2f}/{ctl.v_cmd:.2f} "
                      f"stride={ctl.stride:.3f} yawAmp={ctl.yaw_amp:+.3f} xi={ctl.st.xi*100:+5.1f}cm "
                      f"upright={ctl.st.upright:.2f}")
            finished = ctl.done or (scn == "c" and ctl.t_arrive is not None)
            if result is None and (finished or fallen or data.time > T_LIMIT[scn]):
                result = score(scn, ctl, data, fallen, pushes, target, pos0)
                if headless:
                    break
    finally:
        if viewer is not None:
            viewer.close()
    return bool(result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario", nargs="?", default="a", choices=["a", "b", "c", "all"])
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--fast", action="store_true")
    args = ap.parse_args()
    runs = "abc" if args.scenario == "all" else args.scenario
    res = {s: run(s, args.headless or args.scenario == "all", not args.fast) for s in runs}
    print("SUMMARY:", {k: "PASS" if v else "FAIL" for k, v in res.items()})
