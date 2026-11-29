# Level 1 — Balance and Lift One Leg (L1)

## 1. What this program is meant to show

This program controls the ROBOTIS OP3 humanoid in MuJoCo. It demonstrates two abilities:

1. **Recovering balance after a push.** The robot is pushed forward, backward, left or right and tries to return to a stable standing state.
2. **Standing on one leg.** It shifts its weight onto the supporting foot, lifts the other foot, holds it up, and then places it back on the floor.

The challenge sheet defines a fall as the torso dropping below 70% of its standing height or the torso touching the ground. It asks for forward and backward pushes, followed by a left-foot lift and a right-foot lift.

## 2. What the challenge asks for

According to the hackathon problem statement, L1 requires:

- Survive a forward push at about 4 seconds and a backward push at about 8 seconds.
- Each push changes the robot's speed by **0.4 m/s**.
- On command, hold the left foot at least **3 cm above the ground for 5 seconds**.
- Then do the same with the right foot.
- Simply standing still is not enough: the robot must actively respond to the pushes.

The supplied script's automated test mode checks pushes in four directions at several strengths (0.3, 0.4 and 0.5 m/s), then checks left and right foot lifts. The official judging test and seed may differ, so use the official test kit for the final check.

## 3. How the controller works — in simple terms

### A. It watches the robot

The program reads the robot's body orientation and movement from MuJoCo. It estimates whether the torso is upright, which way the body is tilting, and how quickly it is moving.

### B. It decides whether a correction is needed

If the robot is beginning to tip, the controller first tries small corrections through the hips and ankles. If leaning alone is not enough, it can take a recovery step in the direction needed to catch the body.

### C. It uses the feet as the support base

When both feet are on the ground, they form the support area. When one foot is lifted, the other foot must carry the robot's weight. Before lifting, the controller shifts the body over the foot that will remain on the ground.

### D. It plans the leg movement

The `leg_ik()` function converts a desired foot/ankle position into hip, knee and ankle joint targets. In everyday language: it works backwards from “where should the foot go?” to “how much should each joint bend?”

### E. It applies pushes

The `Pusher` applies a short force to the robot. The test mode applies pushes in the four directions. In the interactive viewer, arrow keys can also apply pushes.

## 4. Important ideas behind the physics

- **Centre of mass (COM):** the balance point of the robot. If this point moves too far beyond the foot or feet supporting the robot, it starts to fall.
- **Support area:** the patch of floor covered by the supporting foot or feet. Two feet give a wider support area than one.
- **Momentum:** a moving robot does not stop instantly when a push ends. It still has motion to manage.
- **Friction:** grip between the feet and floor helps prevent unwanted sliding and twisting.
- **Recovery step:** when a lean correction is not enough, moving a foot to a new position creates a new support area under the moving body.

A useful everyday comparison is standing on a bus: a small lean can be corrected by shifting your body, but a stronger disturbance may make you take a step.

## 5. Main settings in the code

| Setting | What it changes |
|---|---|
| `PUSH_SPEED` | Size of a push in the interactive viewer |
| `PUSH_TIME` | How long the push is applied |
| `CROUCH` | Amount of bend in the standing knees |
| `FOOT_FRICTION` | How strongly the feet grip the floor |
| `STEP_TIME` | Time for a left-and-right recovery step cycle |
| `LIFT_HEIGHT` | Requested foot lift height |
| `LIFT_HOLD` | How long the raised foot is held |
| `COM_SHIFT` | How far the body shifts toward the supporting foot |

These are tuning values, not guaranteed pass results. Change one setting at a time and record what happens.

## 6. How to run

Place this Python file in the same working folder as the supplied `scene.xml` and all model assets referenced by that XML.

Install the packages in the Python environment used for the project:

```bash
python -m pip install mujoco numpy
```

Run the interactive simulation:

```bash
python L1-Balancing_with_lift_leg.py
```

Run the script's automated push and foot-lift checks:

```bash
python L1-Balancing_with_lift_leg.py --test
```

The test mode prints a `[RESULT]` line for each push direction/strength and for each foot-lift test. Save the full terminal output as evidence. A printed PASS means that particular script check passed; it does not replace the official judging run.

## 7. Interactive controls

- Arrow keys: push the robot forward, backward, left or right.
- Double-click the left leg: request a left-foot lift.
- Double-click the right leg: request a right-foot lift.
- Double-click the torso/body: apply a push.
- Backspace or the viewer Reset control: reset the simulation.

## 8. What to record for the submission

- A short video showing the forward/backward push response.
- A short video showing the left foot and right foot held up in turn.
- The terminal output from `--test`.
- The maximum tilt/upright readings and whether the robot returned to standing.
- Any failed direction or lift attempt, together with the setting changed and the result after the change.

## 9. Known limitations / points to verify

- The file reads MuJoCo model state; it does not define a separate physical accelerometer sensor in this Python script.
- Results depend on the exact `scene.xml`, robot model, MuJoCo version and simulation settings.
- The script's automated checks are its own checks. Confirm the final behavior with the official test kit and the exact judging setup.
- Do not report a level as passed unless the full required test has actually been run and the result log/video has been saved.

## 10. File and model requirements

Required at runtime:
- `L1-Balancing_with_lift_leg.py`
- `scene.xml`
- Every XML and mesh asset referenced by `scene.xml`

The script loads `scene.xml` by filename, so run it from the directory where that file is available.
