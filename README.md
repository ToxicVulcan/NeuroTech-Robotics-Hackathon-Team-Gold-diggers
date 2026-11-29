# NeuroTech-Robotics-Hackathon-Team-Gold-diggers
A humanoid robotic simulation using MuJoCo

------------------------------------------------

Level 1 — Balance and Lift One Leg (L1)
1. What this program is meant to show
This program controls the ROBOTIS OP3 humanoid in MuJoCo. It demonstrates two abilities:

Recovering balance after a push. The robot is pushed forward, backward, left or right and tries to return to a stable standing state.
Standing on one leg. It shifts its weight onto the supporting foot, lifts the other foot, holds it up, and then places it back on the floor.
The challenge sheet defines a fall as the torso dropping below 70% of its standing height or the torso touching the ground. It asks for forward and backward pushes, followed by a left-foot lift and a right-foot lift.

2. What the challenge asks for
According to the hackathon problem statement, L1 requires:

Survive a forward push at about 4 seconds and a backward push at about 8 seconds.
Each push changes the robot's speed by 0.4 m/s.
On command, hold the left foot at least 3 cm above the ground for 5 seconds.
Then do the same with the right foot.
Simply standing still is not enough: the robot must actively respond to the pushes.
The supplied script's automated test mode checks pushes in four directions at several strengths (0.3, 0.4 and 0.5 m/s), then checks left and right foot lifts. The official judging test and seed may differ, so use the official test kit for the final check.

3. How the controller works — in simple terms
A. It watches the robot
The program reads the robot's body orientation and movement from MuJoCo. It estimates whether the torso is upright, which way the body is tilting, and how quickly it is moving.

B. It decides whether a correction is needed
If the robot is beginning to tip, the controller first tries small corrections through the hips and ankles. If leaning alone is not enough, it can take a recovery step in the direction needed to catch the body.

C. It uses the feet as the support base
When both feet are on the ground, they form the support area. When one foot is lifted, the other foot must carry the robot's weight. Before lifting, the controller shifts the body over the foot that will remain on the ground.

D. It plans the leg movement
The leg_ik() function converts a desired foot/ankle position into hip, knee and ankle joint targets. In everyday language: it works backwards from “where should the foot go?” to “how much should each joint bend?”

E. It applies pushes
The Pusher applies a short force to the robot. The test mode applies pushes in the four directions. In the interactive viewer, arrow keys can also apply pushes.

4. Important ideas behind the physics
Centre of mass (COM): the balance point of the robot. If this point moves too far beyond the foot or feet supporting the robot, it starts to fall.
Support area: the patch of floor covered by the supporting foot or feet. Two feet give a wider support area than one.
Momentum: a moving robot does not stop instantly when a push ends. It still has motion to manage.
Friction: grip between the feet and floor helps prevent unwanted sliding and twisting.
Recovery step: when a lean correction is not enough, moving a foot to a new position creates a new support area under the moving body.
A useful everyday comparison is standing on a bus: a small lean can be corrected by shifting your body, but a stronger disturbance may make you take a step.

5. Main settings in the code
Setting	What it changes
PUSH_SPEED	Size of a push in the interactive viewer
PUSH_TIME	How long the push is applied
CROUCH	Amount of bend in the standing knees
FOOT_FRICTION	How strongly the feet grip the floor
STEP_TIME	Time for a left-and-right recovery step cycle
LIFT_HEIGHT	Requested foot lift height
LIFT_HOLD	How long the raised foot is held
COM_SHIFT	How far the body shifts toward the supporting foot
These are tuning values, not guaranteed pass results. Change one setting at a time and record what happens.

6. How to run
Place this Python file in the same working folder as the supplied scene.xml and all model assets referenced by that XML.

Install the packages in the Python environment used for the project:

python -m pip install mujoco numpy
Run the interactive simulation:

python L1-Balancing_with_lift_leg.py
Run the script's automated push and foot-lift checks:

python L1-Balancing_with_lift_leg.py --test
The test mode prints a [RESULT] line for each push direction/strength and for each foot-lift test. Save the full terminal output as evidence. A printed PASS means that particular script check passed; it does not replace the official judging run.

7. Interactive controls
Arrow keys: push the robot forward, backward, left or right.
Double-click the left leg: request a left-foot lift.
Double-click the right leg: request a right-foot lift.
Double-click the torso/body: apply a push.
Backspace or the viewer Reset control: reset the simulation.
8. What to record for the submission
A short video showing the forward/backward push response.
A short video showing the left foot and right foot held up in turn.
The terminal output from --test.
The maximum tilt/upright readings and whether the robot returned to standing.
Any failed direction or lift attempt, together with the setting changed and the result after the change.
9. Known limitations / points to verify
The file reads MuJoCo model state; it does not define a separate physical accelerometer sensor in this Python script.
Results depend on the exact scene.xml, robot model, MuJoCo version and simulation settings.
The script's automated checks are its own checks. Confirm the final behavior with the official test kit and the exact judging setup.
Do not report a level as passed unless the full required test has actually been run and the result log/video has been saved.
10. File and model requirements
Required at runtime:

L1-Balancing_with_lift_leg.py
scene.xml
Every XML and mesh asset referenced by scene.xml
The script loads scene.xml by filename, so run it from the directory where that file is available.
------------------------------------------------
Level 2 — Walk Forward (L2)
1. Purpose
This file creates a repeating forward-walking motion for the ROBOTIS OP3 humanoid in MuJoCo. It is the L2-walk file, not the separate “rag walk” file. The rag-walk version was supplied only as a reference and is not the code documented here.

The current L2-walk.py is a basic gait demonstration: it places the robot in a crouched starting pose, alternates the legs, and prints basic position and upright-status information. It is useful for understanding and tuning the walking pattern.

2. What the challenge asks for
The hackathon problem statement specifies the following L2 target:

Commanded forward speed: 0.10 m/s.
Walk 3 m within 40 seconds.
Sideways drift must be no more than 0.30 m.
At least 5 steps per foot.
No shuffling, sliding or hopping.
At the end, stop and stand still for 5 seconds.
These are the judging requirements. They should not be confused with what the current short gait-demo file automatically measures.

3. What the supplied code currently does
The program:

Loads the MuJoCo scene and creates the simulation data.
Finds actuators by their joint names.
Starts the robot in a crouched pose at a height of 0.28 m.
Runs a repeating gait cycle at 4 cycles per second. One cycle contains a left-leg swing and a right-leg swing.
Fades in the body weight shift, foot lift and stride over different time intervals.
Prints the robot's position, height, upright estimate and gait phase twice per simulated second.
Updates the viewer in real time.
Important: this version does not contain a 3 m goal, a 0.10 m/s speed controller, a 40-second pass/fail scorer, a sideways-drift limit check, a step counter, or a five-second final standing timer. Those checks need to be added or performed by the official test script before claiming that this file alone satisfies the full L2 challenge.

4. How one walking cycle works
The gait has two alternating halves:

First half: the left leg swings while the right leg supports the body.
Second half: the right leg swings while the left leg supports the body.
During a swing:

The hip moves the leg forward.
The knee bends to lift the foot.
The ankle is adjusted with the hip and knee so the foot stays approximately level.
During support:

The foot stays on the floor.
The body shifts sideways toward that supporting foot.
The other leg prepares for its next swing.
The program uses smooth sine and cosine curves rather than sudden joint changes. This makes the motion less abrupt.

5. Physics in simple language
Balance while walking
A person cannot lift one foot and keep the body centred between both feet. The body must move over the foot that stays on the floor. The robot does the same thing using a planned side-to-side shift.

Forward movement
The legs swing forward and backward. The floor pushes back on the planted foot through friction, helping the robot move forward instead of simply sliding.

Why lift the foot?
If the moving foot stays on the floor, it can scrape or drag. Bending the knee raises it so it can move forward and land again.

Why ramp the motion in?
Starting with the full walking motion instantly can disturb the robot. The code gradually increases the side shift, lift and stride so the movement builds up more smoothly.

6. Main settings
Setting	Value in this file	Meaning
SPEED	4.0 cycles/s	How quickly the left-right gait repeats
STRIDE	0.15 rad	Hip swing amount
LIFT	0.20 rad	Extra knee bend during swing
CROUCH	0.5 rad	Base knee bend
LEAN	0.05 rad	Small forward body lean
ROLL	0.06 rad	Side-to-side weight shift
START_HEIGHT	0.28 m	Initial body height
RAMP_ROLL	0.3 s	Time to build up weight shift
RAMP_LIFT	0.5 s	Time to build up foot lift
RAMP_STRIDE	0.8 s	Time to build up stride
These are the values in the uploaded file, not official target values for every L2 judging run.

7. How to run
Keep L2-walk.py, scene.xml and all referenced robot assets in the expected working directory.

Install the Python packages:

python -m pip install mujoco
Run:

python L2-walk.py
The MuJoCo viewer opens. The terminal prints debug information about the robot while the viewer remains open. Close the viewer to stop the demonstration.

8. What to measure for the actual L2 submission
For the judging run, record these values from the official test script or an added measurement/logger:

Measurement	Required result
Forward distance	At least 3.0 m
Average/commanded forward speed	0.10 m/s command
Completion time	40 s or less
Sideways drift	0.30 m or less
Steps	At least 5 per foot
Final standing period	5 s
Foot behavior	No shuffling, sliding or hopping
A useful video should show the whole robot and the path, with terminal/log output visible or saved separately.

9. Lessons from developing the walk
A fast leg cycle does not automatically mean the robot travels at the required speed. Measure actual distance over time.
Lifting a foot before shifting weight onto the other foot makes falling more likely.
Increasing stride or foot lift too quickly can destabilize the robot.
A visually convincing walk is not enough: the distance, time, drift, step count and final stand must all be checked.
A stop condition must be designed separately from the repeating gait. Otherwise the robot may keep stepping after it reaches the target.
10. Limitations of this file
This is a gait demonstration. It does not yet implement the full challenge's distance-and-time target or the required five-second stand. Do not describe it as a verified L2 pass unless the complete test is run and its measurements meet the criteria.
------------------------------------------------
Level 3 — Steer and Resist (L3 A, B and C)
1. Overview
This single Python program combines all three L3 tasks for the ROBOTIS OP3 humanoid in MuJoCo:

L3(a) — Follow a course: walk forward, turn left by 90 degrees, walk forward again, then stop.
L3(b) — Walk while resisting sideways pushes: travel forward while the simulation gives alternating sideways pushes.
L3(c) — Walk at the faster commanded speed: cover the required distance within the shorter time limit.
The script accepts a, b, c or all as the scenario argument.

2. What the challenge asks for
The hackathon problem statement lists these L3 criteria:

Part	Required task	Time limit
A	Forward 2 m, turn 90° left on the spot, forward 1 m, stop	90 s
B	Walk 3 m while taking a sideways push of Δv = 0.2 m/s every 4 s	60 s
C	Command 0.25 m/s and walk 3 m	20 s; average 0.15 m/s or more
The uploaded combined code sets the A/B/C plans and prints a PASS/FAIL result using its own scoring checks. For B, the code's score checks completion within 60 seconds and at least 3 m of travel; for C, it checks reaching the 3 m distance within 20 seconds. It also reports the maximum sideways drift, but its displayed drift is diagnostic rather than a separate pass condition in the current score function.

3. How the controller works
Every control update follows this order:

Sense: read the robot's position, direction, speed and torso orientation from MuJoCo.
Task: decide whether the current action is walking, turning or stopping.
Speed control: compare requested forward speed with measured speed and make a small stride adjustment.
Heading control: compare the desired direction with the direction the robot is facing and adjust the hip-yaw movement.
Balance: estimate how far the body is moving away from the support area and adjust the legs to bring it back.
Joint targets: send the calculated hip, knee and ankle targets to the actuators.
The code runs the control update every four physics steps. The comments describe this as a 125 Hz control update for the model's configured timestep.

4. The three tasks in plain language
A. Follow a course
The robot first walks 2 m along its starting direction. It then turns 90 degrees to the left while staying roughly in place. Finally, it walks 1 m in the new direction and settles.

The controller tracks both the distance along the intended path and sideways error. If the robot drifts off the line, it adjusts its heading to point back toward the path.

B. Resist sideways pushes
The robot walks forward for 3 m. Every 4 seconds, the simulation changes its sideways velocity by 0.2 m/s. The push direction alternates.

The robot must keep walking, correct its balance and return toward its intended path. It should not simply stop whenever it is disturbed.

C. Faster commanded walk
The robot is asked to walk at a 0.25 m/s command and cover 3 m within 20 seconds. The script uses a speed target and a stride adjustment to help the robot approach the requested speed.

5. Physics explained simply
Centre of mass
The centre of mass (COM) is the point where the robot's weight can be thought of as concentrated. If it moves too far beyond the foot or feet supporting the robot, the robot starts to tip.

Capture point — “where would the robot need to step?”
The controller calculates a simple balance estimate using the COM position and sideways speed. This estimate is called the lateral capture point in the code. It combines:

where the COM is now; and
how far the body may continue moving because it has sideways speed.
This is useful because a robot can be leaning only a little but still be moving quickly enough to fall.

Speed control
The controller compares requested speed with measured forward speed. If the robot is slower than requested, it can increase stride slightly. If it is too fast, it can reduce stride. The change is limited so the leg motion does not jump suddenly.

Heading control
The controller compares the direction the robot should face with the direction it is facing. Hip-yaw movement is adjusted to reduce the difference.

Balance correction
The controller uses a planned side-to-side weight shift and feedback corrections through the leg joints. It also makes a small forward/back correction based on torso pitch.

Friction
The feet need enough grip to push against the floor. If friction is too low, the robot may slide instead of moving its body. The script increases foot friction and adds resistance to foot twisting in the simulation model.

6. Kinematics — how joint movement creates foot movement
The gait function creates joint targets for both legs:

hip pitch moves the leg forward and backward;
knee bend lifts the foot during the swing;
ankle pitch is coordinated with hip and knee so the foot stays approximately level;
hip roll and ankle roll help shift weight sideways;
hip yaw helps change the robot's direction.
The combined L3 controller uses this joint-space gait pattern. It is not the same as a full foot-position inverse-kinematics solver. In simple terms, this controller directly creates coordinated joint angles for the walking pattern rather than asking for an arbitrary foot location and solving all joint angles from that location.

7. Main settings in the uploaded combined file
Setting	Meaning
STEP_CYCLE_HZ	Number of left-right gait cycles per second
CROUCH	Base knee bend
LIFT	Extra knee bend to lift the swing foot
STRIDE_NOM	Normal hip swing used for walking
V_CRUISE	Main forward speed target
KP_V, KI_V	Speed correction strength
K_YAW, K_YAWD	Heading correction strength
KP_Y	Sideways balance correction strength
KP_P, KD_P	Forward/back balance correction
PUSH_DV	Sideways velocity change used for B
PUSH_PERIOD	Time between B pushes
T_LIMIT	Time allowed for each scenario
PLAN	Ordered actions for A, B and C
The exact values are in the Python file. Tune carefully and keep a record of each change.

8. How to run
Place the combined Python file in the same working folder as scene.xml and every asset referenced by that XML.

Install the dependencies:

python -m pip install mujoco
Run one scenario with the viewer:

python "L3-steer_and_resist (a,b,c combines).py" a
python "L3-steer_and_resist (a,b,c combines).py" b
python "L3-steer_and_resist (a,b,c combines).py" c
Run all three scenarios in headless mode and print a summary:

python "L3-steer_and_resist (a,b,c combines).py" all
Run one scenario without the viewer:

python "L3-steer_and_resist (a,b,c combines).py" b --headless
Run with a viewer but without real-time pacing:

python "L3-steer_and_resist (a,b,c combines).py" b --fast
9. Development errors and what they taught us
These are engineering issues identified during development and code review. They are not claims that every item occurred in every final run.

Error 1 — Balance feedback was enabled too late
An earlier controller waited 1.5 seconds before gradually enabling feedback. In a walking robot, the first few steps are already a difficult period. If the robot starts to fall before the correction is active, later feedback cannot undo that fall.

Lesson: bring balance support in early, and use a gentle ramp rather than leaving the robot unsupported at the beginning.

Error 2 — Turning balance feedback off when the robot was already tilted
An earlier condition set the feedback strength to zero when the upright score became too low. That removed the correction precisely when the robot needed help.

Lesson: do not automatically switch off recovery just because the robot is tilted. Use sensible correction limits and safe recovery behavior instead.

Error 3 — Continuing the gait while trying to stop
If the walking phase keeps advancing while the controller is supposed to settle, the legs may continue making walking movements after reaching the target.

Lesson: stopping is a separate control state. Fade out the foot lift and stride, settle the body, and only then count the final stand.

Error 4 — Reaching a target too close to the minimum distance
A controller that stops a few centimetres before the nominal target can fail a “at least 3 m” requirement even if the result looks close.

Lesson: allow a small distance margin, then judge using the actual measured distance rather than the requested target alone.

Error 5 — Confusing a visually good walk with a measured pass
A robot can look as if it is walking well but still miss speed, time, distance or drift requirements.

Lesson: use the terminal log and the official test script. Record measured distance, completion time, number of pushes and maximum drift.

Error 6 — Mixing different versions of the walking code
The project contains several walking and resistance versions. They do not all use the same speed, stride, lift or controller structure.

Lesson: identify the exact file used for each result. This README describes the combined L3 A/B/C file named in this folder, not the separate standalone L3(b) prototype.

10. What to save as evidence
For each part, save:

a video of the complete task, ideally 60 seconds or less as requested by the challenge;
the terminal output showing the scenario and PASS/FAIL line;
measured distance and completion time;
for B, the number/timing of pushes and maximum sideways drift;
a short note of any tuning change and why it was made.
Do not claim PASS based only on a visual demonstration. Run the exact official test setup and keep the logs.

11. Limitations and assumptions
The script reads orientation, position and velocity from MuJoCo's model state. It does not define a separate physical accelerometer sensor in this Python file.
The combined L3 controller estimates COM-related balance information from MuJoCo state. It is not a hardware sensor implementation.
The combined L3 gait uses coordinated joint targets. The separate L3(b) file contains a leg_ik() function, but that does not mean the combined A/B/C file uses that same inverse-kinematics implementation.
The B score in this combined file does not enforce a maximum drift threshold in its pass/fail condition, even though it reports maximum drift. Compare the log with any additional official judging checks.
Simulation results depend on the exact scene, robot model, MuJoCo version and test seed.
------------------------------------------------
OP3 L4 starter controllers
These files were created from the supplied L1/L2/L3 Python sources and the hackathon problem statement.

L4(A) — Rough-ground walking
Run from the directory containing scene.xml and its referenced assets:

python L4A_rough_ground.py --headless
This starts from the supplied L3 walking/controller structure, with a slower gait, shorter nominal stride, and larger swing-knee command intended to improve clearance over bumps up to 1.5 cm. It targets 3.08 m and scores at least 3.00 m within 60 seconds.

Limitation: this is a conservative first controller, not a terrain-aware footstep planner. It does not identify each bump or measure local ground height. It assumes the rough-ground course is already loaded in the scene/test environment. A run on a flat scene does not establish L4(A).

L4(C) — Forward/backward push recovery
Run from the directory containing scene.xml and its referenced assets:

python L4C_push_recovery.py --test
Based on the supplied L1 balance/recovery controller, this test applies Δv=0.7 m/s over 0.1 s, once forward and once backward. It checks whether the robot is upright, nearly stationary, and back in the standing state after the recovery window.

Interactive mode:

python L4C_push_recovery.py
Assumptions and verification status
Python environment has mujoco and numpy installed.
Run from the folder containing scene.xml, or update the model path.
The code expects the OP3 actuator/body names used by your existing scripts.
These are standalone simulation scripts. They do not yet implement the official evaluator's reset() / step() controller-class interface described in the problem statement. The evaluator API was not among the supplied files.
Both scripts have been syntax-checked. They have NOT been run against your local scene.xml, rough-ground scene, or official evaluator. No PASS claim is made.
References
User-provided L1, L2 and L3 source files.
Hackathon Problem Statement, page 3: L4(A) and L4(C).
ROBOTIS MuJoCo Menagerie: https://github.com/ROBOTIS-GIT/robotis_mujoco_menagerie (check the OP3 directory's own licence before redistributing model assets).
------------------------------------------------
