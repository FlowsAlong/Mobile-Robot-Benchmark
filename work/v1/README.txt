PandaOmron joint-wear benchmark v1

Reproduce the published scores
-----------------------------
Unzip into a directory and use it as the working directory. Scoring the bundled
observations needs only Python 3.12 and NumPy (tested with 1.26.4).

    python evaluate.py
    python verify.py

To rebuild trajectories on Apple Silicon with CPython 3.12, create a virtual
environment, activate it, and run

    python -m pip install -r requirements-macos.txt
    python simulate.py
    python evaluate.py
    python verify.py

simulate.py overwrites data/observations.csv and data/manifest.csv in this
directory. evaluate.py rebuilds model.json, summary.json, and episode_scores.csv.
The Mac-specific dependency lock records the environment used for this release.

Task and sampling
-----------------
The robosuite 1.5.2 Lift environment supplies PandaOmron, the robot model and
its controllers. The arm performs a repeatable diagnostic sweep without
grasping. Joint 4 tracks a 0.5 Hz sine wave, +/-0.30 rad about its reset angle.
Every 24 s episode contains 480 samples. The imposed smoothed Coulomb torque
in Nm is -(0.4 + 0.024*(T-20) + wear(t))*tanh(elbow_speed/0.1), sampled at the
start of each 50 ms control interval and held during that interval. The wrist
payload adds mass and centered solid-sphere inertia (4 cm radius) to the
gripper. T is constant in an episode. It parameterizes friction and has no
thermal state dynamics. Torque telemetry adds independent zero-mean Gaussian
noise with 0.08 Nm standard deviation. Data do not represent a real robot.
The forward base has a normalized velocity command. The arm and base motors
and controller run together. The full commanded waveforms are in protocol.py.

Development uses 16 runs covering 20/40 C, 0/1 kg, stationary or single-sine
base, and healthy or linear wear. Calibration uses eight healthy runs at
24/36 C and 0.2/0.8 kg with the same two motion families. Test crosses 29/46 C,
0.45/1.25 kg, two-tone/chirp motion, and healthy/convex/smoothstep wear, with
two distinct seed settings per cell. Convex is a quadratic ramp, smoothstep is
3x^2 - 2x^3. Each family has two onset/duration/peak tuples per protocol.py.
One temperature and one payload extrapolate beyond development and calibration.
Episode IDs route predictions to the scorer. Treat them as opaque and withhold
the manifest and protocol ordering from detectors.

Files and signal timing
-----------------------
data/observations.csv contains detector-accessible telemetry. step is zero-based
and time_s is the end of the interval. target_rad and base_command are the
commands for that interval. Joint angle, speed, actuator torque and forward-base
coordinate are sampled after the step. Torque is generalized simulated actuator
force for the hinge, not measured motor current. data/manifest.csv contains the
private simulation configuration, condition labels and continuous ramp onset
(time when wear starts increasing). model.json stores fitted phase-dependent
coefficients, wear signature, and threshold. episode_scores.csv contains one
first-alarm outcome per held-out episode. summary.json gives breakdowns.

Detector and evaluation
-----------------------
The detector assumes the arm repeats the same known two-second sweep and has a
healthy startup. It ignores the first cycle and averages the next two cycles
at corresponding arm phases for a reference within that episode. The first six
seconds must be healthy. Linear ridge regression fitted on healthy development
runs compensates torque changes for base motion at each phase. A normalized
wear pattern comes from the last two cycles of the development linear ramps.
The detector projects residual torque onto this pattern over a rolling two-second
window. It monitors from 8.0 s and triggers after three consecutive samples over
threshold (first possible alarm at 8.1 s). Calibration sets the threshold to
the maximum rolling score across the eight healthy calibration episodes.
No condition labels, future samples, or paired healthy test trajectories are
inputs to a test prediction.

Each episode latches its first alarm. For wear runs, a first alarm at or before
onset is premature. A wear run with no alarm is missed. Count premature alarms
separately from both timely detections and silent misses. Delay is alarm time
minus true onset, summarized only across post-onset detections. The false-alarm
episode fraction counts healthy runs with any alarm divided by all healthy
test runs. First false alarms per healthy hour divide that count by healthy
time from 8 s until first alarm or episode end. All results are conditional on
this short repeated motion, elbow joint and synthetic friction model.

Scoring a different detector
----------------------------
Use observations for each held-out episode with condition labels hidden.
Submit predictions.csv with columns episode,alarm_s and one row for every
test ID. Leave alarm_s blank for no alarm. Evaluation accepts a first alarm
on the 20 Hz grid in the monitoring window from 8 to 24 s inclusive. Run

    python score_predictions.py predictions.csv

This writes episode_scores.csv and summary.json. Archive a submission's outputs
before scoring another. The supplied predictions.csv is the baseline submission.
data/splits.csv provides the episode IDs and their public development,
calibration or test assignment without publishing condition labels.
