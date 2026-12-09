# CBU Autonomous Robot

A robot that escorts students through the CBU Engineering building using a single 2D LiDAR.
Simulation and the learned driver live here. The real robot is a Jetson Orin Nano.

`hallway` is a short practice corridor. `cbu_floor2` is the real TEGR 2nd floor. Training
happens in a fast 2D simulator on the saved map. The same policy runs in Gazebo.

The driver is two pieces. A passing rule picks a lane around a person. A small network turns
the LiDAR scan and that lane into a speed command. The current network is `tegr_dagger_dh_s0`.
Its weights are not in git.

## Jorge, Ashlyn, and scan-only

Same 200 goals on the TEGR floor, 12 Nov. Subgoal 1.5 m ahead. Ashlyn's model is
`tegr_ppo_la15_s0` and Jorge's is `tegr_dagger_dh_s0`. Both use the passing rule, with the
side held for the whole pass. Scan-only is `tegr_dagger_blind_s0`: the same kind of driver,
trained to pass from the laser and a center subgoal, and scored with the rule turned off.

![Jorge, Ashlyn, and the scan-only student on the same 200 goals](docs/jorge_ashlyn.png)

Jorge is ahead of Ashlyn on an empty corridor and crashes less when one person mixes
yielding and crossing. One person walking straight at the robot, and a crowd of four, are
ties between those two. Ashlyn finishes the successful trips about 4 seconds faster.
Scan-only reaches 99% of empty-hall goals. With one person walking straight at the robot it
reaches 52%, about 10 points above either network with the rule turned off (about 41%), and
short of Jorge's 83% with the rule on. The scripted lane follower, which reads the map,
still leads that case at 86.5%. Full times are in `WORKLOG.md`. Older models are in
`docs/MODELS.md`.

## Where things are

| Path | What it is |
|---|---|
| `src/cash_sim/worlds/cbu_floor2.sdf` | TEGR floor in Gazebo |
| `src/cash_sim/worlds/hallway.sdf` | Practice hallway |
| `maps/cbu_floor2.*` | Map the 2D trainer and the passing rule use |
| `src/cash_rl/cash_rl/spec.py` | Observation, action, reward, collision |
| `src/cash_rl/cash_rl/raycast_env.py` | Fast 2D simulator |
| `src/cash_rl/cash_rl/decision.py` | Passing rule |
| `src/cash_rl/cash_rl/train.py` | Training |
| `WORKLOG.md` | Session notes, newest first |

## Setup and how to run

Stack: Ubuntu 24.04 · ROS 2 Jazzy · Gazebo Harmonic · Stable-Baselines3 (PyTorch, CPU).
The 2D simulator, training and evaluation only need Python packages. Gazebo is only needed
for the 3D simulation and the Gazebo evaluation.

### 1. Get the code

Clone `main`. It has the passing rule with wait and body check, the scan
tracker, and the demo-video tools. The repo is the ROS 2 workspace. On WSL,
keep it in the Linux home folder, not under `/mnt/c`:

```bash
git clone -b main https://github.com/leonjorge010/cbu-autonomous-robot.git ~/ros2_ws
cd ~/ros2_ws
```

A Canvas submission zip of this same tree unpacks to the same folder. Move
that folder to `~/ros2_ws`.

### 2. Install and build

On Windows, first install WSL2 with Ubuntu 24.04 (`wsl --install -d Ubuntu-24.04`), then work
inside Ubuntu. Install [ROS 2 Jazzy](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html)
(`ros-jazzy-desktop`) and `ros-jazzy-ros-gz` (Gazebo Harmonic).

```bash
source /opt/ros/jazzy/setup.bash
sudo rosdep init 2>/dev/null; rosdep update
rosdep install --from-paths src -y --ignore-src
pip install --user --break-system-packages --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
colcon build --symlink-install
source install/setup.bash
```

A new terminal needs both setup files again before the commands below:

```bash
source /opt/ros/jazzy/setup.bash
source ~/ros2_ws/install/setup.bash
```

### 3. Run the 2D simulator and evaluation (no Gazebo needed)

Trained weights are not in git (see "Model weights and large files" below).
The scripted controllers `downhill` and `avoider` need no weights, so these run right away:

```bash
# Passing rule + wait + body check on top of the scripted lane follower, one person walking at the robot
ros2 run cash_rl evaluate downhill --map cbu_floor2 --random 200 --pedestrians 1 \
    --encounter-prob 1 --subgoal-lookahead 1.5 --decision-layer --wait --body-check

# Watch a run in a window
ros2 run cash_rl view_env --policy downhill --map cbu_floor2 --goal random
```

With a trained policy, put its zip at `runs/<name>/final_model.zip` and swap it in for `downhill`:

```bash
ros2 run cash_rl evaluate runs/<name>/final_model.zip --map cbu_floor2 --random 200 \
    --pedestrians 1 --encounter-prob 1 --subgoal-lookahead 1.5 --decision-layer
# add --wait --body-check for the full layered driver; --scan-tracks reads people from the LiDAR scan
ros2 run cash_rl demo --policy runs/<name>/final_model.zip --pedestrians 4   # click to place robot/goal
```

Each layer can be switched on in turn (`--decision-layer`, then `--wait`, then `--body-check`)
to reproduce the step-by-step results.

### 4. Train

Output goes to `runs/<name>/` (not committed): `config.json`, TensorBoard logs, `eval.csv`,
`best_model.zip`, `final_model.zip`.

```bash
ros2 run cash_rl train --name my_run --map cbu_floor2 --goal-distance-range 1 25      # PPO
ros2 run cash_rl dagger --pedestrians 1 --encounter-prob 0.7 --name dagger_p1          # DAgger; hallway map unless --map is set
tensorboard --logdir ~/ros2_ws/runs
```

### 5. Gazebo simulation

```bash
ros2 launch cash_sim sim.launch.py world:=cbu_floor2 map:=cbu_floor2 gui:=false
ros2 run teleop_twist_keyboard teleop_twist_keyboard     # 2nd terminal; drive with i j l , k
```

Evaluate a policy in Gazebo in a separate session. Stop the teleop simulation
first: `train_env.launch.py` starts its own headless Gazebo. `evaluate --env gazebo`
scores the hallway door goals, and `HallwayEnv` resets `/world/hallway/...`, so
launch the default world and leave the map on `maps/hallway.yaml`:

```bash
ros2 launch cash_rl train_env.launch.py                                          # terminal 1
ros2 run cash_rl evaluate runs/<name>/final_model.zip --env gazebo               # terminal 2
```

### 6. Demo videos (side-by-side comparison and Blender renders)

```bash
# Same trips: motion policy alone vs. full layered driver (rule + wait + body check)
PYTHONPATH=src/cash_rl python3 src/cash_rl/tools/compare_runs.py tegr_202 tegr_203b 0 30 \
    runs/video/compare.json --policy runs/<name>/final_model.zip
python3 src/cash_rl/tools/compare_clip.py runs/video/compare.json out.mp4 2:150:300:pair

# Record a 2D escort run as JSON, then render it in Blender (Windows Blender from WSL)
PYTHONPATH=src/cash_rl python3 src/cash_rl/tools/export_trajectory.py \
    --policy runs/<name>/final_model.zip --start elevator_1 --goal tegr_226 \
    --pedestrians 6 --tries 50 --out runs/video/elevator1_to_226.json
```

`compare_clip.py` uses OpenCV (`cv2`), which is not in `requirements.txt`.

### 7. Tests

```bash
python3 -m pytest src/cash_rl/test/test_raycast_env.py -q
```

### Model weights and large files

- **Trained weights** (`runs/`) are never committed. Older hallway models are on the
  [GitHub releases](https://github.com/leonjorge010/cbu-autonomous-robot/releases) page
  ([`models-2026-10-15`](https://github.com/leonjorge010/cbu-autonomous-robot/releases/tag/models-2026-10-15),
  [`models-2026-10-14`](https://github.com/leonjorge010/cbu-autonomous-robot/releases/tag/models-2026-10-14)).
  The current TEGR motion networks (`tegr_dagger_dh_s0`, `tegr_ppo_la15_s0`) are not on GitHub;
  they are stored on the lab computer.
- **Optional SLAM Toolbox artifacts.** `maps/hallway.posegraph` (11.7 MB) and
  `maps/hallway.data` (4.7 MB) are the serialized pose graph from mapping the
  practice hallway. They are not needed for training or evaluation, which only
  use the `.pgm` and `.yaml` maps.

