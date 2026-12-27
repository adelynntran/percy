# Percy

Percy, short for Perseverance, is a simulated robot arm that will learn a pick-and-place task by watching a person do it.

The plan: control a Franka Panda arm in MuJoCo with a bare hand through a webcam, record a few demonstrations, train a small behavior cloning policy on them, and measure how well it places cubes it has never seen.

> **Branch `steady-depth`: not finished.** It makes forward/back hand control steadier: small wobbles are ignored, forward/back is less sensitive, and it is not read while the fingers open or close. Replaying one recorded session gave 31 changes of direction instead of 76, partly because the arm moves less. Nobody has tried it with a live hand yet. The rest of this page is older than the one on `main`.

## Status

This is work in progress. A first policy trained on 21 human demonstrations succeeded in 34 of 100 tries from unseen cube positions (one training run, 120 s per try).

| Part | State |
|---|---|
| Scene: Panda, table, cube, target zone | works |
| Damped least-squares IK controller, driven by keyboard | works |
| Recording and replaying demonstrations (`.npz`, one file per episode) | works, 21 demonstrations recorded by hand so far; warns when the camera is slow |
| Forward/back control from apparent hand size, with keyboard fallback | works |
| Depth noise at a real webcam | [measured](docs/depth_noise.md), one person and one camera |
| Full hand control: thumbs-up to start and stop, pinch gripper, calibration | works |
| Behavior cloning and autonomous mode | works, first results on human demonstrations, window not checked yet |
| Full evaluation | not started |

## Setup

Developed and tested on macOS 15 with Apple silicon. Other platforms are untested. No GPU is needed.

    brew install uv
    uv sync --locked
    uv run python scripts/fetch_assets.py

`uv` installs Python 3.12 if needed, and `uv.lock` pins every package. The last command downloads the robot model at a fixed commit and the hand tracking model with a checksum. Neither is stored in this repository.

## Run

    uv run python scripts/keyboard_control.py      # drive the arm
    uv run python scripts/hand_control.py          # drive it with your hand (webcam)
    uv run python scripts/collect_demos.py         # record demonstrations with your hand
    uv run python scripts/replay_demos.py          # check them by repeating them exactly
    uv run python scripts/train_bc.py              # train the policy on them
    uv run python scripts/check_policy.py runs/bc_human_20_s0.pt   # count successes, no window
    uv run python scripts/run_policy.py runs/bc_human_20_s0.pt     # watch it drive, P to start
    uv run python scripts/measure_depth_noise.py   # webcam depth noise, writes docs/depth_noise.md
    uv run mjpython scripts/inspect_scene.py       # MuJoCo's own viewer, for debugging
    uv run pytest                                  # tests, no webcam needed

Only `inspect_scene.py` needs `mjpython`. The webcam scripts process video locally and never save images. The noise tool keeps hand sizes and timestamps, and hand control keeps five calibration numbers and a log of hand positions, sizes and finger gaps from the latest session, all in `runs/`, which is not part of the repository.

## How the control works

Every action is a small hand movement in x, y and z plus open or close, at 20 Hz. The controller adds it to a target position, then solves for the seven joint angles with damped least squares, which stays stable where plain Jacobian inversion blows up. Teleoperation and the future policy share this controller, so the policy only has to learn where to move the hand and when to grip.

The arm's position servos would trail a moving target by about 20 mm at 0.2 m/s. Velocity feedforward brings that below 1 mm, and a regression test keeps it there.

A scripted pick-and-place in `percy/scripted.py` checks that the task can be solved. It reads the cube position directly and is a test tool, not a result.

## Training and autonomous mode

`train_bc.py` fits a small network (three hidden layers of 256) to the steps where the person was steering. It holds out a tenth of the demonstrations, whole episodes at a time, and writes `runs/bc_SOURCE_COUNT_sSEED.pt`. The count includes the held-out ones. Useful options are `--demos 10` to use a random 10 demonstrations and `--seed 1` for another training run.

The checkpoint also stores the input normalization, the recording settings, the source of the demonstrations and the cube positions they used. Loading it with different settings fails, and so does testing on a cube position it was trained on. Recording counts cube positions up from 0, and testing starts at 10000.

The network predicts the next 8 actions (0.4 s) and carries them out before looking again. Predicting one action at a time (`chunk: 1` in the config) often froze above the cube or carried it past the target. The validation loss did not show this, so judge a policy by its successes, not its loss.

To see where on the table it works, draw a map from several training runs on the same demonstrations. It writes a picture and a CSV with every try, sorts the failures, and checks whether the pattern is more than chance:

    uv run python scripts/map_policy.py runs/bc_human_21_s*.pt

To test the pipeline without a person, use scripted demonstrations. They are kept in their own folder and marked as scripted, and human and scripted ones cannot be mixed:

    uv run python scripts/make_scripted_demos.py --count 50
    uv run python scripts/train_bc.py --dir data/scripted --demos 20
    uv run python scripts/check_policy.py runs/bc_scripted_20_s0.pt --max-seconds 30

On 20 scripted demonstrations, three training runs succeeded in 80, 73 and 55 of 100 tries from unseen cube positions, with 30 s per try. Tries get 120 s by default, because people are slower than the script. This only shows that the pipeline works. It says nothing yet about learning from a person.

## Layout

    configs/default.yaml   all settings
    percy/                 scene, controller, environment, demo files, hand and depth input,
                           policy, training, rollouts
    scripts/               things to run
    tests/                 automated checks
    docs/                  measurements and release notes

## Licence

All rights reserved, please ask before using this code. The downloaded models and packages keep their own licences, listed in [THIRD_PARTY.md](THIRD_PARTY.md).

## Credits

See [THIRD_PARTY.md](THIRD_PARTY.md).
