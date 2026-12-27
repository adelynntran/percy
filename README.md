# Percy

Percy, short for Perseverance, is a simulated robot arm with two projects:

1. **Copying a person.** I steer a Franka Panda arm in MuJoCo with my bare hand through a webcam. A small network learns pick-and-place from 21 of those demonstrations. It succeeds in **25%** of tries from cube positions it has never seen.
2. **Knowing when it might be wrong.** Percy touches boxes that look identical but differ inside, and predicts what the next touch will do. On boxes heavier than any it trained on, its doubt rises with its errors. In zero gravity it is sure and wrong.

Everything runs on a laptop without a GPU. No real robot is involved.

I came up with Percy and lead the project. I chose the research direction, recorded the demonstrations, wrote the outcome predictor network and approved the pass marks before training. AI assistants wrote most of the other code and tests, and helped me design the experiments.

## Does Percy know when it is wrong?

**Question.** Boxes differ in mass, slipperiness and where the weight sits, and Percy is never told any of it. Can it learn about a box by touching it, and does its doubt warn of its mistakes?

**Test.** Five networks train on nudges, lifts and shakes of 2000 simulated boxes. Given earlier touches on a box, each predicts what the arm will feel and where the box will go in the next touch. How much the five disagree is Percy's doubt. The three pass marks were [committed](https://github.com/adelynntran/percy/commit/e0b6b8c) before the five networks were [trained](https://github.com/adelynntran/percy/commit/9a3e835).

| Boxes not used in training | Result | Pass mark | |
|---|---|---|---|
| Ordinary: prediction error | 1.24, against 1.55 for predicting what such a touch does on average, whatever the box | better than that baseline | pass |
| Ordinary: error on the sixth touch | 1.06 with the five earlier touches shown, 1.60 with them hidden | better when shown | pass |
| Heavier than any in training: rank correlation between doubt and error | +0.39 (95% interval 0.33 to 0.45) | at least 0.3 | pass |

Errors are in noise sizes: 1 is as large as the assumed sensor noise. The correlation compares only touches of the same kind, after removing what the strength of the touch and the number of earlier touches explain.

**Where it fails.** In zero gravity a nudged box keeps sliding. The five networks agree that it ends up about 9 cm away. After 1.6 s it is really about 44 cm away. On Earth every nudged box stopped, so all five share the same mistake, and agreement hides it.

**Limits.** This is simulation only, with assumed sensor noise and one network design. Nudges carry most of the result on heavy boxes. Percy's doubt there is much smaller than its real error (1.72 against 5.70), so it can rank predictions by risk but not say how wrong they are.

[Full method, results and open doubts](docs/mystery_boxes.md). To reproduce it, about 10 minutes on a laptop after [setup](#setup):

    uv run python scripts/make_mystery_data.py     # simulate the touches
    uv run python scripts/train_mystery.py         # train the five networks
    uv run python scripts/score_mystery.py         # score them against the pass marks

## Copying a person: status

This is work in progress. Ten networks, trained on the same 21 human demonstrations from different random starts, succeeded in **244 of 960 tries (25%)** from 96 unseen cube positions, with 120 s per try. Single networks ranged from 10% to 44%. An earlier version of this page reported 34 of 100. That was one network, and a better one than most.

The [success map](docs/success_map.png) shows where on the table it works and how it fails. In 412 of the 716 failures Percy never lifted the cube, and in 217 it held the cube over the target without letting go. My demonstrations and the trained networks are not in this repository, so these numbers cannot be reproduced from a clone.

| Part | State |
|---|---|
| Scene: Panda, table, cube, target zone | works |
| Damped least-squares IK controller, driven by keyboard | works |
| Recording and replaying demonstrations (`.npz`, one file per episode) | works, 21 demonstrations recorded by hand so far; warns when the camera is slow |
| Forward/back control from apparent hand size, with keyboard fallback | works |
| Depth noise at a real webcam | [measured](docs/depth_noise.md), one person and one camera |
| Full hand control: thumbs-up to start and stop, pinch gripper, calibration | works |
| Behavior cloning and autonomous mode | works, first results on human demonstrations, window not checked by hand yet |
| Success against the number of demonstrations, and cubes outside the taught area | not started |
| Mystery boxes: learning from touch, and doubt | step 1 of 5 done |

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

Every action is a small hand movement in x, y and z plus open or close, at 20 Hz. The controller adds it to a target position, then solves for the seven joint angles with damped least squares, which stays stable where plain Jacobian inversion blows up. Teleoperation and the policy share this controller, so the policy only has to learn where to move the hand and when to grip.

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

On 20 scripted demonstrations, three training runs succeeded in 80, 73 and 55 of 100 tries from unseen cube positions, with 30 s per try. Tries get 120 s by default, because people are slower than the script. This only shows that the pipeline works. It says nothing about learning from a person.

## Layout

    configs/default.yaml   all settings
    percy/                 scene, controller, environment, demo files, hand and depth input,
                           policy, training, rollouts
    percy/mystery/         mystery boxes: touches, data, predictor, scoring
    scripts/               things to run
    tests/                 automated checks
    docs/                  measurements and release notes

## Licence

All rights reserved, please ask before using this code. The downloaded models and packages keep their own licences, listed in [THIRD_PARTY.md](THIRD_PARTY.md).

## Credits

See [THIRD_PARTY.md](THIRD_PARTY.md).
