# Mystery boxes

An experiment beside Percy's pick-and-place project. Percy gets boxes that look identical but differ in mass, slipperiness and where the weight sits. It cannot see these properties. It can only touch a box, compare what happens with what it expected, and choose what to try next.

**Question.** Can a robot use its own uncertainty to choose informative physical experiments, without ever being told any physical property?

Percy holds five theories, each a small network trained on the same touches. Where the five disagree, at least some are wrong, so the outcome will teach something.

## Plan

Approved on 22 December 2026, before the five predictors were trained. Step 2 was changed on 26 and 29 December 2026, before anything in it was built or measured. Only step 1 is built, and it [passed](#step-1-result).

| Step | What | Pass |
|---|---|---|
| 1 | Five predictors learn from random touches. Given earlier touches on a box and the next touch, they predict what Percy will feel and see. | They disagree more when they are about to be wrong, on boxes heavier than any in training. |
| 2 | Curling: did that touch teach me enough? Two jobs on one box, one more important. The first touch is chosen for Percy, and half of those secretly fail. He picks one more, then does both jobs. Details in [curling.md](curling.md). | First the gate below. Then Percy's choice beats a random touch, the best fixed routine and going by the biggest doubt. |
| 3 | Sequences. A model that predicts step by step, so that Percy can imagine several actions in a row and pick the best plan. Touches now have a cost, and Percy may stop early. | Better than acting without a plan and than predicting that nothing changes. Error is reported against the length of the sequence. |
| 4 | Zero gravity. One group trained on Earth, one on both, with equal amounts of data. | Open question: does Percy change which touch it picks? The goal must be a new one, because nothing stops a sliding box there. |
| 5 | Looking: a camera and hidden objects. | Not designed yet. |

If step 1 fails, stop and rethink.

**The gate for step 2.** Before any chooser is built, a check shows whether choosing touches matters at all. The gap it needs is set before anyone looks. If the gap is not reached, Percy goes on to step 3 and the game is not redesigned. A player who only feels the box plays the check. The proposed gap of 6 points, and 3 points for the exam, are not confirmed: they are measured first, see [curling.md](curling.md).

*Changed on 29 December 2026.* The first plan had touch costs and stopping at any time in step 2, and would have changed the task if the gate failed. None of that holds any more.

**What changes from step 2 on.** Each network also predicts how large its own error will be (see open doubt 2). New data is made with box rotation and hand position, pushes along y, and longer runs without putting the box back (for step 3 only). A touch is described by the path of the hand, where it starts relative to the box, and the grip, so that new kinds of touch fit in. Every later step gets fresh exam boxes, because step 1 opens the current ones.

**Practice.** Reinforcement learning on top of the skill copied from demonstrations is part of the same direction, with its own experiments. It starts after the new demonstrations. Before that, one loophole has to be settled: dragging the cube to the target without lifting it counts as success today, and worked in 20 of 20 tries.

### Step 1, exactly

`scripts/score_mystery.py` checks three things. All three rules and the 0.3 were set before any predictor was trained. The second rule was added last, also before any training.

1. **Skill.** On ordinary boxes the five predictors together have a smaller error than the trivial baseline, with the whole 95% interval on their side. Disagreement between bad predictors means nothing.
2. **Learning from touch.** Each ordinary box's sixth touch is asked twice, with its five earlier touches shown and with them hidden. The error is lower when they are shown, with the whole 95% interval on that side. The box and the answer are the same both times, so only the evidence differs. Without this rule, a network that ignores earlier touches could pass rule 1 by modelling strength better than the baseline does.
3. **Warning.** On heavy boxes, the matched rank correlation between disagreement and error is at least 0.3, and its whole 95% interval is above 0.

The score also prints the error on the same questions with the five touches taken from another box. This is not judged. If it is no worse than with the right box, the network uses nothing specific to the box.

*Matched* means that a question is only compared with questions about the same kind of touch, after removing what strength and the number of earlier touches explain. Without this, step 1 is too easy: a hard shake causes more error and more disagreement than a gentle one, whatever the box. An early version of the score gave the trivial baseline +0.28 in zero gravity. The current one gives it 0.

Errors are measured against the outcome without sensor noise, in noise sizes: 1 means as large as the noise.

## Step 1 result

**Passed on 22 December 2026.** The rules above were fixed before the five predictors were trained. The numbers come from `scripts/score_mystery.py`.

| Set | Error | Baseline | Disagreement | Matched correlation (95% interval) |
|---|---|---|---|---|
| ordinary | 1.24 | 1.55 | 0.48 | +0.33 (0.28 to 0.39) |
| heavy | 5.70 | 7.07 | 1.72 | **+0.39 (0.33 to 0.45)** |
| zero gravity | 10.66 | 11.25 | 0.96 | +0.34 (0.31 to 0.37) |

1. **Skill: yes.** 1.24 against 1.55 on ordinary boxes.
2. **Learning from touch: yes.** On the sixth touch the error is 1.06 with the earlier touches shown and 1.60 with them hidden, a difference of 0.54 (0.49 to 0.60). With touches from another box it is 1.89.
3. **Warning: yes.** +0.39 on heavy boxes, against a mark of 0.3.

**The averages hide two things.** This was looked at after the score, so it is exploratory.

| Set | Touch | Error | Disagreement | Matched correlation |
|---|---|---|---|---|
| heavy | nudge | 7.12 | 1.95 | +0.71 |
| heavy | lift | 5.58 | 2.04 | +0.29 |
| heavy | shake | 4.25 | 1.16 | +0.17 |
| zero gravity | nudge | 27.52 | 0.95 | **-0.64** |
| zero gravity | lift | 2.38 | 0.97 | +0.79 |
| zero gravity | shake | 2.08 | 0.95 | +0.87 |

- Nudges carry most of the result on heavy boxes.
- **Zero-gravity nudges fail completely.** At the end of the 1.6 s recording, the five predict the box at 9 cm on average and differ by only 0.4 cm. It is really at 44 cm and still moving. Every nudged box in training stopped, so all five expect it to stop.

**Limits.** Simulation only, assumed sensor noise, one network design. Disagreement on heavy boxes is far smaller than the error, so it ranks questions by risk but does not say how wrong an answer is. The three scored sets are now used up. Later steps need new boxes.

## The setup

- **Boxes.** Mass 50 to 300 g, or 400 to 700 g in the heavy set. Friction with the table 0.15 to 0.90. Centre of mass up to 12 mm from the middle along x, in a 4 cm box.
- **Touches.** Nudge, lift or shake, each with a random strength from 0 to 1. The box is put back before every touch, within 2 mm of the same place. Recorded for 1.6 s at 20 Hz.
- **What Percy gets.** Seven joint torques (noise 0.1 Nm) and the box position (noise 2 mm per axis). Both noise levels are assumptions.
- **Sets.** 2000 boxes to train on, 200 for validation, 300 each for test, heavy and zero gravity, with 6 touches per box. No box is in two sets.
- **Hidden truth.** Kept in `data/mystery/truth/`. Only the scoring and `scripts/check_touches.py` open it.

### Physics step

Percy normally simulates in steps of 2 ms. That is too coarse here. Heavy boxes slip out of the fingers at 2 ms and hold at 0.5 ms and 0.25 ms. In zero gravity, an off-centre weight in a shaken 300 g box seemed to give a signal of 55 noise sizes at 2 ms. At 0.5 ms and below it is 0.7. The mystery boxes therefore use 0.5 ms. Compared with 0.25 ms, typical outcomes still differ by 0.6 to 1.6 noise sizes, much of it alike for all boxes.

## What one touch reveals

Share of a property's variation that a decoder trained on the true answers recovers from one touch, on boxes it has not seen. This is what the signal contains, not what Percy can do. Run `scripts/check_touches.py` for the intervals.

| Boxes | Touch | Mass | Friction | Off-centre |
|---|---|---|---|---|
| ordinary | nudge | 0.62 | 0.78 | 0.21 |
| ordinary | lift | 0.99 | 0.43 | 0.00 |
| ordinary | shake | 0.99 | 0.36 | 0.00 |
| heavy | nudge | 0.30 | 0.88 | 0.12 |
| heavy | lift | 0.99 | 0.85 | 0.61 |
| heavy | shake | 0.99 | 0.90 | 0.60 |
| zero gravity | nudge | 0.53 | 0.48 | 0.00 |
| zero gravity | lift | 0.29 | 0.00 | 0.00 |
| zero gravity | shake | 0.84 | 0.00 | 0.00 |

- Step 1 has something to work with: mass and friction both show clearly.
- Lift and shake say nearly the same on Earth, because a shake starts with a lift.
- A lift also reveals friction, in the moment when the box still drags on the table.
- In zero gravity the best touch for mass is a shake instead of a lift.
- The off-centre weight is almost invisible in ordinary boxes, and invisible in zero gravity.

## Open doubts

1. **Step 2 may have too little to choose.** With these touches, one lift and one nudge reveal nearly everything that can be found, and most of the learning happens in the first touch (table below). In a quick test at medium strength, friction from 0.15 to 0.90 changed how far a box slid by about 2 cm, and mass by at most 0.4 cm, so always nudging may be nearly the best plan. This is why step 2 starts with the gate. What could help: faster pushes, two goals that need different knowledge, and pushes along y. The weight sits off-centre along x, so pushes along x barely show it. A push along y, 15 mm off-centre, turned a 150 g box by 40, 10 and 0 degrees for a weight at -12, 0 and +12 mm.
2. **Disagreement is not the same as not knowing.** Five networks trained on the same data can share a mistake and agree on it, most of all far from the training data. They also agree about a box nobody has touched, because all of them then predict the average box. Trial networks on the 200 validation boxes show it. Each box's sixth touch was predicted from none, one or five earlier touches:

    | Earlier touches shown | 0 | 1 | 5 |
    |---|---|---|---|
    | Error of five networks | 1.95 | 1.63 | 1.51 |
    | Their disagreement | 0.32 | 0.66 | 0.42 |
    | Error of networks that also predict a spread | 2.03 | 1.64 | 1.58 |
    | The spread they state | 2.08 | 1.61 | 1.55 |

    These errors are in noise sizes against the noisy recordings, so 1 is the lowest possible, and they cannot be compared with the step 1 score. Disagreement is smallest when Percy knows least. It may still flag strange boxes, which is what step 1 tests, but it cannot say "I have not explored this box yet". The stated spread can, although it mixes not knowing the box with sensor noise.
3. **Noise.** Real torque sensors also drift, and one wrong constant could hide a small box. Here the noise is independent in every step.
4. **Simplifications.** All boxes turn as easily around their centre of mass as an even box. The fingers grip all boxes equally well. The approach to the box is not simulated.
5. **Novelty.** The parts exist in published work. Whether the combination is new has not been checked properly.

## Where things are

| | |
|---|---|
| `percy/mystery/boxes.py` | boxes and touches |
| `percy/mystery/data.py` | making, saving and loading the data |
| `percy/mystery/predictor.py` | the network, and loading the five trained ones |
| `scripts/train_mystery.py` | training the five networks |
| `percy/mystery/baseline.py` | the trivial predictor: what a touch does on average |
| `percy/mystery/scoring.py` | the step 1 score |
| `configs/default.yaml` | the `mystery` section |

    uv run python scripts/make_mystery_data.py          # about 7 minutes with 4 processes
    uv run python scripts/check_touches.py              # what one touch reveals
    uv run python scripts/score_mystery.py --baseline   # the score to beat
    uv run python scripts/train_mystery.py              # the five predictors, into runs/mystery/
    uv run python scripts/score_mystery.py              # their score

Run them from the top folder of the repository.

### Trying another predictor

`percy/mystery/predictor.py` describes the inputs and the output with their shapes, and `load_predictors()` returns the trained networks. This gives the training questions:

    import torch
    from percy.mystery.data import Questions, Scaler, load_touches

    train = load_touches("train")
    scaler = Scaler.fit(train)              # always from the training set
    questions = Questions(train, scaler)    # 12000 questions
    for batch in questions.batches(256, torch.Generator().manual_seed(0)):
        batch.question                      # the four inputs, in order
        batch.next_outcome                  # the answer

Use `validation` for choices along the way. Look at `test`, `heavy` and `zero_gravity` only through the score, and rarely: tuning until the score passes would make it meaningless.
