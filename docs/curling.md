# Step 2: curling

**Approved by Adelynn, before anything was built, measured or trained**

- 22 December 2026: (1) the egg goal is added. (2) If adapting does not help in the check before building, Percy moves on to step 3 and the game is not redesigned. (3) The easier exam for claim A: Percy has to beat the best routine only if adapting matters.
- 26 December 2026: the test "did that touch teach me enough?" is added.

**Not confirmed yet:** the pass marks (6 points before building, 3 points in the exams) and everything marked *new* below.

*Probed* means a few pushes on made-up boxes. Nobody has measured how much choosing helps.

## The claims

- **Warm-up (claim A).** Percy picks a touch that suits the goal, without being told which touch shows what.
- **Main test (claim B).** Percy notices from what he felt that a touch did not teach him enough, and picks his next touch accordingly.

## The game

Boxes look identical. Hidden: mass 50 to 300 g, friction 0.15 to 0.50, weight up to 12 mm off-centre. The box is put back after every touch.

| Job | Percy sets | Needs |
|---|---|---|
| **Line:** the box stops on a line 4 to 8 cm past where the hand stops | speed | slipperiness |
| **Straight:** the box does not turn (warm-up only) | where to push | weight position |
| **Egg:** lift with as little grip as possible | grip force | mass |

- **Touches:** push in the middle, left or right, or lift, each gentle or firm. Pushes stay below 0.25 m/s, slower than any final push. Lifts use full grip. So no touch rehearses a job.
- **Points:** 100 is the average miss of the best action without any touch, for each job. *New:* dropping the egg counts as gripping too hard by the whole range (2.6 N), so that the egg does not swamp the line.
- **Aimer:** one per Percy, trained on random touches, then frozen. It always sees everything that was felt, whoever chose the touch. It takes the action with the smallest expected miss.
- **Chooser:** a small network that predicts, for each touch, how large Percy's own stated expected miss will be afterwards. It takes the lowest and never sees a real miss.

## Warm-up

One job, one touch, nothing felt before. That is only three choices, and similar work exists, so a pass is a small claim. The opponent is the best single touch used for all three jobs.

## Main test: did that touch teach me enough?

1. **Two jobs on one box, one more important.** Either line counts 75% and egg 25%, or the other way round. Percy is told which.
2. **A first touch he did not choose, always of the kind the main job needs:** a push when line counts most, a lift when egg does, with random strength. **Half of them fail:** the hand stops at a random moment before the box has moved or left the table. Percy is not told. The recording always has the same length, and his touch input shows only what was *planned*.
3. **He picks one more touch.** This one always works. Then he does both jobs.

*Why the jobs must differ (new).* With equal jobs, a failed push leaves both unknown, so lifting next is as good as pushing again, and lifting is also right if the push worked. What he felt would not matter. With one main job, a main-job touch that worked should be followed by the other kind, and one that failed should be repeated.

*Why the first touch belongs to the main job (from the skeptic).* If it belongs to the minor job, the best next touch is the main one, whether it worked or not. Such boxes cannot show noticing and would halve the score. 500 of them are run as a control: there, what he felt should make little difference.

**Opponents**

| | Knows | Role |
|---|---|---|
| **The list** | everything Percy knows except what the first touch felt like: the jobs and the exact planned touch, strength included | Percy must beat this one |
| Random second touch | nothing | shown |
| Wrong-job doubt | Percy with his doubts for the opposite weighting | shown, evidence that his doubt did the work |
| Hand-written rule | whether the first touch failed | shown, about the best that noticing can give |

A pass means: "He used what he felt to notice that a touch had not told him enough." It does not mean that he invented the idea of repeating a failed touch, because the hand-written rule can do it too.

## Checks before building Percy

A **reference player** aims and chooses: a table of 2000 simulated boxes, no network. Each touch is reduced to a few numbers, placement luck counts as noise, and smooth curves fill the gaps between boxes. No check is run unless its 80% ranges hold about 80% of the time on validation boxes, and doubling the table changes nothing.

- **Check A:** the best touch for each job against the best single touch for all.
- **Check B:** the reference player choosing with what was felt, against the list.

## Pass marks (not confirmed)

| Check | Pass |
|---|---|
| Check A, check B | at least **6 points** better |
| Warm-up exam, main exam | at least **3 points** better, averaged over **ten** Percys |

Also, the whole 95% interval must be above zero. In the exams it is drawn over the ten Percys first and then over the boxes, not over one big pile. Each Percy has its own training boxes.

*Why 6 and 3 (main test).* Say touches were perfect: one that works removes the whole miss of its job. The best list then repeats the main touch every time. Noticing saves the other 25 points on the half that worked, so **12.5 points is the most anyone could win**. Real touches give less. 6 asks for about half of that. A trained Percy will win only part of what the reference player wins, and I assume half, so 3. This is arithmetic, not a measurement.

*Why 2000 boxes for each check and each exam.* If the difference varies by about 40 points from box to box (a guess), that measures it to about ±1.8. 600 would give ±3.2, too coarse for 3 points.

*Why ten Percys.* If they differ from each other by about 2 points (a guess), five would leave ±2.5 and ten ±1.4. More boxes cannot fix that.

**If check A fails,** there is no warm-up. **If check B fails,** go on to step 3. If the check passes and Percy fails, a twin trained on real misses tells why: if the twin passes, his doubt was the problem.

## What could fool us, worst first

1. **We built the lesson in.** We chose the failures and the job weights so that noticing pays. A pass shows that Percy can notice, not that this matters in real tasks.
2. **Failure may be obvious.** "The box did not move" is easy to feel. The hand-written rule stands beside him, and the claim stays at "notices".
3. **A lucky or weak list.** It is chosen on the table boxes, with the player's own aimer, and scored on others with fresh luck.
4. **A leak.** Percy could win because he sees something the list does not, such as a failure flag, the stopping time or the order of the boxes. Both get the same inputs apart from the sensor recording, and a test checks that.
5. **Luck in the ending.** Each final push is repeated five times and the *misses* are averaged. *Probed:* 2 mm of placement moves the end by about 0.7 cm.
6. **One job hides another.** Every job, weighting and first touch, worked or failed, is shown separately.
7. **A physics artefact.** The final scoring is repeated with finer physics steps on part of the boxes.
8. **Doubt that means nothing.** Stated and real miss are compared for every goal and touch on validation boxes.

## Left out for now

Paying for touches and stopping early were in the first plan. With exactly one touch left to choose, they play no part. They come back in step 3.

## Who does what

**Adelynn:** the predictor that states its doubt, its training, the aimer's rule and the chooser. **Project lead:** touches and final actions, data, reference player, checks, scoring, tests.
