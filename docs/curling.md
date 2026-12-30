# Step 2: curling

**Approved by Adelynn, before anything was built, measured or trained**

- 22 December 2026: (1) the egg goal is added. (2) If adapting does not help in the check before building, Percy moves on to step 3 and the game is not redesigned. (3) The easier exam for claim A: Percy has to beat the best routine only if adapting matters.
- 26 December 2026: the test "did that touch teach me enough?" is added.
- 29 December 2026: (1) If the check before building fails, Percy moves on to step 3. (2) "Did that touch teach me enough?" is the main test. (3) Touch costs and stopping early move to step 3. (4) "Biggest doubt" is back as an opponent that Percy must beat. An earlier version of this file had lost it.
- 29 December 2026, confirmed: 2000 boxes for each check and each exam, ten Percys, the 75/25 split, the reference player who only feels plays the check before building, and the rules for "biggest doubt" and random below.

**Not confirmed: the two pass marks, 6 and 3 points.** Adelynn wants them measured first. Adelynn and a second agent, the mathematician, write down how measurements become marks before anything is measured. The measuring uses separate practice boxes. Until the marks are fixed, no check is run, no Percy is trained and no exam set is opened.

*New* marks what was added on 29 December. The 5-point tie rule and the pass marks started as guesses. *Probed* means a few pushes on made-up boxes. Nobody has measured how much choosing helps.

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
- **Which way (*new*):** every push, touch or final, goes sideways across the table, towards Percy's left (positive y). Step 1 pushed away from Percy (positive x). The weight sits off-centre along x, so a sideways push shows it in how the box turns, and a push along x hardly does (*probed*). Seen along the push, *left* means that the hand touches the box nearer to Percy than its middle, and *right* means farther away.
- **Points:** 100 is the average miss of the best action without any touch, for each job. *New:* dropping the egg counts as gripping too hard by the whole range (2.6 N), so that the egg does not swamp the line.
- **Aimer:** one per Percy, trained on random touches, then frozen. It always sees everything that was felt, whoever chose the touch. It takes the action with the smallest expected miss.
- **Chooser:** a small network that predicts, for each touch, how large Percy's own stated expected miss will be afterwards. It takes the lowest and never sees a real miss. *New:* it predicts this for each job separately. The job weights are applied afterwards.

## The new data (*new*)

Made once, for steps 2 and 3, as Adelynn's plan asks.

- **Hand path instead of touch names.** A touch is described by where the hand starts next to the box, its path and its grip. This is always the *planned* path. Where the hand really went is part of the recording, because in the main test it gives a failed touch away.
- **What is recorded:** joint torques, hand position, and the position and rotation of the box.
- **Longer runs:** a separate set in which several touches follow each other without putting the box back. It is for step 3 only. In step 2 the box is always put back, and no longer run is used for training, checks or exams. Their number and length are not decided yet.

## Warm-up

One job, one touch, nothing felt before. That is only three choices, and similar work exists, so a pass is a small claim. The opponents are the best single touch used for all three jobs, and a random touch.

## Main test: did that touch teach me enough?

1. **Two jobs on one box, one more important.** Either line counts 75% and egg 25%, or the other way round. Percy is told which.
2. **A first touch he did not choose, always of the kind the main job needs:** a push when line counts most, a lift when egg does, with random strength. **Half of them fail:** the hand stops at a random moment before the box has moved or left the table. Percy is not told. The recording always has the same length, and his touch input shows only what was *planned*.
3. **He picks one more touch.** This one always works. Then he does both jobs.

*Why the jobs must differ (new).* With equal jobs, a failed push leaves both unknown, so lifting next is as good as pushing again, and lifting is also right if the push worked. What he felt would not matter. With one main job, a main-job touch that worked should be followed by the other kind, and one that failed should be repeated.

*Why the first touch belongs to the main job (from the skeptic).* If it belongs to the minor job, the best next touch is the main one, whether it worked or not. Such boxes cannot show noticing and would halve the score. 500 of them are run as a control: there, what he felt should make little difference.

**Opponents Percy must beat, each one separately**

| | Knows | Ignores |
|---|---|---|
| **The list**, the best fixed routine | the jobs, their weights and the exact planned touch, strength included | everything the first touch showed: the recording, whether it failed, when the hand stopped |
| **Biggest doubt** | everything Percy knows, what he felt included | the job weights: its rule never uses them |
| **Random second touch** | nothing | everything |

**Shown, not judged**

| | Knows | Role |
|---|---|---|
| Wrong-job doubt | Percy with the two job weights swapped | evidence that the weights are used |
| Hand-written rule | whether the first touch failed | about the best that noticing can give |

### Biggest doubt, exactly (*new*)

It is Percy with a rule that leaves out how much each job counts. It stands for the simple idea "always look into what you know least".

- **Whose doubt:** that of the same Percy it is compared with. Same aimer, same chooser, same first touch and recording, nothing trained extra. In check B it is the reference player's own doubt.
- **About what:** about the two jobs. For each job, the doubt is the miss Percy expects from his best action, given what he has felt.
- **Units:** points, before the job weights. 100 is the average miss of the best action without any touch, so both jobs start at about 100. What counts as 100 is fixed on validation boxes before any check or exam, and is the same for all players.
- **Choice:** it takes the job with the larger doubt, then the touch after which Percy expects the smallest miss on that job. Afterwards the same aimer does both jobs, and the score uses the real 75/25 weights.
- **Ties:** doubts less than **5 points** apart count as equal, and it then takes each job with equal chance. After a failed touch both jobs are about equally unknown, so without this rule tiny errors in the stated doubt would decide. The 5 is a guess. Between touches only exactly equal numbers are a tie, for every player. Nothing is drawn: all tied choices are played and their scores averaged.

This doubt also contains what no touch could teach, such as placement luck. It is the miss he expects, not pure ignorance.

*Why not doubt about how the next touch will feel?* That doubt would be measured in sensor noise. A heavy box changes the torques of a lift by several noise sizes, so such a player would probably prefer lifts because of the units (rough arithmetic, not measured). It would also be drawn to touches that are only unpredictable. Doubt about the jobs is in the same units for both.

**Random, exactly (*new*).** A push or a lift with equal chance, then any touch of that kind with equal chance. Its score is the average over all touches with these chances, so luck plays no part.

**In the warm-up** "biggest doubt" is not an opponent. With a single job there is nothing to weigh, so it would choose exactly what Percy chooses. Percy has to beat the best single touch and random there.

A pass means: "He used what he felt to notice that a touch had not told him enough." It does not mean that he invented the idea of repeating a failed touch, because the hand-written rule can do it too.

## Checks before building Percy

*Who plays (confirmed on 29 December 2026).* The first plan had a cheater who knows the box. A cheater shows what knowing the box is worth, not whether feeling the first touch can pay off, so a player who only feels takes the test instead.

A **reference player** aims and chooses: a table of 2000 simulated boxes, no network. Each touch is reduced to a few numbers, placement luck counts as noise, and smooth curves fill the gaps between boxes. No check is run unless its 80% ranges hold about 80% of the time on validation boxes, and doubling the table changes nothing.

- **Check A:** the best touch for each job against the best single touch for all.
- **Check B:** the reference player choosing with what was felt and the job weights, against the list, its own "biggest doubt" and random (*new*: the last two).

## Pass marks (6 and 3 are not confirmed)

| Check | Pass |
|---|---|
| Check A, check B | at least **6 points** better than each opponent |
| Warm-up exam, main exam | at least **3 points** better than each opponent, averaged over **ten** Percys |

*New:* the same marks hold against every opponent that must be beaten. Missing one of them means that the check or exam is not passed.

Also, the whole 95% interval must be above zero. In the exams it is drawn over the ten Percys first and then over the boxes, not over one big pile. Each Percy has its own training boxes.

*Why 6 and 3 (main test).* Say touches were perfect: one that works removes the whole miss of its job. The best list then repeats the main touch every time. Noticing saves the other 25 points on the half that worked, so **12.5 points is the most anyone could win against the list**. Real touches give less. 6 asks for about half of that. A trained Percy will win only part of what the reference player wins, and I assume half, so 3. This is arithmetic, not a measurement.

*The same sum for the others (new).* All with perfect touches, half of which fail:

| Opponent | After a touch that worked | After a touch that failed | Average loss to a perfect Percy |
|---|---|---|---|
| The list | repeats the main touch, loses 25 | right | **12.5** |
| Biggest doubt | right | both jobs unknown. Loses 50 whenever it picks the minor job | **12.5** if it does so half the time |
| Random | wrong half the time, loses 12.5 | wrong half the time, loses 25 | **18.75** |

For "biggest doubt" the loss is 25 times the share of failed touches after which it picks the minor job. The tie rule aims at half, which gives 12.5. That is not guaranteed (from the skeptic): the first touch is always of the main job's kind, so a small habit such as "a failed push still taught me a little about pushing" changes the share. At a share of 0 it plays like Percy and nobody could beat it. At 1 it loses 25. So the share is always reported, for each job weighting.

Whether 6 and 3 points are within reach is therefore open for each opponent separately.

*Why 2000 boxes for each check and each exam.* If the difference varies by about 40 points from box to box (a guess), that measures it to about ±1.8. 600 would give ±3.2, too coarse for 3 points.

*Why ten Percys.* If they differ from each other by about 2 points (a guess), five would leave ±2.5 and ten ±1.4. More boxes cannot fix that.

**If check A fails,** there is no warm-up. **If check B fails,** go on to step 3. The game is not redesigned. If the check passes and Percy fails, a twin trained on real misses tells why: if the twin passes, his doubt was the problem.

## What could fool us, worst first

1. **We built the lesson in.** We chose the failures and the job weights so that noticing pays. A pass shows that Percy can notice, not that this matters in real tasks.
2. **Failure may be obvious.** "The box did not move" is easy to feel. The hand-written rule stands beside him, and the claim stays at "notices".
3. **A lucky or weak list.** It is chosen on the table boxes, with the player's own aimer, and scored on others with fresh luck.
4. **A leak.** Percy could win because he sees something the list does not, such as a failure flag, the stopping time or the order of the boxes. Both get the same inputs apart from the sensor recording, and a test checks that.
5. **Luck in the ending.** Each final push is repeated five times and the *misses* are averaged. *Probed:* 2 mm of placement moves the end by about 0.7 cm.
6. **One job hides another.** Every job, weighting and first touch, worked or failed, is shown separately.
7. **A physics artefact.** The final scoring is repeated with finer physics steps on part of the boxes.
8. **Doubt that means nothing.** Stated and real miss are compared on validation boxes for every goal and touch, and separately after touches that worked and that failed (*new*). If the doubt is wrong for one job, "biggest doubt" becomes a weak opponent and beating it says little.

## What is built (29 December 2026)

The game pieces: touches, final actions, box sets, points, and the fixed rules for random and "biggest doubt". **Not built:** the reference player, the list, and Adelynn's parts. No player has met an opponent.

| | |
|---|---|
| `percy/mystery/curling.py` | the physics: touches that may fail, and the final actions |
| `percy/mystery/curling_data.py` | the box sets, each with its own seeds, and what a player may see |
| `percy/mystery/curling_scoring.py` | misses, points, the rules for random and "biggest doubt", the verdict |
| `scripts/make_curling_data.py` | makes a set, about 3 s for each box with 4 processes |
| `configs/default.yaml` | the `curling` section |

- **One table of endings for each box.** Every possible final action is played five times, with the box put down slightly differently each time. All players are scored from this table, so they share the same luck.
- **The check and exam sets are locked.** They cannot be made or opened while `pass_marks` in the config is empty.
- **The practice set** is only for measuring before the check. Its boxes are in no other set. Every box gets all four first touches, a push and a lift that worked and that failed, so the cases can be compared box by box.

**Numbers the project lead had to choose, open to change:** touch pushes of 0.10 to 0.25 m/s over 5 cm, starting 1.5 cm before the box. Lifts of 3 to 7 cm. Left and right are 12 mm from the middle. Final pushes of 0.3 to 0.9 m/s, and always 0.6 m/s for *straight*. Noise of 0.5 mm for the hand and 0.02 rad for the box's rotation. 500 validation boxes, and 2000 training boxes for each Percy with six touches each, the first of which fails half the time.

**Seen while building, on a few made-up boxes:**

- A failed touch shows nothing about mass or friction. The weight position shows a trace, below one noise size, because a lopsided box leans a little. The main test does not use it.
- A push that works also shows mass clearly, through the joints. So one push may teach something about both jobs. Noticing would then be worth less than the sums above say.
- Heavy, rough and very lopsided boxes hardly slide past 5 cm even at full speed. Some lines are out of reach for every player.

## Left out for now

Paying for touches and stopping early were in the first plan. With exactly one touch left to choose, they play no part. They moved to step 3 (approved on 29 December 2026).

## Who does what

**Adelynn:** the predictor that states its doubt, its training, the aimer's rule and the chooser. **Project lead:** touches and final actions, data, reference player, checks, scoring, tests.
