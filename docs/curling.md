# Step 2: curling

**Approved by Adelynn on 22 December 2026, before anything was built, measured or trained:**

1. The egg goal is added.
2. If adapting does not help in check B, Percy moves on to step 3. The game is not redesigned.
3. The easier exam for claim A. Percy has to beat the best routine only if check B shows that adapting matters.

Not yet confirmed: the numbers in the pass marks (15%, 3 points and the rest). Everything else is still a draft.

*Probed* means a few pushes on made-up boxes. Nobody has measured how much choosing helps, because the pass marks come first.

## The two claims

- **A. Percy picks touches that suit the goal,** using his own doubt, without being told which touch shows what.
- **B. Percy adapts.** What he just felt changes what he touches next, and that beats the best fixed routine.

**Step 2 is mainly about A.** B only helps if the best second touch depends on the first result, and I found no strong physical reason for that here. I tried one: a longer box with a hidden balance point, so that Percy would have to search. *Probed:* a single middle push already gives the point away (correlation 0.97). Real dependence comes when the box is **not** put back, because each touch then changes where the next one starts. That is step 3.

## The game

Percy is told the goal, may touch the box, and then acts once. The box is put back after every touch.

| Goal | Percy sets | What he needs to know |
|---|---|---|
| **Line:** the box stops on a line 4 to 8 cm past the point where the hand stops | speed of the push | slipperiness |
| **Straight:** the box does not turn | where along its side to push | weight position |
| **Egg** (new)**:** lift the box with as little grip as possible, without dropping it | grip force | mass |

Egg is new because pushing shows slipperiness and much of the weight position at once, while mass shows best in a lift. *Probed:* the least grip rises from 0.55 N at 50 g to 3.1 N at 300 g. Slipperiness does not change it.

- **Touches:** push in the middle, left or right, or lift. Each gentle or firm, so eight. Pushes stay at or below 0.25 m/s, lifts always use full grip.
- **Miss points:** 100 is the average miss of the best action without any touch, for each goal. A dropped egg is 200.
- **Aimer:** one per Percy, trained on random touches, then frozen. It predicts how every possible action would end and how unsure it is, and takes the one with the smallest expected miss. Every chooser uses the same aimer, so only the touches differ.

## How Percy chooses

For each possible touch, a small network predicts **how large Percy's own expected miss will be afterwards**, as his aimer states it. He takes the touch with the lowest value. The chooser learns only from his stated doubt and never sees a real miss.

Two controls show whether the doubt did the work. With his doubt values shuffled between touches, he should fall back to random. A twin trained on real misses shows what using doubt costs.

## The checks before building Percy

A **reference player** aims here, not a network. It knows the physics from a table of simulated boxes.

**Gate A: is there anything to choose?** Every player gets exactly one touch, so cost and stopping play no part. The best touch *for each goal* must beat the best single touch *for all goals*, by at least 15% and 3 points, whole 95% interval above zero. I expect a pass, because step 1 already showed that a lift reveals mass better than a nudge. If it fails, change the game.

**Check B: does adapting help?** Up to three touches at 10 points each. The best thinker, who knows the physics but not the box, against the best list for each goal, same mark. Also shown: that list with early stopping, and costs of 5 and 20. If the thinker beats the list but not the list with early stopping, only stopping helped.

*Why 15% and 3 points:* a learned Percy may win only half of what is possible, and 600 boxes should still show 7.5%. That is a guess about the spread. Three points stops a win over an almost perfect player from counting.

## Percy's exam

Five Percys, trained separately, one touch each, 600 fresh boxes.

- **A passes** if at least four of the five each (1) close at least half the distance from a random touch to the best touch for each goal, averaged over the goals, and (2) beat a Percy who takes the touch whose outcome he is least sure of, whatever the goal. Both with the whole 95% interval on their side. Each goal is also shown alone.
- **B is only examined if check B passes.** Percy must then beat the best list with early stopping by 5%, whole interval above zero.

## What could fool us, worst first

1. **A is only a few decisions.** With one touch and nothing felt yet, Percy makes one choice per goal: three in all. 600 boxes do not make that more than three. *Protection:* five separate Percys, and the claim stays small.
2. **A weak opponent.** If the routine ignores the goal, "egg: lift, line: push" looks clever. *Protection:* check B and the exam use the best touches for each goal.
3. **A lucky routine.** The best of 165 lists on 200 boxes is partly lucky and does worse on fresh ones, which flatters the thinker. *Protection:* choose on the 2000 table boxes, each time leaving out the box being played. Use the 200 validation boxes only to see how much it drops.
4. **A reference player that is sure and wrong.** Matching hundreds of noisy numbers would lock onto one box. *Protection:* reduce each touch to a few numbers (slide, turn, average torques), simulate each table box with several put-downs, and count that luck as noise. Fit smooth curves between boxes. On validation, its 80% ranges must hold about 80% of the time, or no gate is run.
5. **Luck in the ending.** *Probed:* 2 mm of placement moves the end of a 6.5 cm slide by about 0.7 cm. *Protection:* repeat each final push five times and average the **misses**, never the end points. Show the score of a player who knows the box.
6. **Doubt that means nothing.** If the aimer's stated doubt is wrong, Percy chooses badly for a reason unrelated to the idea. *Protection:* check it on validation first, and run the two controls.
7. **Practising the answer.** *Protection:* touches are slower than any final push and never test the grip. The hand stops before the line, so it cannot carry the box there.
8. **Sure about strange boxes.** In zero gravity all five networks said 9 cm and the truth was 44 cm. *Protection:* a surprise set, reported but not part of the pass.

One simulator, assumed noise. A pass says nothing yet about a real robot.

## Data

All new, no step 1 boxes. Recorded: torques, box position and rotation, hand position, the hand's path, start and grip, and how each final action ends. Mass and weight position as in step 1. Friction 0.15 to 0.50, because grippier boxes tip against the hand (*probed*). Sets: table and training 2000, validation 200, gate 600, exam 600, surprise 300. The checks need only the first three. The gate and exam sets are opened once each. The final push and the grip need new limits, for this experiment only.

## Who does what

**Adelynn:** the predictor that states its doubt, its training, the aimer's rule and the chooser. **Project lead:** touches and final actions, data, reference player, checks, scoring, tests.

## Still open

1. **Is A worth a step of its own?** *Against:* three choices that a person could make by common sense. *Lead:* yes, as a small first claim. Nobody tells Percy the answer, and step 3 needs the same doubt to work.
2. **How much does one middle push show?** *ARCHER:* both numbers. *Lead:* slipperiness yes, weight position only partly. Within about 6 mm of the middle the box hardly turns. That rarely hurts, because the final push does not turn it there either. So I agree that one push is probably enough for line and straight. Egg is the answer to that.
