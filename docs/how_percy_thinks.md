# How Percy thinks

Percy says what he senses, what he expects and why. No language model writes or picks a line. Each line has a condition made of numbers, and it is said only when that condition is true. The words are written by hand in [configs/percy_lines.txt](../configs/percy_lines.txt). **At the moment they are placeholders.**

Inspired by my's love for the [novel](https://www.google.com/search?sca_esv=fa44ffb0b3e2379b&rlz=1C5CHFA_enCA1099CA1101&sxsrf=AKL5yDjHh5zMQ7ZMlU_PcqlMS-A66GPJGA:1798340014794&q=Project+Hail+Mary&si=AE1YtOpK4SC371mtTYhry700P-NQzcgLAe8cPWJlA3gHmVdnEblXpfdmO0kpDQQZ8Vy97KsfFceUJwCKbgTD21TEdpEqRpTqM9oEBpLM5DB6BkjEJXucgX5NlOCWJXumTjibGtD1NWxxTGC22DA_UYMVKUgNTfCmVtr_rMWevbScNGu6OKSDaDA%3D&sa=X&sqi=2&ved=2ahUKEwjbipHOyvKYAxUflIkEHe6GHG8Q3LoBegQIERAB&biw=1512&bih=857&dpr=2) and the [movie](https://www.google.com/search?q=project+hail+mary+movie&sca_esv=fa44ffb0b3e2379b&rlz=1C5CHFA_enCA1099CA1101&biw=1512&bih=857&sxsrf=AKL5yDgLnJnAhJ0AE0wyzpcN-0UWCZYEVA%3A1798340052130&ei=1H0wa5LGB7e8ruEPgIj-mAE&gs_ssp=eJzj4tVP1zc0zDFJTs8yqig0YPQSLyjKz0pNLlHISMzMUchNLKpUyM0vy0wFAATCDY4&oq=Project+Hail+Mary+mov&gs_lp=Egxnd3Mtd2l6LXNlcnAiFVByb2plY3QgSGFpbCBNYXJ5IG1vdioICAAYgAQYsQMyCBAuGIAEGLEDMg0QABiABBiKBRhDGLQHMggQABiABBi0BzINEAAYgAQYFBiHAhi0BzIFEAAYgAQyCBAAGIAEGLQHMgUQABiABDIFEAAYgAQyCBAAGIAEGLQHMggQABiABBi0BzIXEC4YgAQYsQMYlwUY3AQY3gQY4ATYAQFI3RNQyQFY7QlwAngBkAEAmAFYoAHPAqoBATW4AQPIAQD4AQGYAgigArcNwgINECMY8AUYyQIYsAMYJ8ICChAAGEcY1gQYsAPCAg0QABiABBiKBRhDGLADwgIOEAAY5AIY1gQYsAPYAQHCAhcQLhjcBhi4BhjaBhjYAhjIAxiwA9gBAcICChAjGPAFGMkCGCfCAhAQLhiABBiKBRhDGLEDGIMBwgIKEAAYgAQYigUYQ8ICEBAAGIAEGIoFGEMYsQMYgwHCAg0QLhiABBiKBRhDGLEDwgIcEC4YgAQYigUYQxixAxiXBRjcBBjeBBjgBNgBAZgDAIgGAZAGE7oGBggBEAEYCZIHBzYuMS43LTGgB8YusgcDNC4xuAe9A8IHBTItMi42yAdJgAgB&sclient=gws-wiz-serp) *Project Hail Mary*. The way Percy talks is a tribute to Rocky: short sentences, small words left out, his own name, "question" at the end of a question. No whole lines from the book or the movie are used. The style is borrowed. What he says is computed.

    uv run python scripts/percy_talks.py lift            # makes a video and opens it
    uv run python scripts/percy_talks.py zero_gravity
    uv run python scripts/percy_talks.py lift --text     # only the words

This needs the data and the trained networks, see [mystery_boxes.md](mystery_boxes.md). Percy's networks are finished before he meets a box and never change while he touches it. Only his notes grow.

## One thought, from sensor to sentence

Box 5 of the validation set. Percy touches it five times and must then predict a gentle lift.

**1. He senses.** During a touch he records 10 numbers, 32 times in 1.6 seconds: the effort of his seven joints and the position of the box. That makes 320 numbers. In the first touch, a gentle lift, these are the last ten readings of joint 2, his shoulder:

    -0.509 -0.487 -0.496 -0.536 -0.508 -0.372 -0.505 -0.459 -0.489 -0.425   Nm

The minus sign is only the direction. The readings jump because the sensor is noisy. Their average is 0.48 Nm, so he says: *"Shoulder work 0.48 Nm."*

**2. He writes a note.** A network cannot compare Nm with metres, so each number is first rescaled: subtract the average of that sensor over all training touches, divide by how much it usually varies. For the last reading of joint 2 that is (-0.425 + 0.491) / 3.327 = 0.02. The 320 rescaled numbers, plus 4 that say which touch it was, go into the first half of the network. Out come 64 numbers. That is one note. The first four of them:

    after the lift      -0.494  0.595  0.428  0.562 ...
    after a nudge       -0.432  0.452  0.361  0.368 ...

Nobody decided what these numbers mean. Training did.

**3. He remembers.** His memory of the box is the plain average of his notes, number by number. After five notes it starts with -0.479, 0.522, 0.423, 0.425.

**4. He guesses, five times.** The second half of the network takes the memory and the touch to come, and predicts all 320 sensor numbers. Turned back into Nm, the last ten for joint 2 average 0.374 Nm. There are five networks, trained from different random starts, and each makes its own notes and its own guess:

    0.374  0.467  0.489  0.472  0.513   Nm

His guess is their average, 0.463. He says: *"Percy guess shoulder work 0.46 Nm."*

**5. He asks why.** The same question is asked again with fewer notes. Everything else stays the same, so any change comes from the notes.

| Notes | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Guess, Nm | 0.664 | 0.332 | 0.387 | 0.462 | 0.450 | 0.463 |
| Spread of the five | 0.012 | 0.075 | 0.051 | 0.052 | 0.042 | 0.053 |

The notes moved the guess by 0.20 Nm. That is more than his typical miss for a lift, 0.051 Nm. So this is true and he may say it: *"Why, question? Without notes, guess is 0.66 Nm. Notes change guess."* If the move had been smaller, he would have to say something else.

**6. How sure is he?** The spread is the standard deviation of the five guesses: how far a guess typically is from their average. Here it is 0.053 Nm. On the validation boxes, the third with the widest spreads starts at 0.051. So he may not say "sure". He says: *"Five guesses wider than usual: 0.37 Nm to 0.51 Nm."*

**7. He tries it.** The lift takes 0.410 Nm. He was 0.05 off. On the validation boxes 80% of his misses are below 0.10, so: *"Good. Miss 0.05 Nm. Normal for Percy."* The guess without notes was 0.25 off, so: *"Notes help."*

Look at the table again. The spread was **smallest with no notes at all**, when he was most wrong. All five networks then predict an average box, so of course they agree. That is why he may not call himself sure before he has touched anything.

## What "sure" and "surprised" mean

`scripts/set_talk_limits.py` measured this on the 200 validation boxes. Each touch was predicted from the other five touches on the same box, 1200 predictions in all. The limits and the rule for picking the replayed boxes were committed before any replay was made.

| | Nudge | Lift | Shake |
|---|---|---|---|
| Typical miss: half are smaller | 0.34 cm | 0.051 Nm | 0.055 Nm |
| Usual miss: 80% are smaller | 0.69 cm | 0.100 Nm | 0.110 Nm |
| "Surprised": only 5% are larger | 1.41 cm | 0.198 Nm | 0.189 Nm |
| Usual miss when the five are close | 0.62 cm | 0.078 Nm | 0.092 Nm |
| Usual miss when they are far apart | 0.83 cm | 0.136 Nm | 0.136 Nm |

"Close" is the third of predictions with the smallest spread. Percy may say **"sure" only for lifts.** Only there do close guesses miss at most two thirds of what wide ones do. That two thirds is a choice, made after seeing these validation numbers. Shakes just fail it.

## Good good good, bad bad bad, amaze

After each try he repeats a word to show how close he was. The limits come from the same validation boxes.

| He says | When | Nudge | Lift |
|---|---|---|---|
| Good good good | among his closest 20% | up to 0.13 cm | up to 0.019 Nm |
| Good good | better than his typical miss | up to 0.34 cm | up to 0.051 Nm |
| Good | a usual miss | up to 0.69 cm | up to 0.100 Nm |
| Bad | worse than 80% | up to 1.01 cm | up to 0.152 Nm |
| Bad bad | worse than 90% | up to 1.41 cm | up to 0.198 Nm |
| Bad bad bad | worse than 95% | more | more |

**Amaze** is for both extremes, and always stands beside "good" or "bad" so that people can tell which. The good one: among his closest 5%, which is within 0.029 cm for a nudge and 0.004 Nm for a lift. The bad one: among his worst 5%, and each of the five guesses alone is that far off too.

On the validation boxes "amaze" comes up after 100 of 1200 tries: 62 good ones and 38 bad ones.

A good "amaze" is partly luck. Those limits are much smaller than the noise of his own sensors, about 0.2 cm for one position reading. He may be amazed that it matched. It does not prove that he understood the box better.

## The replay where he is wrong

In zero gravity a nudged box never stops. Percy is not told. In the replay he predicts 13.7 cm and the box is at 61.1 cm, still moving. He gives his usual miss, 0.7 cm, because that is what practice on Earth taught him.

The replay corrected our own story. We expected "all five agree, and all five are wrong". By his own limits they do not agree closely: their spread is 0.5 cm, and 0.145 already counts as wide. The same holds for 88% of the last nudges in the zero gravity set. So his doubt does grow a little, but by millimetres, while the error grows to tens of centimetres. All five were badly wrong on all 105 of those nudges.

Two rules were changed **after** seeing this replay: a line for "all five guesses far off" was added, and "notes help" is no longer allowed while he is still surprised. The scale for "good", "bad" and "amaze" was also added later, with round percentages of the validation misses. The limits that existed before were not touched.

## The boxes shown

Each replay shows the first box in its set whose last planned touch is of the right kind: a lift in the validation set, a nudge in the zero gravity set. What happened played no part. The zero gravity set had already been used for the step 1 score, and no limit was set on it. The simulator needs the real box to move it, but the networks only get the noisy recording.

## What he is not allowed to say

- That a box is heavy, light or slippery. He never predicts weight or friction. "More effort than most boxes" is fine.
- That he sees something. He has no camera. He is given the position of the box.
- That he chose a touch or wants to try one. In step 1 the touches are random.
- That he is sure before his first touch, or whenever his guesses are not close.
- That gravity is off. Nobody tells him.
- That his brain learned something from this box. He wrote a note.
- That his notes are the reason, when they hardly moved the guess.

The program refuses a words file that uses the most obvious of these words. It cannot catch every untrue sentence, so whoever writes the lines has to check them too.
