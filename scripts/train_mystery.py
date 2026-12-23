"""Train five Percys on the same touches, each from a different random start."""
from pathlib import Path

import torch
from torch.nn.functional import mse_loss

from percy.mystery.data import Questions, Scaler, load_touches
from percy.mystery.predictor import OutcomePredictor

FOLDER = Path("runs/mystery")
FOLDER.mkdir(parents=True, exist_ok=True)

# The homework (2000 boxes) and the quiz (200 boxes he never trains on)
train = load_touches("train")
scaler = Scaler.fit(train)
homework = Questions(train, scaler)
quiz = Questions(load_touches("validation"), scaler)
quiz = quiz.batch(torch.arange(len(quiz)))

for seed in range(5):
    torch.manual_seed(seed)
    shuffle = torch.Generator().manual_seed(seed)
    net = OutcomePredictor()
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001)

    for epoch in range(30):
        for batch in homework.batches(256, shuffle):
            guess = net(*batch.question)                  # 1. guess
            loss = mse_loss(guess, batch.next_outcome)    # 2. compare
            optimizer.zero_grad()
            loss.backward()                               # 3. find the blame
            optimizer.step()                              # 4. nudge

        if epoch % 5 == 4:
            with torch.no_grad():
                score = mse_loss(net(*quiz.question), quiz.next_outcome)
            print(f"Percy {seed}  epoch {epoch + 1:2}  homework {loss:.3f}  quiz {score:.3f}")

    torch.save(net.state_dict(), FOLDER / f"percy_{seed}.pt")
