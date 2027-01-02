# Chess neural net

A small neural net that judges chess positions, trained on scores from the [Lichess position database](https://database.lichess.org/#evals), plus a search that uses it to play.

## [Play against it in your browser](https://eshooper2008-cyber.github.io/chess-neural-net/)

You play White, and you choose how many moves ahead it looks, from 1 to 5.

[![The play page, with the board on the left and the controls on the right](docs/img/play.png)](https://eshooper2008-cyber.github.io/chess-neural-net/)

<!--story-->
## How it works

![Lichess database, position, inputs, neural net, win chance, search](docs/img/pipeline.png)

The net only answers one question: how likely is White to win from here? The search does the rest. It tries moves, asks the net about the positions they lead to, and plays the move with the best outcome.

## The data

Every training position comes from the [Lichess evaluation database](https://database.lichess.org/#evals): about 419 million positions scored by Stockfish, free and in the public domain. This project uses 2.18 million of them. Each line holds a position and Stockfish's score for it:

```json
{"fen": "7r/1p3k2/p1bPR3/5p2/2B2P1p/8/PP4P1/3K4 b - -",
 "evals": [{"pvs": [{"cp": 69, "line": "f7g7 e6e2 ..."}], "depth": 46}]}
```

`fen` is the board, `cp` is the score in hundredths of a pawn from White's side, and `depth` is how far Stockfish looked. The deepest score is the one the net learns from.

### Turning a board into numbers

![A board next to its 64 by 12 grid of inputs, with the bishop on c4 highlighted](docs/img/encoding.png)

Each of the 64 squares gets 12 inputs, one for every kind of piece, and at most one of them is switched on. Numbering the pieces 0 to 11 instead would tell the net that a white king is eleven times a black knight. One more input says whose turn it is, because the same board can be winning or losing depending on who moves. That makes 64 × 12 + 1 = 769 inputs.

### Turning a score into a target

![An S-shaped curve from Stockfish's score to White's chance of winning](docs/img/target.png)

Being 12 pawns ahead is hardly better than being 8 ahead, so scores are squashed into a chance of winning with `sigmoid(cp / 250)`. That lets the net spend its effort on close positions.

## The net

![769 inputs, two layers of 256 neurons, one output](docs/img/network.png)

Three layers and 263,169 weights. It trains with backpropagation: guess, compare with Stockfish, and nudge every weight to make the error smaller.

## The first net memorized its answers

The first run, [`chess_bot.py`](https://github.com/eshooper2008-cyber/chess-neural-net/blob/main/chess_bot.py), took 100,000 steps on 1 million positions. The loss settled at about 0.52. The lowest possible is about 0.50, because even perfect answers cost something when the target is a probability, so it looked nearly finished.

Then it played. On move 3 it ignored a free knight, and ten moves later it gave up its queen for one.

![First net unseen loss 0.134 against 0.015 on training positions; retrained net 0.068 against 0.047](docs/img/memorized.png)

On positions it had trained on, it was off by 5 percentage points on average. On new ones, it was off by 12. It had seen each position about 410 times and learned them by heart, and in a real game almost every position is new.

## The fix: more positions, fewer steps

![Loss on unseen positions falling from 0.080 to 0.068 over 6,240 steps](docs/img/training.png)

The same net was retrained with four changes:

| | First net | Retrained net |
|---|---|---|
| Positions | 1 million | 2.18 million |
| Steps | 100,000 | 6,240 |
| Learning rate | fixed at 0.001 | shrinks from 0.001 to 0 |
| Held-out test positions | none | 50,000 |

This cut the loss on unseen positions in half, and it shows on the board. This is the same position from move 3:

![The first net plays Nf6; the retrained net plays exf3 and wins the knight](docs/img/knight.png)

Head to head, both looking 3 moves ahead:

![19 wins, 1 draw and 4 losses for the retrained net](docs/img/match.png)

The retrained net is the one on the play page.

## What it learned

![A density plot of the net's answers against Stockfish's, mostly along the diagonal](docs/img/predictions.png)

Darker means more positions, and a perfect net would sit on the dashed line. The faint column at 50% is positions Stockfish calls dead even that the net thinks someone is winning.

Nobody told it what the pieces are worth. Taking pieces off the board and asking again shows that it worked out the order for itself:

![Pawn 0.41, knight 0.83, bishop 1.20, rook 1.43, queen 2.68](docs/img/pieces.png)

These come from fairly even positions, and they are smaller than the textbook 1, 3, 3, 5 and 9.

It also has opinions about squares. Moving a lone white knight around the board shows it likes advanced, central squares and dislikes the back rows and the left edge:

![A board of scores, highest around e7, f6 and h6, lowest on a1, a2 and b1](docs/img/squares.png)

## Looking ahead

The net can't see tactics. It judges a board as it stands, so a queen that is about to be taken still counts as a queen. Search fixes that by playing the moves out.

![Positions visited by depth, with and without pruning](docs/img/search.png)

Checking every line gets expensive fast. Once a reply already refutes a move, the other replies don't matter, so the search skips them. This is alpha-beta pruning, and it gives the same answer for far less work. At 1 move ahead the pruned search visits more positions, because it also plays out captures to the end. Without that, it would take a defended pawn with its queen and think it had won a pawn.

## Trying evolution

![Winners score about 57% in their own games and about 51% when retested](docs/img/evolution.png)

Could the net improve by playing itself? Each generation made 20 slightly changed copies, had each play the parent 40 times from random openings, and kept the best one if it also won a retest.

The winners were mostly lucky. They averaged 57% in their 40 games but only 51% over 200 new ones, and just 1 of 12 passed. The final net scored 50.1% against the one it started from over 600 games, so evolution gained nothing measurable here.

## How strong is it?

Not very, yet. It played Stockfish turned down to its weakest rated setting, 1320, with Stockfish given 0.05 seconds a move:

| Looking ahead | Games | Won | Drawn | Lost |
|---|---|---|---|---|
| 1 move | 30 | 1 | 0 | 29 |
| 3 moves | 17 | 4 | 1 | 12 |

That's a small sample, so it's a rough guide. Looking further ahead clearly helps.

## What's next

- **More positions.** Only about half a percent of the database has been used, and more data has helped the most so far.
- **Evolution that averages all the copies** instead of keeping one, so no game is wasted.
<!--end-->

## Files

- [`chess_bot.py`](chess_bot.py): the first training run, which loads the data, builds the net and trains it
- [`docs/`](docs): the play page, with the retrained weights in `net.bin`

To run `chess_bot.py` you need PyTorch, an NVIDIA GPU, and part of [the Lichess file](https://database.lichess.org/#evals) saved uncompressed as `chess_data.jsonl`.

## Credits

Positions and scores: [Lichess](https://database.lichess.org/) (CC0), evaluated with [Stockfish](https://stockfishchess.org/). Piece drawings: Colin M.L. Burnett ([CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)). Typeface: Archivo (SIL Open Font License).
