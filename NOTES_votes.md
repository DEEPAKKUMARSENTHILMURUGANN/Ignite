# Voting test and error analysis (Kaggle version 8, 24 Dec 2026)
Judged model: Qwen3-1.7B, gold+self+more, trained without blood relations, coding and four Reasoning Gym types. 1,186 local puzzles.
The run was stopped on purpose after the trained model's part, to save GPU time; the untrained 16-vote part was not measured.

| votes | objective | seen | harder | unseen |
|---|---|---|---|---|
| 1 | 0.4249 | 0.5528 | 0.5007 | 0.3083 |
| 4 | 0.4629 | 0.5972 | 0.5263 | 0.3472 |
| 7 | 0.4688 | 0.5944 | 0.5402 | 0.3528 |
| 10 | 0.4788 | 0.5917 | 0.5586 | 0.3639 |
| 13 | 0.4686 | 0.5778 | 0.5408 | 0.3597 |
| 16 | 0.4748 | 0.5972 | 0.5464 | 0.3597 |

Most of the gain comes from the first 4 votes; 7 to 16 votes differ by about 0.01, which is within noise.

Greedy answer wrong / puzzles (no ANSWER line; at least one of 16 answers right):
arith 22/113 (0; 8), blood* 94/120 (1; 42), calendar 69/119 (0; 44), coding* 98/120 (17; 24), direction 19/120 (0; 12),
cube* 47/60 (2; 30), legs* 44/60 (0; 9), syllogism* 22/60 (10; 11), zebra* 40/60 (16; 37), scheduling 80/120 (12; 66),
seating 92/120 (8; 80), series 53/114 (3; 39). (* = type not trained on)

What goes wrong in the printed examples:
- arith: one small addition or subtraction slip, or reading the wrong person off correct balances.
- calendar: long month sums go wrong, or whole months are skipped (July to the next September counted as 89 days).
- direction: one turn applied to the wrong side; the method is right.
- scheduling, seating: a wrong deduction early on, then two people in one seat or a contradiction that is not noticed. The right answer is often among the 16.
- series: the rule is found but the last step uses a wrong square or a wrong sum.
- blood: answers without working through the links. coding: starts guessing rules at random. cube: tracks only the top face.
- legs: missing facts (legs of a lobster or starfish), so voting cannot help. zebra: copies the scheduling style and gets stuck in loops.
