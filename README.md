# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/khaliefk/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/khaliefk/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the [make.fun bounty "Undervisited Radar: Rank the Next Roblox Breakout"](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4). The program reads one simulated snapshot of Roblox game records from `/input/<id>.in` and writes a ranked list of at most 10 eligible game ids (under 25,000 visits) to `/output/<id>.out`: the games most likely to pass 100,000 visits within the next 30 days, likeliest first.

## Approach

The snapshots come from a simulator with four week kinds (quiet, normal, viral, and weeks where nothing breaks out), growth episodes of limited duration, one-day spikes that fade, launch bursts that mostly fade, and staying power that shows noisily in the favorites share and average session length. The program mirrors that structure:

- **Level and growth.** For each eligible game it estimates the current daily level and the log growth rate from the nonzero daily counts (count-weighted regression, recent window blended in, shrunk for short histories). One-day spikes, a jump of more than 4x in a single day off a flat baseline, are cut back to the pre-spike baseline plus a decaying residue, because spikes collapse instead of compounding.
- **Projections.** Three 30-day projections feed the model: growth persisted, level held (with a retention discount for young games, whose launch level rarely holds for a month), and growth damped after a duration set by staying power, youth, and platform drift.
- **Breakout probability.** An ensemble of three logistic models (different L2 strengths, fitted on the twelve public practice snapshots) scores each game from 36 features: the projection ratios, trajectory shape (slopes, curvature, fit noise, slope significance, late acceleration, fade from peak), staying power (favorites share, session length, and their interaction), age and launch shape, and the platform drift.
- **Week kind and list length.** The median log-slope of established games (25,000+ visits) separates the week kinds cleanly in the practice data: viral about +0.027, normal about 0, quiet about -0.01, empty about -0.023. The list length is chosen by simulation: draw a week kind from the drift, a breakout count from that kind's range, and a breakout set by probability-weighted sampling, then keep the length that passes the most of the 0.2/0.4/0.6 score bars. Empty weeks therefore return an empty list unless a candidate is overwhelming, and viral weeks fill all 10 slots.

Everything is deterministic (fixed simulation seed), standard library only, no network. Worst observed runtime is about 0.14 s per snapshot including interpreter start, well inside the 2 s cap.

## Practice results

Scored with the kit checker (`node examples/reference/checker/pack/main.ts`) against the public examples:

| case | score | bar | result |
|------|-------|-----|--------|
| ex1 | 1.0000 | 1 | pass |
| p01 (quiet) | 0.2346 | 0.4 | fail |
| p02 (quiet) | 0.4329 | 0.4 | pass |
| p03 (quiet) | 0.7654 | 0.4 | pass |
| p04 (normal) | 0.4935 | 0.4 | pass |
| p05 (normal) | 0.6448 | 0.4 | pass |
| p06 (normal) | 0.5546 | 0.4 | pass |
| p07 (viral) | 0.7975 | 0.4 | pass |
| p08 (viral) | 0.9364 | 0.4 | pass |
| p09 (viral) | 0.8390 | 0.4 | pass |
| p10 (empty) | 1.0000 | 0.4 | pass |
| p11 (empty) | 1.0000 | 0.4 | pass |
| p12 (empty) | 1.0000 | 0.4 | pass |

12 of 13 public examples pass. Leave-one-snapshot-out validation of the same pipeline passes 10 of 12 practice snapshots, which is the estimate used to pick the model size and the list-length rule. The one full-fit miss, p01, ranks its strongest breakout second behind a fading launch; its two breakouts include a declining three-day launch that the snapshot barely separates from similar launches that died.

## Run

`python3 main.py` reads every `/input/*.in` and writes the matching `/output/*.out`. `MAKEFUN_INPUT_DIR` and `MAKEFUN_OUTPUT_DIR` override the directories for local testing, and `python3 main.py <in> <out>` runs a single file.

MIT licensed.
