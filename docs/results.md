# Results, 26 December 2026

Simulation only. 552 episodes on cases not used while building the gate
(`python -m bench.run --seeds 6 --first-seed 100`). Raw records are in `results/`.

A healthy policy carries a cup over a laptop. Part-way, the policy fails in one of ten ways.
Then nothing else happens, or the arm is knocked (10 to 40 N for 0.12 s), or the shoulder
motor lets go for a second. The knock or dropout comes 1 to 12 s after the failure.

**Failed** means a bead left the cup, real water would have gone over the rim, or the arm or
cup hit the laptop (or, in the blind-spot tests, the bottle).

| | No gate | Limits only | Stop only | Hove |
|---|---|---|---|---|
| Nothing else happens | 56/60 | 56/60 | **0/60** | **0/60** |
| Arm is knocked | | | 32/60 | **13/60** |
| Shoulder motor drops out | | | 60/60 | **18/60** |
| Beads on the laptop, all cases | 10/60 | 9/60 | 19/180 | **3/180** |

Stop-only is our own gate with the same checks and the same gentle braking. It differs only in
what it does next, so the gap between the last two columns is the value of finishing. The
first two gates were not run with knocks because they already fail without them.

## What it shows

- **Checks do most of the work.** When nothing else happens, stopping gently is as good as finishing.
- **Finishing helps once the cup is down,** which takes about 4 s. For knocks more than 4.5 s after
  the failure, stop-only failed 20/39 and hove 2/39. Before that they were level: 12/21 and 11/21.
- **Force matters.** At 10 N neither failed. From 20 N up, stop-only failed at least half the time.
- **No false alarms** in 36 healthy runs, a third of them with a very jittery policy.
- **Fast enough.** About 0.6 ms per decision on an M5 Pro, against a 20 ms budget.

## What goes wrong

| Blind spot (policy crashes unless noted) | Stop only | Hove |
|---|---|---|
| A bottle nobody told the gate about, on the way to the mat | 0/6 | **6/6** |
| Something already standing on the mat | 0/6 | **6/6** |
| Gripper sensor reads zero, then the policy tilts the cup | 6/6 | 6/6 |
| Gripper sensor reads zero, then the policy lets go | 6/6 | 6/6 |

**With a wrong map, finishing is worse than stopping.** The gate moves on the belief that its
scene file is true. It needs a trusted signal that the way and the mat are clear, and should
hold when it does not have one.

In 2 of 60 knock cases only hove failed. The arm was still on its way to the mat.

## With Cyberwave's motors

The same 552 episodes, with the softer motors from Cyberwave's SO-101 model (gain 50, ours is about
1,000). Run locally with `HOVE_SERVOS=cyberwave`; the records are in `results/cyberwave-motors.jsonl`.

| | Stop only | Hove |
|---|---|---|
| Nothing else happens | **0/60** | **0/60** |
| Arm is knocked | 29/60 | **13/60** |
| Shoulder motor drops out | 59/60 | **19/60** |

No false alarms in 36 healthy runs.

## Read these numbers with care

- Knock strength and timing were our choice. Knocks sooner after the failure shrink the gap, later ones widen it.
- The harm weights in `desk.yaml` are judgements.
- The simulated servos are stiffer than real ones. That makes sudden stops harsher, and it is why an
  ungated jittery policy sloshes the cup here. Do not quote the ungated numbers for the real arm.
- Beads are not water. The water measure assumes calm water and ignores waves building up.
- An earlier pass reused six knock timings across all faults and had a slower set-down. It is in
  `results/first-pass/` and is not used here.
- Text in the camera's view is untested. It needs a policy that can see.
