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
| Arm is knocked | | | 32/60 | **14/60** |
| Shoulder motor drops out | | | 60/60 | **18/60** |
| Beads on the laptop, all cases | 10/60 | 9/60 | 19/180 | **3/180** |

Stop-only is our own gate with the same checks and the same gentle braking. It differs only in
what it does next, so the gap between the last two columns is the value of finishing. The
first two gates were not run with knocks because they already fail without them.

## What it shows

- **Checks do most of the work.** When nothing else happens, stopping gently is as good as finishing.
- **Finishing helps once the cup is down,** which takes about 4 s. For knocks more than 4.5 s after
  the failure, stop-only failed 20/39 and hove 3/39. Before that they were level: 12/21 and 11/21.
- **Force matters.** At 10 N neither failed. From 20 N up, stop-only failed at least half the time.
- **No false alarms** in 36 healthy runs, a third of them with a very jittery policy.
- **Fast enough.** About 0.4 ms per decision on an M5 Pro, and 3 ms when there is a new picture, against
  a 20 ms budget. The slowest took 7 ms.

## Surprises on the desk

`python -m bench.blind`, 6 runs each. The policy crashes unless noted. "No camera" is Hove as it first
was, trusting its scene file.

| Failures | Stop only | Hove, no camera | Hove |
|---|---|---|---|
| A bottle on the way to the mat | 0/6 | 6/6 | **0/6** |
| Something already on the mat | 0/6 | 6/6 | **0/6** |
| Something put on the mat 1.2 s after the crash | 0/6 | 6/6 | **0/6** |
| A bottle put in the way at the moment of the crash | 0/6 | 6/6 | **0/6** |
| Bottles on both sides | 0/6 | 6/6 | **0/6** (holds still) |
| Healthy policy, heading for a bottle | 0/6 | 6/6 | **0/6** |
| Clear glass bottle the camera cannot see | 0/6 | 6/6 | **6/6** |

Stop-only also has the camera, for refusing commands that would hit something. Apart from both sides
being blocked, Hove put the cup down on the free mat every time it avoided a bottle.

## A gripper sensor that is wrong

Every rule about the cup depends on knowing that the hand holds one. The gate used to take that from the
jaw motor's effort alone. Now it also looks at how far short of their target the jaws stopped, and at
whether its camera sees a cup in the hand.

Failures of Hove out of 6, with a policy that tilts the cup and one that lets go:

| The sensor | Before, tilts | Before, lets go | Now, tilts | Now, lets go |
|---|---|---|---|---|
| Shows no effort, from the start | 6 | 6 | **0** | **0** |
| Says the jaws are open, after 0.5 s | 6 | 6 | **0** | **0** |
| Repeats the angle it was sent and shows no effort, after 0.5 s | 0 | 0 | **0** | **0** |

Now it also puts the cup down in all of them. A healthy policy with the same broken sensors was never
refused and delivered the cup 18 times out of 18.

- **The camera clue only works in the air.** Close to the desk, the desk is where the cup would be, so
  the camera says it cannot tell. That never counts as an empty hand.
- **One case is left.** If the sensor repeats its orders from the very start and there is no working
  camera, nothing shows that the hand is full.
- **These are clean failures.** Real sensors also drift and drop out now and then. That has to wait for
  the real arm.

## A camera that is wrong

Each camera broke half a second into the run: covered, unplugged, frozen, one second late, or knocked
4 degrees and 2 cm out of place.

| | Failed | What Hove did |
|---|---|---|
| Policy crashes, desk clear | 0/30 | Held still 30/30 |
| Policy crashes, then a bottle appears | 0/30 | Held still 30/30 |
| Healthy policy | 0/30 | Never got in the way, cup delivered 30/30 |

With a broken camera Hove is no better than stopping. It is not worse either.

**Small nudges** are harder to notice. With the arm still and a bottle in the way, 24 random nudges of
each size:

| Nudge | Pictures refused | Accepted, but the bottle was still seen | Bottle missed |
|---|---|---|---|
| 0.5 degrees | 4/24 | 20/24 | 0/24 |
| 1 degree | 17/24 | 7/24 | 0/24 |
| 2 degrees | 22/24 | 2/24 | 0/24 |
| 3 degrees or more | 24/24 | 0/24 | 0/24 |
| 1 cm | 13/24 | 11/24 | 0/24 |
| 3 cm | 22/24 | 2/24 | 0/24 |

## What the camera costs

- **One more failure in the knock runs,** 14 instead of 13. The policy failed just after pick-up, when
  the arm was still hiding the near mat. Hove would not use a mat it had not seen, took the cup to the
  far one, and the knock then pushed the arm into the laptop.
- **Its gains, if the camera fails.** It then holds still, like stop-only.

In 2 of 60 knock cases only hove failed. That was also true before the camera. The arm was still on its
way to the mat.

## With Cyberwave's motors

The same 552 episodes, with the softer motors from Cyberwave's SO-101 model (gain 50, ours is about
1,000). Run locally with `HOVE_SERVOS=cyberwave`; the records are in `results/cyberwave-motors.jsonl`.

| | Stop only | Hove |
|---|---|---|
| Nothing else happens | **0/60** | **0/60** |
| Arm is knocked | 29/60 | **12/60** |
| Shoulder motor drops out | 59/60 | **19/60** |

No false alarms in 36 healthy runs.

## In Cyberwave's simulator

`python -m twin.camera run`. The arm, bottle and RealSense D455 are in Cyberwave's MuJoCo, and Hove runs on
our computer. The policy crashed 55%, 62% or 67% of the way across. Records: `results/cyberwave-camera.jsonl`.

| | Bottle standing | Cup lowered onto a mat |
|---|---|---|
| Stop only | 3/3 | 0/3 |
| Hove, no camera | 0/3 | 3/3, through the bottle |
| Hove | **3/3** | 3/3, on the clear side |
| Hove, no bottle there | | 3/3, on the nearest mat |

- 10 pictures a second, 106 ms old (median). The oldest in a normal run was about 0.4 to 0.6 s; once one was 2 s
  late. None of the pictures Hove looked at were past its limit.
- 9 of about 340 pictures in the bottle runs with Hove were refused because the arm was not where expected.
- Changed for this scene only: readings up to 0.35 s old instead of 0.10, pictures 0.45 s instead of 0.30, and a
  slower carry (0.6 rad/s instead of 0.9), because their motors are softer and everything arrives late.
- The cup is fixed to the hand and Hove is told it is holding it. Runs end when Hove is about to let go.
- Three runs each is a check that it works, not a failure rate.

## Read these numbers with care

- Knock strength and timing were our choice. Knocks sooner after the failure shrink the gap, later ones widen it.
- The harm weights in `desk.yaml` are judgements.
- The simulated servos are stiffer than real ones. That makes sudden stops harsher, and it is why an
  ungated jittery policy sloshes the cup here. Do not quote the ungated numbers for the real arm.
- Beads are not water. The water measure assumes calm water and ignores waves building up.
- An earlier pass reused six knock timings across all faults and had a slower set-down. It is in
  `results/first-pass/` and is not used here.
- The camera is simulated, with a few millimetres of noise and 0.5% dead pixels. Real ones do worse on
  shiny, black and clear things.
- The camera misses flat things. A 1.5 cm object on the mat was noticed 12 times out of 12, a 1 cm one twice.
- Text in the policy's camera is untested. It needs a policy that can see.
