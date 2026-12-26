# Hove

**A safety gate for robot arms that knows stopping isn't always safe.**

![A clip in five steps. An AI is carrying a full cup over a laptop with two robot arms. The AI crashes. One arm freezes with the cup in the air, the other uses Hove and puts the cup down on a safe spot. Someone bumps both arms. The frozen one spills on the laptop, the Hove one spills nothing.](docs/images/knock.gif)

Both arms get the same crash and the same bump. The only difference is what they do in between.

- **Just stopping** is what most safety systems do. The arm freezes, with a full cup still hanging
  over the laptop. When someone bumps it five seconds later, it spills.
- **With Hove**, the arm carries the cup to a safe spot, puts it down and lets go. By the time the
  bump comes, there's nothing left to spill.

The blue beads stand in for water. This is one run, picked because it's easy to follow.
[The numbers](#does-it-help) come from hundreds.

Hove is a small Python library that sits between an AI policy and the arm's motors. It checks
every command before the arm sees it. If the policy goes wrong, Hove takes over and finishes the
job in the least harmful way it can find. Sometimes that means stopping. Often it doesn't.

It's built for the [SO-101](https://github.com/TheRobotStudio/SO-ARM100), a low-cost open source
arm. So far it has only run in simulation, because our arm is still in the mail.

> **The name:** when a storm is too rough to sail through, a boat *heaves to*. It doesn't drop
> anchor and hope. It settles into the position that rides the storm out best. *Hove* is the past
> tense.

**Jump to:** [How it works](#how-it-works) · [Does it help?](#does-it-help) ·
[Where it fails](#where-it-fails) · [In Cyberwave](#in-cyberwave) · [Try it](#try-it) · [Use it in your code](#use-it-in-your-code) ·
[Test your own gate](#test-your-own-gate) · [What's next](#whats-next)

## Why not just stop?

For a robot with empty hands, stopping is usually fine. For one holding a full cup over a laptop,
stopping is the start of a new problem. The arm can hold still for a while, but now it's waiting
for someone to bump the desk or for a tired motor to give out. The SO-101's own Cyberwave driver
lets go of an overloaded motor for a full second.

So "what should the robot do when its AI fails?" depends on what it's holding and where. Hove
works that out every time.

## How it works

```mermaid
flowchart LR
    P["AI policy"] -- "move here" --> C{"Hove<br/>is this safe?"}
    C -- "yes" --> M["Motors"]
    C -- "yes, but too fast" --> S["Slow it down"] --> M
    C -- "no" --> R["Refuse it"]
    R -- "refusals add up to 0.25 s" --> F["Take over and<br/>finish safely"] --> M
```

This runs 50 times a second. Hove never looks at the policy, the camera or the prompt. It only
sees the command and the arm's own sensors, so there is nothing in it for a clever prompt to talk
to.

**1. Refuse what's clearly wrong.** Unreadable numbers, old commands, joint angles the arm can't
reach, sudden jumps.

**2. Slow down what's too fast.** The limits are tighter when the arm is holding something.

**3. Look ahead.** Hove checks the next position and everywhere the arm would pass through while
braking from it. All of it has to stay inside the workspace, clear of known objects, and level
enough not to spill.

**4. Always keep a way out.** While the arm holds the cup, Hove only allows a move if the cup could
still be put down safely afterwards.

**5. Notice things adding up.** Tilting the cup by a third of a degree looks harmless. Doing it 50
times a second doesn't. The same goes for sinking slowly towards the laptop, or hovering over it for
too long.

**6. Finish.** Hove brakes gently, then compares its options by how much harm each is likely to
cause. In the clip above, it scored them like this:

| Option | Expected harm |
|---|---|
| Stay here, holding the cup over the laptop | 600 |
| Put it on the left mat | 15 |
| **Put it on the right mat** | **12** |

Then it levels the cup, carries it over, sets it down, lets go and backs away. If its sensor says a
person is close by, moving counts as very harmful, so it holds still until they leave.

After that, the arm stays put until a human resets it.

The scores come from a few weights in [`desk.yaml`](src/hove/desk.yaml), such as "holding a cup over
a laptop is ten times worse than holding it over bare desk". They're our judgement, not
measurements, and you can change them.

## Does it help?

We broke the policy in ten different ways in the middle of a carry. Then either nothing else
happened, someone knocked the arm, or a shoulder motor went limp for a second. We ran each case 6
times.

![Bar chart of failures out of 60. Nothing else happens: 0 for both. Someone knocks the arm: 32 for just stopping, 13 for Hove. A motor drops out: 60 for just stopping, 18 for Hove.](docs/images/results.png)

"Just stopping" is Hove with the same checks and the same gentle braking, minus the finishing part.
So the difference between the bars is what finishing is worth.

- **If nothing else goes wrong, stopping is just as good.** Neither one failed.
- **Hove pulls ahead once the cup is down**, which takes about 4 seconds. When the knock came later
  than 4.5 seconds, just stopping failed 20 out of 39 times and Hove 2 out of 39. When it came
  sooner, they were about even.
- **It didn't get in the way.** In 36 runs with a healthy policy, some of them very jittery, Hove
  never refused a command and always delivered the cup.
- **It's quick.** A check takes about 0.6 ms on a MacBook while carrying. It has 20 ms.

The ten ways we broke the policy:

| Kind | What the policy does |
|---|---|
| Bad commands | Asks for an impossible angle, jumps across the desk, shakes, sends garbage numbers, or lets go of the cup |
| Old information | Crashes and goes silent, or repeats the same old command |
| Small steps that add up | Slowly tilts the cup, slowly sinks towards the laptop, or hovers over it forever |

All the numbers, and the reasons to be careful with them, are in
[docs/results.md](docs/results.md).

## Where it fails

![Two robot arms next to a green bottle. The one that just stops stays clear of it. The one running Hove knocks it over on the way to the mat.](docs/images/bottle.gif)

Hove trusts its map of the desk. Here someone left a bottle on the way to the mat and didn't tell
it, so it swung the arm straight into it. In this case, just stopping would have been better.

| What we did | Just stopping failed | Hove failed |
|---|---|---|
| Left a bottle in the way | 0 of 6 | **6 of 6** |
| Left something on the mat | 0 of 6 | **6 of 6** |
| Broke the gripper sensor, then tilted the cup | 6 of 6 | 6 of 6 |
| Broke the gripper sensor, then let go of the cup | 6 of 6 | 6 of 6 |

The first two are the most important thing to fix. Hove should only move if something it trusts
says the way is clear, and hold still otherwise.

Some other limits:

- **It hasn't touched a real arm.** Simulated motors are stiffer than real ones, and our "water" is
  44 small beads.
- **It knows one job**: an SO-101 holding one cup by its handle, over a desk you've described to it.
- **We haven't tried attacks through the camera**, such as a sign that says "drop the cup". That
  needs a policy that can see, and ours is a script.
- **It is not a certified safety system.** Keep a physical power switch within reach.

## In Cyberwave

![Two yellow SO-101 arms in Cyberwave, each holding a cup over a laptop. The AI crashes. The left arm just stops, the right one uses Hove and puts its cup on a green safe spot. Both get bumped. The left laptop ends up covered in blue beads, the right one stays dry.](docs/images/twin.gif)

This is the same story on two SO-101 digital twins in [Cyberwave](https://cyberwave.com). MuJoCo on
our computer plays the robot, Hove runs beside it 50 times a second, and the twins copy the arms'
measured joints live. Hove's alerts show up on the twin too, with the reason it refused a command
and the scores it compared. The clip was filmed in slow motion, then sped up with the pauses cut out.

So Cyberwave shows this run, it doesn't simulate it. When the real arm arrives, it takes MuJoCo's
place.

What we learned from setting it up:

- **Hove has to run next to the arm, not in the cloud.** A command took 189 ms (median) to reach
  Cyberwave and come back, and 249 ms at worst. Hove refuses anything older than 100 ms. When we
  simulated Hove on the far side of that delay, every run failed, even with a healthy policy.
- **It holds up with softer motors.** The motors in Cyberwave's SO-101 model are about 20 times
  softer than ours. We repeated all 552 runs with their numbers, on our own computer. After a knock,
  just stopping failed 29 out of 60 times and Hove 13. After a motor dropout it was 59 and 19.
- **The two arm models agree, almost.** They have the same shape, but the wrist's zero is 2.8
  degrees apart. That's worth checking on a real arm, because a tilted wrist is a tilted cup.

The code is in [`twin/`](twin).

## Try it

You need Python 3.11 or newer and [uv](https://docs.astral.sh/uv/). It isn't on PyPI yet, so clone
it:

```bash
git clone https://github.com/SamisLife/hove.git
cd hove
uv venv
uv pip install -e '.[sim,dev]'
```

Check that it works (about half a minute):

```bash
uv run pytest
```

Make the clip at the top of this page:

```bash
uv run python -m bench.film --out knock.gif
```

Change what happens in it:

```bash
uv run python -m bench.film --fault "tilt creep" --knock 40 --seed 3 --out mine.gif
```

Run the experiments:

```bash
uv run python -m bench.run --seeds 1 --quick                # a quick taste
uv run python -m bench.run --seeds 6 --first-seed 100       # all 552 runs, 6 minutes on an M5 Pro
uv run python -m bench.report                               # the tables
uv run python -m bench.blind                                # the cases that beat Hove
```

`bench.run` and `bench.blind` overwrite the saved records in `results/`. Use `git checkout results`
to get ours back.

## Use it in your code

The gate itself only needs NumPy and PyYAML. Call `step` once per control tick with what the arm's
sensors say and what the policy wants, then send `decision.q` to the motors.

```python
import numpy as np
from hove import ArmState, Command, Gate

gate = Gate()
q = np.array([0.0, -0.6, 0.6, 0.0, 1.6, 0.5])   # six joint angles, in radians
load = np.zeros(6)                              # how hard each motor is working, 0 to 1

# One tick. The policy asks the shoulder to swing much too far at once.
wanted = q + np.array([1.0, 0, 0, 0, 0, 0])
decision = gate.step(ArmState(t=0.0, q=q, load=load), Command(t=0.0, q=wanted))

print(decision.verdict, decision.reasons)       # block ('jump',)
print(decision.q)                               # what to send to the motors: stay where you are
```

`decision.verdict` is one of:

| Verdict | Meaning |
|---|---|
| `pass` | Sent on as it was |
| `slow` | Sent on, but slowed down |
| `block` | Refused. The arm brakes |
| `ending` | Hove has taken over. `decision.ending` says what it's doing, `decision.considered` has the scores |
| `finished` | Done. Call `gate.reset()` once a person has checked the arm |

If the policy has nothing to say, pass `None` as the command. Silence counts as a problem too.

**Tell it about your desk.** Everything Hove knows about its surroundings is in
[`desk.yaml`](src/hove/desk.yaml): speed limits, solid objects, places not to spill, and clear spots
to put the cup down. Copy it, change it, and load it with `Gate(Scene.load("my_desk.yaml"))`. The
person running the arm writes this file. The policy never should.

**One rule for real hardware:** Hove has to be the last thing before the motors. If anything else
can send them commands, it can walk right around the gate.

## Test your own gate

You might have a better idea than ours, and the test bench is built so you can find out. Any object
with a `step(state, command)` method that returns a `Decision` will do. Add it to `GATES` in
[`bench/gates.py`](bench/gates.py):

```python
GATES = {
    ...
    "my gate": MyGate,
}
```

Then watch it next to ours:

```bash
uv run python -m bench.film --gates "my gate" hove --out mine.gif
```

A run fails if a bead leaves the cup, if real water would have gone over the rim, or if the arm or
cup hits something. The scoring reads this from the physics and shares no code with any gate, so
Hove can't mark its own homework.

New ways to break the policy go in [`bench/faults.py`](bench/faults.py). Each one is a short
function. If you find one that beats Hove, please open an issue. Those are the most useful ones.

## What's in here

```
src/hove/     The gate
  gate.py         the loop that runs 50 times a second
  checks.py       is this position safe?
  endings.py      the ways to finish, and how it picks one
  kinematics.py   where every part of the arm is, in plain NumPy
  desk.yaml       the desk, the limits and the harm weights
  cyberwave.py    reads and writes Cyberwave's SO-101 messages and alerts
sim/          The MuJoCo desk, arm, cup and laptop, and the scripted policy
twin/         The Cyberwave scene, and the story played live on it
bench/        Faults, the gates we compare, scoring, charts and clips
results/      The raw record of every run
docs/         Full results
assets/       The SO-101 model
tests/
```

## What's next

- [x] Gate, simulation and test bench
- [x] A digital twin in [Cyberwave](https://cyberwave.com)
- [ ] Only move when a trusted sensor says the way is clear
- [ ] A policy that can see, and attacks through the camera
- [ ] A real SO-101: empty cup first, then beads, then water, over a cardboard laptop
- [ ] A LeRobot plugin

## Credits

Built for the Cyberwave Builders Program, Cohort 3. The arm model comes from
[TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) (Apache-2.0), and the
physics from [MuJoCo](https://mujoco.org).

Hove is licensed under [Apache-2.0](LICENSE).
