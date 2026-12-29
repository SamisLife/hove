"""Is the hand holding something? Three clues, because any one sensor can break.

  load    the jaw motor is pushing against something
  gap     the jaws stopped short of where the gate told them to go
  camera  the gate's own camera sees something where a held cup would be

One clue is enough to say "holding". The hand only counts as empty once the gate has opened it,
or when all three clues say that nothing is there. Being wrong that way round costs a little
speed. The other way round costs the cup.
"""
from __future__ import annotations

from collections import deque
from statistics import median

STILL = 0.004  # rad per reading; jaws moving faster than this are still on their way


class Grip:
    def __init__(self, rules, dt: float):
        self.rules, self.dt = rules, dt
        self.reset()

    def reset(self) -> None:
        self.holding = False
        self.jaws = 0.0  # where the jaws really are, as far as the readings can be believed
        self.clues = {"load": False, "gap": False, "camera": False}
        self._last: float | None = None
        self._for = dict.fromkeys((*self.clues, "nothing"), 0.0)  # how long each has been true

    def update(self, angle: float, load: float, asked: float, seen: bool | None) -> bool:
        """`asked` is the jaw angle the gate last sent, the one number here that cannot be wrong.

        `seen` is None when there is no camera or it cannot tell. That is not the same as seeing an
        empty hand, so then only opening the hand empties it.
        """
        r = self.rules
        still = self._last is not None and abs(angle - self._last) < STILL
        self._last = angle
        wide, told_to_open = angle > r.closed_below, asked > r.closed_below
        if told_to_open or not wide:
            self.jaws = angle
        if told_to_open and wide:
            self.holding = False
            self.clues = dict.fromkeys(self.clues, False)
            self._for = dict.fromkeys(self._for, 0.0)
            return False
        self.clues = {"load": load > r.load, "gap": still and angle - asked >= r.squeeze - 1e-3,
                      "camera": bool(seen) and not told_to_open}
        for name, true in {**self.clues, "nothing": seen is False and not any(self.clues.values()) and not told_to_open}.items():
            self._for[name] = self._for[name] + self.dt if true else 0.0
        if (self.clues["load"] and not wide) or any(self._for[c] >= r.settle for c in self.clues):
            self.holding = True
        elif self._for["nothing"] >= r.settle:
            self.holding = False
        return self.holding


class Slip:
    """How far a held cup has sunk in the grip since it was picked up, in metres, from the camera.

    A cup can creep down a little every time it is moved or set down. The joints cannot tell, so without
    this the gate would think the cup is higher than it is.
    """

    SHOTS = 5  # pictures to go by; one picture alone is a few millimetres off

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.start: float | None = None
        self.levels: deque[float] = deque(maxlen=self.SHOTS)
        self.now = 0.0

    def update(self, level: float | None) -> None:
        """`level` is where the cup looked to be next to the hand, or None if this picture does not say."""
        if level is None:
            return  # keep the last answer: a cup does not climb back up
        self.levels.append(level)
        if len(self.levels) == self.SHOTS:
            seen = median(self.levels)
            self.start = seen if self.start is None else self.start
            self.now = max(0.0, self.start - seen)
