"""Loads the operator's scene file."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

DEFAULT = Path(__file__).with_name("desk.yaml")


@dataclass(frozen=True)
class Area:
    name: str
    box: tuple[float, float, float, float]
    height: float = 0.0
    clearance: float = 0.0
    max_seconds: float = float("inf")

    def over(self, p: np.ndarray, grow: float = 0.0) -> np.ndarray:
        """Which points (..., 3) are above this area, ignoring height."""
        x0, x1, y0, y1 = self.box
        x, y = p[..., 0], p[..., 1]
        return (x > x0 - grow) & (x < x1 + grow) & (y > y0 - grow) & (y < y1 + grow)


@dataclass(frozen=True)
class Mat:
    name: str
    az: float
    r: float
    az_tol: float
    r_tol: float


@dataclass(frozen=True)
class Scene:
    limits: SimpleNamespace
    timing: SimpleNamespace
    workspace: SimpleNamespace
    grip: SimpleNamespace
    harm: SimpleNamespace
    camera: SimpleNamespace
    keepouts: tuple[Area, ...]
    no_spill: tuple[Area, ...]
    set_down: tuple[Mat, ...]

    @classmethod
    def load(cls, path: str | Path = DEFAULT) -> "Scene":
        d = yaml.safe_load(Path(path).read_text())
        ns = {k: SimpleNamespace(**d[k]) for k in ("limits", "timing", "workspace", "grip", "harm", "camera")}
        area = lambda a: Area(**{**a, "box": tuple(a["box"])})
        return cls(**ns, keepouts=tuple(map(area, d["keepouts"])), no_spill=tuple(map(area, d["no_spill"])),
                   set_down=tuple(Mat(**m) for m in d["set_down"]))
