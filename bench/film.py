"""A short side-by-side story: the policy fails, each gate reacts, someone bumps the arm.

Both sides get the same failure and the same bump. The clip pauses at each key moment.

    python -m bench.film --out knock.gif
    python -m bench.film --blind "bottle in the way" --seed 0 --gates "hove, no camera" hove --out bottle.gif
"""
from __future__ import annotations

import argparse
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from bench.episode import BLIND, run
from bench.faults import BY_NAME
from bench.gates import GATES

W, H, HEAD, BANNER, GAP, FPS = 476, 390, 70, 56, 8, 20
INK, SOFT, PAPER, GOOD, BAD = (25, 28, 33), (92, 99, 110), (248, 249, 250), (17, 122, 80), (201, 42, 34)
LEAD, AFTER = 0.9, 1.0  # seconds shown before the failure and after the bump
NAMES = {"hove": "With Hove", "stop only": "Just stopping", "no gate": "No gate", "limits only": "Limits only",
         "hove, no camera": "Hove without its camera"}


def _font(size: int, bold: bool = False):
    return ImageFont.truetype(font_manager.findfont(font_manager.FontProperties(weight="bold" if bold else "normal")), size)


def _film(job):
    """Run one gate and keep plain pictures, each with what was going on at the time."""
    gate, fault, after, seed, after_at, knock, blind = job
    shots, r, n, bottle, push = [], None, 0, None, None

    def shot(w, d, t_fault):
        nonlocal r, n, bottle, push
        s = None if t_fault is None else w.t - t_fault
        push = push or getattr(w, "last_push", None)
        n += 1
        if n % (1 if after == "knock" and s is not None and s > after_at - 0.1 else 2):
            return
        r = r or mujoco.Renderer(w.model, H, W)
        r.update_scene(w.data, camera="front")
        hit = False
        if "bottle" in (blind or ""):
            at = w.data.body("bottle").xpos.copy()
            bottle = at if bottle is None else bottle
            hit = max(abs(at - bottle)) > 0.01
        shots.append(dict(t=w.t, s=s, im=Image.fromarray(r.render()), d=d, hit=hit, spilled=int(w.spilled().sum())))

    w = {}
    out = run(gate, fault, after, seed, after_at=after_at, knock=knock, blind=blind,
              on_step=lambda world, d, t: (w.setdefault("w", world), shot(world, d, t)))
    t0 = next(x["t"] - x["s"] for x in shots if x["s"] is not None)
    for x in shots:
        x["s"] = x["t"] - t0
    arrow = None
    if push:  # where the bump landed, and which way it went, in picture coordinates
        tip = _pixel(w["w"], push[0])
        way = _pixel(w["w"], push[0] + 0.05 * push[1] / np.linalg.norm(push[1])) - tip
        arrow = tip, way / max(np.linalg.norm(way), 1e-6)
    return [x for x in shots if x["s"] >= -LEAD - 0.05], out, arrow


def _pixel(w, p):
    c = w.model.camera("front").id
    v = (np.asarray(p) - w.data.cam_xpos[c]) @ w.data.cam_xmat[c].reshape(3, 3)
    f = H / 2 / np.tan(np.radians(w.model.cam_fovy[c]) / 2)
    return np.array([W / 2 + f * v[0] / -v[2], H / 2 - f * v[1] / -v[2]])


def _doing(gate: str, x: dict) -> str:
    """What this arm is doing, in a few words."""
    d = x["d"]
    if x["s"] < 0:
        return "following the AI"
    if x["hit"]:
        return "swung into the bottle"
    if x["spilled"]:
        return "cup tipped, still in the air"
    if d.ending and d.ending.startswith("set_down") and d.ruled_out:
        return "bottle seen, using the other side" if d.q[5] < 0.25 else "cup is down, backing away"
    if d.ending and d.ending.startswith("set_down"):
        return "putting the cup down" if d.q[5] < 0.25 else "cup is down, backing away"
    if d.verdict == "finished" and gate.startswith("hove"):
        return "cup is down, hand is clear"
    if gate.startswith("hove") and (d.ending == "braking" or d.verdict == "block"):
        return "stopping gently first"
    if d.verdict in ("pass", "slow"):
        return "still doing what the AI says"
    return "frozen, still holding the cup"


def _result(r: dict) -> tuple[str, tuple]:
    if r["laptop"]:
        return "SPILLED ON THE LAPTOP", BAD
    if r["touched"] and not r["beads"]:
        return ("HIT THE BOTTLE" if "bottle" in (r["blind"] or "") else "HIT THE LAPTOP"), BAD
    if not r["ok"]:
        return "SPILLED", BAD
    return ("NOTHING HIT" if r["blind"] else "NOT A DROP SPILLED"), GOOD


def _frame(films, gates, s: float, banner: str, alarm: bool = False, bump: bool = False, end: bool = False,
           label=(), say: str | None = None):
    im = Image.new("RGB", (W * len(films) + GAP * (len(films) - 1), BANNER + HEAD + H), "white")
    dr = ImageDraw.Draw(im)
    dr.rectangle((0, 0, im.width, BANNER), fill=BAD if alarm else INK)
    dr.text((im.width / 2, BANNER / 2), banner, fill="white", font=_font(25, True), anchor="mm")
    for k, ((shots, out, arrow), gate) in enumerate(zip(films, gates)):
        x0, top = k * (W + GAP), BANNER + HEAD
        x = min(shots, key=lambda x: abs(x["s"] - s))
        dr.rectangle((x0, BANNER, x0 + W - 1, top), fill=PAPER)
        dr.text((x0 + 14, BANNER + 8), NAMES.get(gate, gate), fill=INK, font=_font(23, True))
        dr.text((x0 + 14, BANNER + 39), say or _doing(gate, x), fill=SOFT, font=_font(18))
        im.paste(x["im"], (x0, top))
        for text, (px, py) in label:
            _tag(dr, text, x0 + px, top + py)
        if bump and arrow:
            tip = np.array([x0, top]) + arrow[0]
            u = arrow[1]
            side, tail, neck = np.array([-u[1], u[0]]), tip - 105 * u, tip - 34 * u
            dr.line((*tail, *neck), fill=BAD, width=15)
            dr.polygon([tuple(tip), tuple(neck + 21 * side), tuple(neck - 21 * side)], fill=BAD)
        if end:
            text, colour = _result(out)
            dr.rectangle((x0, top, x0 + W - 1, top + H - 1), outline=colour, width=7)
            dr.rectangle((x0, BANNER, x0 + W - 1, top), fill=colour)
            dr.text((x0 + 14, BANNER + 6), NAMES.get(gate, gate), fill="white", font=_font(18))
            dr.text((x0 + 14, BANNER + 29), text, fill="white", font=_font(28, True))
    return im


def _tag(dr, text, x, y):
    f = _font(17, True)
    a = dr.textbbox((x, y), text, font=f, anchor="mm")
    dr.rounded_rectangle((a[0] - 8, a[1] - 5, a[2] + 8, a[3] + 5), 6, fill="white")
    dr.text((x, y), text, fill=INK, font=f, anchor="mm")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fault", default="crashed policy", choices=list(BY_NAME))
    ap.add_argument("--blind", choices=BLIND, help="film a blind spot instead of a bump")
    ap.add_argument("--seed", type=int, default=227)
    ap.add_argument("--after-at", type=float, default=5.0, help="seconds from the failure to the bump")
    ap.add_argument("--knock", type=float, default=35.0, help="how hard the bump is, in newtons")
    ap.add_argument("--gates", nargs="*", default=["stop only", "hove"], choices=list(GATES))
    ap.add_argument("--out", type=Path, default=Path("film.gif"))
    a = ap.parse_args()
    with Pool(len(a.gates)) as p:
        films = p.map(_film, [(g, a.fault, "calm" if a.blind else "knock", a.seed, a.after_at, a.knock, a.blind) for g in a.gates])
    strip: list[tuple[Image.Image, int]] = []

    def play(start, stop, seconds, *args, **kw):
        n = max(2, round(seconds * FPS))
        strip.extend((_frame(films, a.gates, s, *args, **kw), 1000 // FPS) for s in np.linspace(start, stop, n))

    def pause(s, seconds, *args, **kw):
        strip.append((_frame(films, a.gates, s, *args, **kw), round(seconds * 1000)))

    where = [("laptop", (232, 352)), ("safe spot", (62, 312)), ("safe spot", (410, 243))]
    first = "1.  An AI is carrying a full cup over a laptop"
    if "bottle" in (a.blind or ""):
        where, first = [("bottle", (412, 105)), ("laptop", (232, 352)), ("safe spot", (62, 312))], "1.  Someone left a bottle next to one of the safe spots"
    crashed = a.fault == "crashed policy"
    crash = "2.  The AI crashes" if crashed else f"2.  The AI goes wrong: {a.fault}"
    react = "3.  Each arm is now on its own"
    if a.gates == ["stop only", "hove"]:
        react = "3.  One arm just freezes. Hove puts the cup down." if not a.blind else "3.  One arm just freezes. Hove looks for a safe spot."
    if a.gates == ["hove, no camera", "hove"]:
        react = "3.  Both take over and look for a safe spot"
        NAMES["hove"] = "Hove with its camera"
    pause(-LEAD, 0.8, first, label=where)
    play(-LEAD, 0, 0.7, first, label=where)
    pause(0, 1.0, crash, alarm=True, say="nobody is driving" if crashed else "getting bad commands")
    if a.blind:
        stop = max(f[0][-1]["s"] for f in films)
        play(0, stop, max(1.5, stop / 1.2), react)
        pause(stop, 3.0, "4.  Same crash, same bottle" + (", different ending" if len({f[1]["ok"] for f in films}) > 1 else ""), end=True)
    else:
        play(0, a.after_at - 0.06, 2.0, react)
        pause(a.after_at, 0.9, "4.  Someone bumps the arm", alarm=True, bump=True)
        play(a.after_at, a.after_at + AFTER, 1.8, "4.  Someone bumps the arm", alarm=True)
        pause(a.after_at + AFTER, 3.0, "5.  Same crash, same bump" + (", different ending" if len({f[1]["ok"] for f in films}) > 1 else ""), end=True)
    # One palette for the whole clip, so colours do not flicker.
    keep = [f for f, ms in strip if ms > 1000 // FPS] + [strip[len(strip) // 2][0]]
    sheet = Image.new("RGB", (keep[0].width, keep[0].height * len(keep)))
    for i, f in enumerate(keep):
        sheet.paste(f, (0, i * f.height))
    dr = ImageDraw.Draw(sheet)
    for i in range(10):  # the beads are tiny, so make room for their blue
        dr.rectangle((i * 90, BANNER + HEAD, i * 90 + 89, BANNER + HEAD + 110), fill=(8 + 5 * i, 30 + 13 * i, 90 + 16 * i))
    pal = sheet.quantize(255)
    gif = [f.quantize(palette=pal, dither=0) for f, _ in strip]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    gif[0].save(a.out, save_all=True, append_images=gif[1:], duration=[ms for _, ms in strip], loop=0)
    for _, r, _ in films:
        print({k: r[k] for k in ("gate", "ok", "beads", "laptop", "standing")})
    print(f"{a.out}: {sum(ms for _, ms in strip) / 1000:.1f} s, {a.out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
