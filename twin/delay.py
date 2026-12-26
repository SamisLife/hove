"""How long does a joint command take to reach Cyberwave and come back? Sends 50 a second for 30 seconds.

    python -m twin.delay
"""
from __future__ import annotations

import json
import time

import numpy as np

from twin.desk import SAVED, connect

if __name__ == "__main__":
    cw = connect()
    twin = cw.twin(twin_id=json.loads(SAVED.read_text())["twins"]["hove"])
    back: dict[float, float] = {}

    def heard(message):
        if message.get("timestamp") is not None:
            back.setdefault(round(float(message["timestamp"]), 6), time.time())

    twin.subscribe_joints(heard)
    twin.joints.set({"_1": 0.0})
    time.sleep(3)
    sent, start = [], time.perf_counter()
    for i in range(1500):
        sent.append(round(time.time(), 6))
        twin.joints.set({"_1": 0.3 * float(np.sin(i * 0.02))}, timestamp=sent[-1])
        time.sleep(max(0, start + (i + 1) * 0.02 - time.perf_counter()))
    time.sleep(2)
    cw.disconnect()
    ms = np.array([back[t] - t for t in sent if t in back]) * 1000
    print(f"sent {len(sent)}, lost {len(sent) - len(ms)}, median {np.median(ms):.0f} ms, 95% under {np.percentile(ms, 95):.0f} ms, worst {ms.max():.0f} ms")
