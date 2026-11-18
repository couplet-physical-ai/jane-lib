"""Decision replay: the recorded decision points of the shift logs through the failure adapter and the ladder planner.

    python replay.py FIXTURE.jsonl [--family Sphere|Box] > plans.jsonl

Each work order's failed attempts go through one Memory in order (as in a run). Prints one JSON line per decision
point: {order, n, key, strategy, action, confident}; a summary on stderr. Checks (exit 1 on a breach):
- every failure text gets a stage and a cause; the number left Unknown is reported;
- the same failure repeated with the same facts reaches GIVE_UP within the ladder's length plus one decision.
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from jl_generic.failures import Cause, classify  # noqa: E402
from jl_generic.ladder import MAX_DECISIONS, Facts, Family, Memory, ladder, plan  # noqa: E402


def facts_of(a: dict, fam: Family) -> Facts:
    yaw = a.get("yaw_deg")
    pos = "position" in a["reason"]
    return Facts(fam, a.get("arm"), None if yaw is None else math.radians(float(yaw)), bool(a.get("approached")),
                 False, fam is Family.BOX, pos and fam is Family.BOX, fam is Family.BOX)


def main(path: str, fam: Family) -> int:
    bad = 0
    unknown = Counter()
    keys, strategies = Counter(), Counter()
    times = []
    for line in open(path):
        o = json.loads(line)
        mem = Memory()
        for n, a in enumerate(o["attempts"], 1):
            if a["done"]:
                continue
            t0 = time.perf_counter()
            f = classify(a["reason"], a.get("caption") or "", bool(a.get("instant")))
            p = plan(f, facts_of(a, fam), mem)
            times.append(time.perf_counter() - t0)
            if f.cause is Cause.UNKNOWN:
                unknown[a["reason"][:80]] += 1
            keys[p.key] += 1
            strategies[p.strategy.value] += 1
            print(json.dumps({"order": o["order"], "n": n, "key": p.key, "strategy": p.strategy.value,
                              "action": p.action, "confident": p.confident}))
            # termination: the same failure again and again
            m2 = Memory()
            for k in range(1, MAX_DECISIONS + 2):
                q = plan(f, facts_of(a, fam), m2)
                if q.action == "GIVE_UP":
                    break
            if q.action != "GIVE_UP" or k > len(ladder(f)) + 2:
                bad += 1
                print(f"no give-up within bound: {a['reason'][:80]} ({k})", file=sys.stderr)
    times.sort()
    p95 = times[int(0.95 * (len(times) - 1))] * 1e3 if times else 0.0
    print(f"points {sum(keys.values())}; unknown {sum(unknown.values())} {dict(unknown)}", file=sys.stderr)
    print(f"classes {dict(keys.most_common())}", file=sys.stderr)
    print(f"strategies {dict(strategies.most_common())}", file=sys.stderr)
    print(f"plan time p95 {p95:.3f} ms; bound breaches {bad}", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    fam = Family(sys.argv[sys.argv.index("--family") + 1].lower()) if "--family" in sys.argv else Family.SPHERE
    sys.exit(main(sys.argv[1], fam))
