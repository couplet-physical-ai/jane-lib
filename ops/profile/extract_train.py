"""Build the profiling replay set from the training shift logs (P4a, runs/lineage-*/shared/day-*/ only).

    python3 ops/profile/extract_train.py --days DAYS.jsonl --runs /data/jane-hegemon/runs --out DIR [--max-ticks N]

DAYS.jsonl: one row per training shift ({"dir": "lineage-K/shared/day-.../P4a-...", "dup": bool}), the miner's list.
Writes DIR/shifts.jsonl (per shift, in time order: every monitor / hold / accept / decide call the supervisor made,
with its sensors and stage; a decide carries its attempt and the index of the routine's last event before it) and
DIR/frames/NNNN_{top,wrist_l,wrist_r}.jpg: every full-resolution camera triple the shifts logged (the frame pool; the
profiler gives each tick the next triple of the pool, so every tick sees a new image as a live camera does).
Shifts with decision points first, then the ones with a person's hand, keep their monitor + hold calls up to
--max-ticks; every other shift keeps only its accept and decide calls (they need no frames).
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

CAMS = ("top", "wrist_l", "wrist_r")
HAND_CONDS = ("hand_block_path", "hand_steal_relocate")


def triples(d: Path) -> list[dict[str, Path]]:
    fr = d / "jev_frames"
    out: dict[str, dict[str, Path]] = {}
    for p in sorted(fr.glob("*.jpg")) if fr.is_dir() else []:
        idx, cam = p.stem.split("_", 1)
        if cam in CAMS:
            out.setdefault(str(int(idx) - (int(idx) - 1) % 3), {})[cam] = p
    return [t for _, t in sorted(out.items(), key=lambda kv: int(kv[0])) if len(t) == 3]


def shift(d: Path) -> dict | None:
    calls_p, res_p, tr_p = d / "jev_calls.jsonl", d / "result.json", d / "trace.json"
    if not (calls_p.exists() and res_p.exists() and tr_p.exists()):
        return None
    rows = [json.loads(x) for x in calls_p.read_text().splitlines() if x.strip()]
    res = json.loads(res_p.read_text())
    events = (json.loads(tr_p.read_text()) or {}).get("events") or []
    events = [e for e in events if isinstance(e, dict) and "event" in e]
    attempts = [a for a in (res.get("attempts") or []) if not a.get("success")]
    calls, n_dec = [], 0
    for r in rows:
        k, src = r.get("kind"), r.get("src", "l1")
        t = float(r.get("t_apply") or r.get("t_obs") or 0.0)
        base = {"hook": k, "t": t, "sensors": r.get("sensors") or {}, "stage": r.get("stage") or ""}
        if k in ("monitor", "hold") and src in ("l1", "l2"):
            calls.append(base)
        elif k == "accept" and src == "l1":
            calls.append({**base, "check": r.get("id") or "", "reason": r.get("check") or ""})
        elif k == "decide" and src == "l1":
            a = attempts[n_dec] if n_dec < len(attempts) else {}
            n_dec += 1
            t1 = float(a.get("t1") or t)
            calls.append({**base, "reason": r.get("failure") or a.get("reason") or "", "n": int(a.get("n") or n_dec),
                          "t0": a.get("t0"), "t1": a.get("t1"),
                          "events_upto": sum(1 for e in events if float(e.get("t") or 0.0) <= t1 + 1e-6)})
    calls.sort(key=lambda c: c["t"])
    return {"shift": d.name, "calls": calls, "events": events,
            "n_ticks": sum(c["hook"] in ("monitor", "hold") for c in calls),
            "n_decide": sum(c["hook"] == "decide" for c in calls),
            "hand": any(h in d.name for h in HAND_CONDS)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", required=True, type=Path)
    ap.add_argument("--runs", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--max-ticks", type=int, default=1500)
    a = ap.parse_args()
    dirs = []
    for line in a.days.read_text().splitlines():
        row = json.loads(line)
        rel = str(row["dir"])
        if row.get("dup") or "/shared/day-" not in rel or "/P4a-" not in rel:
            continue   # training shifts only
        dirs.append(a.runs / rel)
    pool, shifts = [], []
    for d in dirs:
        pool.extend(triples(d))
        s = shift(d)
        if s and s["calls"]:
            shifts.append(s)
    shifts.sort(key=lambda s: (-s["n_decide"], not s["hand"], s["shift"]))
    keep, ticks = [], 0
    for s in shifts:
        if ticks + s["n_ticks"] > a.max_ticks and keep:
            s = {**s, "calls": [c for c in s["calls"] if c["hook"] in ("accept", "decide")], "n_ticks": 0}
            if not s["calls"]:
                continue
        keep.append(s)
        ticks += s["n_ticks"]
    out = a.out
    if out.exists():
        shutil.rmtree(out)
    (out / "frames").mkdir(parents=True)
    for i, t in enumerate(pool):
        for cam, p in t.items():
            shutil.copyfile(p, out / "frames" / f"{i:04d}_{cam}.jpg")
    with (out / "shifts.jsonl").open("w") as f:
        for s in keep:
            f.write(json.dumps(s) + "\n")
    n = {h: sum(c["hook"] == h for s in keep for c in s["calls"]) for h in ("monitor", "hold", "accept", "decide")}
    print(f"shifts {len(keep)} of {len(shifts)}; calls {n}; frame triples {len(pool)}")


if __name__ == "__main__":
    main()
