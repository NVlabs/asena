#!/usr/bin/env python3
"""Where the time goes in a coding-agent navigation task, from its bag.

Per `goto` card: the agent's thinking since the previous result (tool calls by name), card -> GO
(the human), GO -> first drive job, the drive's jobs (walk / turn / idle between jobs), last job
-> the campaign's 'arrived', and straight-line vs walked distance from the SLAM pose. Then the
totals. Reads /operator/events (agent lane), /nav/proposal, /drive/state and /slam/pose.

    uv run python scripts/eval/campaign_latency.py bags/deck-<YYYYMMDD-HHMMSS>.mcap
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter

from mcap.records import Channel, Message
from mcap.stream_reader import StreamReader

TOPICS = {"/operator/events", "/nav/proposal", "/drive/state", "/slam/pose"}


def clock(t: float) -> str:
    return time.strftime("%H:%M:%S", time.localtime(t))


def read(bag: str):
    chans, events, props, drive, poses = {}, [], [], [], []
    with open(bag, "rb") as f:
        gen = StreamReader(f, emit_chunks=False).records
        while True:
            try:
                rec = next(gen)
            except StopIteration:
                break
            except Exception:  # noqa: BLE001 — an unfinalised bag ends with EndOfFile
                break
            if isinstance(rec, Channel):
                chans[rec.id] = rec.topic
                continue
            if not isinstance(rec, Message):
                continue
            t = chans.get(rec.channel_id)
            if t not in TOPICS:
                continue
            ts = rec.log_time / 1e9
            try:
                o = json.loads(rec.data)
            except Exception:  # noqa: BLE001
                continue
            if t == "/operator/events":
                events.append((float(o.get("t") or ts), o))
            elif t == "/nav/proposal":
                props.append((ts, o.get("proposal") or {}))
            elif t == "/drive/state":
                drive.append((ts, o.get("job"), o.get("last_result")))
            else:
                p = o["position"]
                poses.append((ts, p[0], p[1]))
    return events, props, drive, poses


def path_len(poses, t0, t1) -> float:
    pts = [(x, y) for ts, x, y in poses if t0 <= ts <= t1]
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))


def pose_at(poses, t):
    if not poses:
        return (float("nan"), float("nan"))
    return min(poses, key=lambda p: abs(p[0] - t))[1:]


def jobs_between(drive, t0, t1):
    """Drive jobs that ran in [t0, t1]: (type, tag/dtheta, start, end)."""
    out, cur = [], None
    for ts, job, _lr in drive:
        if ts < t0 or ts > t1:
            continue
        key = None
        if job:
            key = (
                job.get("type"),
                job.get("tag") or f"turn {job.get('commanded', {}).get('dtheta_deg')}°",
            )
        if key != (cur[0] if cur else None):
            if cur:
                out.append((cur[0][0], cur[0][1], cur[1], ts))
            cur = (key, ts) if key else None
    if cur:
        out.append((cur[0][0], cur[0][1], cur[1], t1))
    return out


def main(bag: str) -> int:
    events, props, drive, poses = read(bag)
    # goto cards: the tool_call events of goto with their proposal outcomes
    gotos = [
        (t, e)
        for t, e in events
        if e.get("kind") == "tool_call" and str(e.get("tool", "")).endswith("goto")
    ]
    results = [
        (t, e) for t, e in events if e.get("kind") == "tool_result" and e.get("tool") == "goto"
    ]
    approvals = [(ts, p) for ts, p in props if p.get("state") == "approved"]
    print(f"{bag}: {len(gotos)} goto cards, {len(results)} results, {len(approvals)} approvals")
    prev_done = None
    tot = Counter()
    rows = []
    for i, (t_call, e) in enumerate(gotos):
        t_go = min((ts for ts, _ in approvals if ts >= t_call), default=None)
        t_done = min((t for t, _ in results if t >= t_call), default=None)
        if t_go is None or t_done is None:
            continue
        jobs = jobs_between(drive, t_go, t_done)
        t_first = jobs[0][2] if jobs else t_go
        t_last = jobs[-1][3] if jobs else t_go
        walk = sum(e_ - s for ty, _, s, e_ in jobs if ty == "follow_path")
        turn = sum(e_ - s for ty, _, s, e_ in jobs if ty == "move_delta")
        idle = max(0.0, (t_last - t_first) - walk - turn)
        # the harness clips tool_input to 400/800 chars before the facade's own clip: a long
        # goto(summary=...) arrives as an unterminated JSON string
        try:
            inp = json.loads(e["input"]) if isinstance(e.get("input"), str) else {}
            gx, gy = float(inp.get("x", 0)), float(inp.get("y", 0))
        except (ValueError, TypeError, AttributeError):
            gx, gy = 0.0, 0.0
        sx, sy = pose_at(poses, t_go)
        straight = math.hypot(gx - sx, gy - sy)
        walked = path_len(poses, t_go, t_done)
        # the agent's thinking since the previous result: tool calls by name
        span0 = prev_done if prev_done is not None else t_call - 1
        calls = Counter()
        for t, ev in events:
            if ev.get("kind") == "tool_call" and span0 < t < t_call:
                calls[str(ev.get("tool", "")).replace("mcp__device__", "")] += 1
        think = t_call - span0 if prev_done is not None else float("nan")
        rows.append(
            (
                i + 1,
                clock(t_call),
                think,
                t_go - t_call,
                t_first - t_go,
                walk,
                turn,
                idle,
                t_done - t_last,
                straight,
                walked,
                len([j for j in jobs if j[0] == "follow_path"]),
                len([j for j in jobs if j[0] == "move_delta"]),
                dict(calls.most_common(6)),
            )
        )
        tot.update(
            {
                "think": 0 if math.isnan(think) else think,
                "go": t_go - t_call,
                "start": t_first - t_go,
                "walk": walk,
                "turn": turn,
                "idle": idle,
                "report": t_done - t_last,
                "straight": straight,
                "walked": walked,
            }
        )
        prev_done = t_done
    head = (
        f"\n{'#':>2} {'card at':8} {'think':>6} {'→GO':>5} {'GO→1st':>6} {'walk':>6} "
        f"{'turn':>6} {'idle':>5} {'→done':>5} {'straight':>8} {'walked':>6} {'ratio':>5} "
        f"{'chunks/turns':>12}  agent tool calls since the previous result"
    )
    print(head)
    for r in rows:
        ratio = r[10] / r[9] if r[9] > 0.05 else float("nan")
        line = (
            f"{r[0]:>2} {r[1]:8} {r[2]:6.0f} {r[3]:5.0f} {r[4]:6.1f} {r[5]:6.1f} "
            f"{r[6]:6.1f} {r[7]:5.1f} {r[8]:5.1f} {r[9]:8.2f} {r[10]:6.2f} {ratio:5.2f} "
            f"{str(r[11]) + '/' + str(r[12]):>12}  {r[13]}"
        )
        print(line)
    n = max(1, len(rows) - 1)
    print("\nTOTALS over the task (s):")
    for k in ("think", "go", "start", "walk", "turn", "idle", "report"):
        print(
            f"  {k:7s} {tot[k]:7.1f}  ({tot[k] / n:5.1f} per goto)"
            if k == "think"
            else f"  {k:7s} {tot[k]:7.1f}  ({tot[k] / max(1, len(rows)):5.1f} per goto)"
        )
    ratio = tot["walked"] / max(tot["straight"], 0.01)
    print(f"  straight {tot['straight']:.1f} m, walked {tot['walked']:.1f} m (ratio {ratio:.2f})")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(f"usage: {sys.argv[0]} BAG.mcap")
    raise SystemExit(main(sys.argv[1]))
