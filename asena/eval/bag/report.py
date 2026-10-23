# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""metrics JSON -> a Markdown report a human reads in one screen."""
from __future__ import annotations


def markdown(name: str, out: dict) -> str:
    m = out["metrics"]
    s = m.get("session", {})
    lo = m.get("locomotion", {})
    sa = m.get("safety", {})
    pe = m.get("perception", {})
    sl = m.get("slam", {})
    inc = out.get("incidents", [])
    L = [f"# {name}",
         f"`{s.get('commit')}` · "
         f"{s.get('span_s', 0) / 60:.0f} min · camera {s.get('camera')}"]
    L.append(f"\n## Incidents: {len(inc)}")
    for i in inc:
        L.append(f"- **{i['kind']}** @ {i['t']:.0f}s — {i.get('n_close')} pts "
                 f"< 0.40 m, p5 {i.get('p5_range_m')} m"
                 + (f", {i['stall_count']} stalls"
                    if i.get("stall_count") else ""))
    L.append("\n## Locomotion")
    L.append(f"- walked {lo.get('distance_m')} m at "
             f"{lo.get('moving_duty_pct')}% moving duty; "
             f"{lo.get('stops')} stops (median {lo.get('stop_s_median')}s)")
    L.append(f"- jobs {lo.get('jobs')}; cross-track {lo.get('cross_track_cm')}")
    L.append(f"- gate wait median {lo.get('gate_wait_s_median')}s, "
             f"denied {lo.get('denied')}")
    L.append("\n## Safety / perception / slam")
    L.append(f"- guard(on={sa.get('guard_on')}): alarm {sa.get('alarm_pct')}% "
             f"over {sa.get('verdict_frames')} verdicts {sa.get('actions')}")
    L.append(f"- explored {pe.get('explored_m2')} m² "
             f"({pe.get('coverage_m2_per_min')} m²/min)")
    L.append(f"- slam: {sl.get('pose_jumps')} jumps, "
             f"{sl.get('lane_dropouts')} dropouts")
    return "\n".join(L) + "\n"


def trend_row(name: str, out: dict) -> dict:
    m = out["metrics"]
    return {
        "bag": name,
        "commit": m.get("session", {}).get("commit"),
        "dist_m": m.get("locomotion", {}).get("distance_m"),
        "duty_pct": m.get("locomotion", {}).get("moving_duty_pct"),
        "ct_cm": (m.get("locomotion", {}).get("cross_track_cm") or {}
                  ).get("median"),
        "stalls": m.get("locomotion", {}).get("stalls"),
        "superseded": m.get("locomotion", {}).get("superseded"),
        "collisions": m.get("incidents", {}).get("collisions"),
        "alarm_pct": m.get("safety", {}).get("alarm_pct"),
        "m2_min": m.get("perception", {}).get("coverage_m2_per_min"),
    }
