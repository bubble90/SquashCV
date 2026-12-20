"""Summarize only the frames that have usable measurements."""

import argparse
from collections import Counter
import json
from pathlib import Path


def summary(data, gap_cm=20):
    if not isinstance(gap_cm, int) or gap_cm < 0:
        raise ValueError("Use a non-negative integer for gap_cm")
    fps = data["fps"]
    observations = data["frames"]
    counts = Counter()
    for row in observations:
        players = row["players"]
        if row["ball"] is not None:
            counts["ball"] += 1
        players = [p for p in players if not p.get("coasting")]
        if len(players) != 2:
            continue
        counts["paired"] += 1
        if abs(players[0]["distance_to_t_m"] - players[1]["distance_to_t_m"]) <= gap_cm / 100:
            counts["near_tie"] += 1
        else:
            counts[min(players, key=lambda p: p["distance_to_t_m"])["slot"]] += 1
    return {
        "frames": len(observations),
        "visible_ball_measurements": counts["ball"],
        "paired_seconds": round(counts["paired"] / fps, 3),
        f"distance_gap_within_{gap_cm}cm_seconds": round(counts["near_tie"] / fps, 3),
        f"closer_to_t_by_more_than_{gap_cm}cm_seconds": {
            k: round(counts[k] / fps, 3) for k in ("player1", "player2")
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("json", type=Path)
    parser.add_argument("--gap-cm", type=int, default=20, help="Count smaller or equal gaps separately (default 20 cm). Use 0 for the demo.")
    args = parser.parse_args()
    if args.gap_cm < 0:
        parser.error("Use a non-negative gap")
    print(json.dumps(summary(json.loads(args.json.read_text()), args.gap_cm), indent=2))
