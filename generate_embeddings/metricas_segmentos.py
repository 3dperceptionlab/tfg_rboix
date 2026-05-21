#!/usr/bin/env python3

import csv
from pathlib import Path
from statistics import mean

PATH_CSV = Path("/datasets/MECCANO_action_annotations/MECCANO_val_actions.csv")


def parse_frame(frame_name: str) -> int:
    stem = Path(frame_name).stem
    digits = "".join(ch for ch in stem if ch.isdigit())
    if not digits:
        raise ValueError(f"No digits found en frame: {frame_name}")
    return int(digits)


def main() -> None:
    if not PATH_CSV.exists():
        raise FileNotFoundError(f"No existe archivo: {PATH_CSV}")

    segments = []
    per_action = {}

    with PATH_CSV.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        for idx, row in enumerate(reader, start=1):
            if not row or len(row) < 5:
                continue
            video_id, action_id, action_name, start_name, end_name = row[:5]
            try:
                start_frame = parse_frame(start_name)
                end_frame = parse_frame(end_name)
            except ValueError as exc:
                print(f"Línea {idx}: salto - {exc}")
                continue

            if end_frame < start_frame:
                print(f"Línea {idx}: end < start -> {start_frame} > {end_frame}")
                continue

            duration = end_frame - start_frame + 1
            segments.append((duration, video_id, action_id, action_name, start_frame, end_frame))
            per_action.setdefault(action_name, []).append(duration)

    if not segments:
        print("No hay segmentos válidos.")
        return

    segments.sort(key=lambda x: x[0], reverse=True)

    durations = [d for d, *_ in segments]
    media_total = mean(durations)
    top_n = min(10, len(segments))

    print(f"Segmentos totales: {len(segments)}")
    print(f"Duración media total: {media_total:.2f} frames")
    print(f"Segmento más largo: {segments[0][0]} frames -> {segments[0][3]} (video={segments[0][1]}) {segments[0][4]}-{segments[0][5]}")

    print(f"\nTop {top_n} segmentos más largos:")
    for i, (d, vid, aid, aname, s, e) in enumerate(segments[:top_n], start=1):
        print(f"{i:2d}. {d:6d} frames - video={vid} action={aname} [{s}-{e}]")

    print("\nMedia por acción (ordenada desc):")
    action_stats = []
    for action, ds in per_action.items():
        action_stats.append((action, mean(ds), max(ds), min(ds), len(ds)))
    action_stats.sort(key=lambda x: x[1], reverse=True)

    for action, avg, mx, mn, count in action_stats[:10]:
        print(f"  - {action}: avg={avg:.2f} max={mx} min={mn} n={count}")


if __name__ == "__main__":
    main()
