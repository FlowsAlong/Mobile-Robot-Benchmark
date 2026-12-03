"""Audit the published PandaOmron first alarms directly from the release ZIP."""

import argparse
import csv
import io
import statistics
from collections import Counter
from pathlib import Path
from zipfile import ZipFile


DEFAULT_ARCHIVE = (
    Path(__file__).resolve().parent / "outputs/PandaOmron-four-detector-comparison.zip"
)
DETECTORS = (
    "Torque baseline", "Momentum observer", "Friction estimator", "Drive classifier"
)
PROFILES = {"healthy": None, "linear": 11, "quadratic": 17}


def read_results(archive, protocol):
    with archive.open(f"work/{protocol}/episode-results.csv") as source:
        rows = list(csv.DictReader(io.TextIOWrapper(source, encoding="utf-8")))
    keys = {
        (row["mass_kg"], row["temp_C"], row["base"], row["profile"], row["detector"])
        for row in rows
    }
    expected = {
        (mass, temp, motion, profile, detector)
        for mass in ("0.08", "0.18")
        for temp in ("12", "48")
        for motion in ("sine", "chirp")
        for profile in PROFILES
        for detector in DETECTORS
    }
    if keys != expected or len(rows) != len(expected):
        raise ValueError(f"{protocol}: expected one row per condition and detector")
    for row in rows:
        onset = PROFILES[row["profile"]]
        alarm = float(row["alarm_s"]) if row["alarm_s"] else None
        if alarm is not None and not (
            0.05 <= alarm <= 40 and abs(alarm * 20 - round(alarm * 20)) < 1e-8
        ):
            raise ValueError(f"{protocol}: alarm outside the 20 Hz grid: {row}")
        if onset is None:
            result = "clear" if alarm is None else "false alarm"
        elif alarm is None:
            result = "silent miss"
        elif alarm <= onset:
            result = "premature"
        else:
            result = "detected"
        delay = round(alarm - onset, 3) if result == "detected" else None
        stored_delay = float(row["delay_s"]) if row["delay_s"] else None
        stored_onset = float(row["onset_s"]) if row["onset_s"] else None
        if (onset, result, delay) != (stored_onset, row["result"], stored_delay):
            raise ValueError(f"{protocol}: inconsistent first-alarm scoring: {row}")
    return rows


def report(rows):
    for detector in DETECTORS:
        for temp in ("12", "48"):
            selected = [
                row for row in rows
                if row["detector"] == detector and row["temp_C"] == temp
            ]
            counts = Counter(row["result"] for row in selected)
            delays = [float(row["delay_s"]) for row in selected if row["delay_s"]]
            median = f"{statistics.median(delays):.3f} s" if delays else "-"
            print(
                f"| {detector} | {temp} | {counts['detected']}/8 | "
                f"{counts['premature']} | {counts['silent miss']} | "
                f"{counts['false alarm']}/4 | {median} |"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    args = parser.parse_args()
    with ZipFile(args.archive) as archive:
        for protocol, title in (
            ("transfer-eval", "Carry-only forward motion"),
            ("comparison", "Continuous forward motion"),
        ):
            rows = read_results(archive, protocol)
            print(f"\n## {title}\n")
            print("| Detector | Temp (C) | Detected | Premature | Missed | Healthy false alarms | Median delay |")
            print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
            report(rows)


if __name__ == "__main__":
    main()
