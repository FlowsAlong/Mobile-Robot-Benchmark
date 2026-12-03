"""Train on development, freeze against healthy calibration, then score blind traces."""
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from detector import prepare, fit, scores, first_alarm
from score_predictions import score_file
from protocol import HZ, SECONDS

def read(name):
    with (Path("data")/name).open() as f:
        return list(csv.DictReader(f))

def main():
    manifest = read("manifest.csv")
    assert len(manifest)==72 and len({r["seed"] for r in manifest})==72
    data = defaultdict(list)
    for row in read("observations.csv"):
        data[row["episode"]].append(row)
    assert set(data)=={r["episode"] for r in manifest}
    for rows in data.values():
        assert [int(r["step"]) for r in rows]==list(range(SECONDS*HZ))
    test = [r for r in manifest if r["split"]=="test"]
    with open("data/splits.csv","w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["episode","split"])
        writer.writerows((r["episode"],r["split"]) for r in manifest)
    for key in ["temp_C","payload_kg","motion","profile"]:
        seen={r[key] for r in manifest if r["split"]!="test"}
        held={r[key] for r in test}
        if key=="profile":
            held.remove("healthy")
        assert seen.isdisjoint(held)
    def trace(row):
        return prepare(data[row["episode"]])
    weights,sig = fit([(r["profile"],trace(r)) for r in manifest if r["split"]=="development"])
    peaks = [np.nanmax(scores(trace(r),weights,sig)) for r in manifest if r["split"]=="calibration"]
    threshold = float(max(peaks))
    Path("model.json").write_text(json.dumps(dict(weights=weights.tolist(),signature=sig.tolist(),
                                                  threshold_Nm=threshold),indent=2))
    with open("predictions.csv","w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["episode","alarm_s"])
        for r in test:
            values=scores(trace(r),weights,sig)
            writer.writerow([r["episode"],first_alarm(values,threshold)])
    score_file("predictions.csv")

if __name__=="__main__":
    main()
