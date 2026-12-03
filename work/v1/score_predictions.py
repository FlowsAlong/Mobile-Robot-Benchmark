"""Independent scorer. Submit a CSV with one first alarm (or blank) per test ID."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from protocol import SECONDS,HZ

def summarize(outcomes):
    counts = Counter(r["result"] for r in outcomes)
    delays = [r["delay_s"] for r in outcomes if r["result"]=="detected"]
    return dict(counts=dict(counts),median_delay_s=float(np.median(delays)) if delays else None,
                min_delay_s=min(delays,default=None),max_delay_s=max(delays,default=None))

def score_file(prediction_file):
    with open("data/manifest.csv") as f:
        test=[r for r in csv.DictReader(f) if r["split"]=="test"]
    with open(prediction_file) as f:
        submissions=list(csv.DictReader(f))
    predictions={r["episode"]:r["alarm_s"] for r in submissions}
    if len(predictions)!=len(submissions) or set(predictions)!={r["episode"] for r in test}:
        raise ValueError("Submit exactly one row for every test episode.")
    evaluated=[]
    for r in test:
        field=predictions[r["episode"]]
        alarm=float(field) if field else None
        if alarm is not None and not (8.0 <= alarm <= SECONDS and abs(alarm*HZ-round(alarm*HZ))<1e-8):
            raise ValueError("Alarms must be sample times within the 8-24 s evaluation window.")
        # Private onset is used only after the episode alarm is fixed.
        onset=float(r["onset_s"]) if r["onset_s"] else None
        if onset is None:
            status="healthy_clear" if alarm is None else "healthy_false_alarm"
        elif alarm is None:
            status="missed"
        else:
            status="early_alarm" if alarm<=onset else "detected"
        evaluated.append(dict(**r,alarm_s=alarm,result=status,
                              delay_s=round(alarm-onset,3) if status=="detected" else None))
    with open("episode_scores.csv","w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(evaluated[0]))
        writer.writeheader()
        writer.writerows(evaluated)
    stats={"overall":summarize(evaluated)}
    for key in ["profile","motion","temp_C","payload_kg"]:
        stats[key]={k:summarize([r for r in evaluated if r[key]==k])
                    for k in sorted({r[key] for r in evaluated})}
    # Common evaluation window for all submitted detectors.
    healthy=[r for r in evaluated if r["profile"]=="healthy"]
    start=8.0
    seconds=sum((r["alarm_s"] or SECONDS)-start for r in healthy)
    count=sum(r["alarm_s"] is not None for r in healthy)
    stats["healthy_at_risk_seconds"]=seconds
    stats["first_false_alarms_per_healthy_hour"]=count/(seconds/3600) if seconds else None
    Path("summary.json").write_text(json.dumps(stats,indent=2))
    print(json.dumps(stats,indent=2))

if __name__=="__main__":
    score_file(sys.argv[1])
