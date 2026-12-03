"""Score one pilot trace. The nominal healthy reference is reserved for calibration."""
import csv
import itertools
import sys
from collections import defaultdict
from statistics import median

def score(path, channel="angle_rad", threshold=0.01):
    traces = defaultdict(list)
    with open(path) as f:
        for row in csv.DictReader(f):
            key = tuple(int(row[k]) for k in ("repeat","temperature_C","payload_kg","base_moving","wear"))
            traces[key].append({k:float(v) for k,v in row.items() if v})
    assert len(traces) == 17 and all(len(trace)==160 for trace in traces.values())
    print(channel, "threshold", threshold)
    reference = traces[0,25,0,0,0]
    delays, effects, travel = [], [], []
    healthy_alarms = early = misses = 0
    for temp, mass, moving, wear in itertools.product([25,45],[0,1],[0,1],[0,1]):
        trace = traces[0,temp,mass,moving,wear]
        consecutive = 0
        alarm = None
        for ref, row in zip(reference,trace):
            consecutive = consecutive + 1 if abs(ref[channel]-row[channel]) > threshold else 0
            if consecutive == 3:
                alarm = row["time_end_s"]
                break
        if wear and alarm is not None and alarm > 2:
            delays.append(alarm-2)
        elif wear and alarm is not None:
            early += 1
        elif wear:
            misses += 1
        elif trace is not reference and alarm is not None:
            healthy_alarms += 1
        if wear:
            healthy = traces[0,temp,mass,moving,0]
            delta = [abs(a['angle_rad']-b['angle_rad']) for a,b in zip(trace[-20:],healthy[-20:])]
            effects.append(sum(delta)/len(delta))
        if moving:
            base = [r["base_forward_m"] for r in trace]
            travel.append(max(base)-min(base))
    if channel == "actuator_Nm":
        paired_delays = []
        for temp, mass, moving in itertools.product([25,45],[0,1],[0,1]):
            healthy = traces[0,temp,mass,moving,0]
            worn = traces[0,temp,mass,moving,1]
            consecutive = 0
            for ref, row in zip(healthy, worn):
                consecutive = consecutive + 1 if abs(ref[channel]-row[channel]) > threshold else 0
                if consecutive == 3:
                    paired_delays.append(row["time_end_s"] - 2)
                    break
        print("matched healthy replay diagnostic: detections, median delay:", len(paired_delays), median(paired_delays) if paired_delays else None)
    repeat = traces[1,45,1,1,1]
    original = traces[0,45,1,1,1]
    print("held-out healthy alarms / 7:", healthy_alarms, "post-onset / early / missed:", len(delays),early,misses)
    print("median post-onset delay (s):",median(delays) if delays else None)
    print("matched mean absolute angle difference, final second, min/max rad:",min(effects),max(effects))
    print("moving base excursion range m:",min(travel),max(travel))
    print("max repeat angle difference rad:",max(abs(a['angle_rad']-b['angle_rad']) for a,b in zip(repeat,original)))

if __name__ == "__main__":
    score(sys.argv[1])
    if len(sys.argv) > 2 and sys.argv[2] == "effort":
        score(sys.argv[1], "actuator_Nm", 1.0)
