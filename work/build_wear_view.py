import csv,json,sys,html
from pathlib import Path
from collections import defaultdict
import numpy as np
root=Path("work/v1")
sys.path.insert(0,str(root))
from detector import prepare,scores,first_alarm
cases=list(csv.DictReader((root/"episode_scores.csv").open()))
obs=defaultdict(list)
for r in csv.DictReader((root/"data/observations.csv").open()): obs[r["episode"]].append(r)
m=json.loads((root/"model.json").read_text())
threshold=m["threshold_Nm"]
configs={}; by=defaultdict(list)
names={"detected":"Post-onset detection","early_alarm":"Premature alarm","healthy_false_alarm":"Healthy false alarm","healthy_clear":"Healthy, no alarm"}
for r in cases:
    eid=r['episode']; rows=obs[eid]; s=scores(prepare(rows),np.array(m["weights"]),np.array(m["signature"]))
    t=first_alarm(s,threshold)
    assert t==(float(r["alarm_s"]) if r["alarm_s"] else None)
    refs=[dict(axis="y",value=threshold,label="Alarm threshold")]
    if r["onset_s"]:refs.append(dict(axis="x",value=float(r["onset_s"]),label="Wear onset"))
    if t:refs.append(dict(axis="x",value=t,label="First alarm"))
    vals=[[float(a["time_s"]),float(v)] for a,v in zip(rows,s) if np.isfinite(v)]
    motion={'two_tone':'two-tone base','chirp':'frequency-sweep base'}[r['motion']]
    profile={'healthy':'healthy','convex':'quadratic wear','smoothstep':'smoothstep wear'}[r['profile']]
    label=f"{eid} · {profile} · {r['payload_kg']} kg · {r['temp_C']}°C · {motion}"
    text=names[r["result"]]
    if t:text+=f" at {t:.2f} s"
    if r["delay_s"]:text+=f" · {float(r['delay_s']):.2f} s after onset"
    if r["result"]=="early_alarm":text+=f" · {float(r['onset_s'])-t:.2f} s before onset"
    by[r["result"]].append((eid,label,text))
    configs[eid]=dict(id="elbow-score",title="Detector score over time",columns=["Time","Score"],rows=vals,height=280,spec=dict(type="line",x="Time",y="Score",xLabel="Episode time (s)",yLabel="Wear score (Nm)",xDomain=[6,24],referenceLines=refs,showLegend=False))
lo=min(row[1] for c in configs.values() for row in c["rows"]); hi=max(row[1] for c in configs.values() for row in c["rows"])
for c in configs.values():c["spec"]["yDomain"]=[np.floor(lo*2)/2,np.ceil(hi*2)/2]
default=min((r for r in cases if r["result"]=="detected"),key=lambda r:abs(float(r["delay_s"])-3.1))["episode"]
options=[]
for status,group in by.items():
    options.append(f'<optgroup label="{names[status]} ({len(group)})">')
    for eid,label,text in group:options.append(f'<option value="{eid}" data-detail="{text}" {"selected" if eid==default else ""}>{label}</option>')
    options.append('</optgroup>')
charts=[f'<script type="application/json" data-viz-chart data-run="{e}">{json.dumps(c,separators=(",",":"))}</script>' for e,c in configs.items()]
path=Path('/Users/emery/.codex/visualizations/2026/11/25/01a21506-51b8-7220-8bee-5bb8220a9413/pandaomron-wear-traces.html')
path.write_text(Path('work/wear-view.template').read_text().replace("OPTIONS","".join(options)).replace("CHARTS","\n".join(charts)))
assert path.stat().st_size<1000000
