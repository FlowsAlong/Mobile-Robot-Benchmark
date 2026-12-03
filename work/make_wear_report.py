import csv
import json
from pathlib import Path
from statistics import median
from html import escape
folder=Path("work/v1")
cases=list(csv.DictReader((folder/"episode_scores.csv").open()))
summary=json.loads((folder/"summary.json").read_text())
threshold=json.loads((folder/"model.json").read_text())["threshold_Nm"]
def table(rows):
    head,*body=rows
    return "<table><thead><tr>"+''.join(f"<th>{escape(str(x))}</th>" for x in head)+"</tr></thead><tbody>"+''.join("<tr>"+''.join(f"<td>{escape(str(x))}</td>" for x in row)+"</tr>" for row in body)+"</tbody></table>"
def outcomes(rows):
    worn=[r for r in rows if r['profile']!='healthy']
    healthy=[r for r in rows if r['profile']=='healthy']
    delay=[float(r['delay_s']) for r in rows if r['result']=='detected']
    return [f"{len(delay)}/{len(worn)}" if worn else "—",sum(r['result']=='missed' for r in rows),
            sum(r['result']=='early_alarm' for r in rows),f"{median(delay):.2f} s" if delay else "—",
            f"{sum(r['result']=='healthy_false_alarm' for r in rows)}/{len(healthy)}" if healthy else "—"]
ops=[["Held-out operating condition","Detected / worn","Missed","Premature","Median delay","False / healthy"]]
ops.append(["All runs",*outcomes(cases)])
for key,labels in [('profile',{'convex':'Quadratic wear','smoothstep':'Smoothstep wear'}),
                   ('motion',{'two_tone':'Two-tone base','chirp':'Frequency-sweep base'}),
                   ('payload_kg',{'0.45':'0.45 kg','1.25':'1.25 kg'}),
                   ('temp_C',{'29':'29°C','46':'46°C'})]:
    for value,label in labels.items():
        ops.append([label,*outcomes([r for r in cases if r[key]==value])])
design=[['Split','Episodes','Temperature','Added payload','Base motion','Wear'],
['Development',16,'20, 40°C','0, 1 kg','Parked or single sine','Healthy or linear'],
['Calibration',8,'24, 36°C','0.2, 0.8 kg','Parked or single sine','Healthy'],
['Test',48,'29, 46°C','0.45, 1.25 kg','Two-tone or frequency sweep','Healthy, quadratic or smoothstep']]
delays=[float(r['delay_s']) for r in cases if r['delay_s']]
delay_range=f"{min(delays):.2f}–{max(delays):.2f} s" if delays else 'undefined'
html=f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>PandaOmron wear benchmark v1</title>
<style>body{{font:17px/1.55 system-ui,sans-serif;color:#182b33;max-width:1000px;margin:4rem auto;padding:0 1.4rem}} h1,h2{{line-height:1.2}}h2{{margin-top:2rem}}table{{border-collapse:collapse;width:100%;font-size:.9em}}th,td{{border-bottom:1px solid #cbd6d8;text-align:left;padding:.55em}}th{{background:#eaf1f0}}.wrap{{overflow:auto}}@media print{{body{{margin:0}}tr{{break-inside:avoid}}}}</style>
<h1>PandaOmron joint-wear benchmark v1</h1><p>A mobile Panda arm repeats a two-second elbow sweep while a controller drives the Omron base. The task is to raise a first alarm after friction begins to increase. Measurements come from 72 headless robosuite 1.5.2 / MuJoCo 3.3.7 episodes at 20 Hz.</p>
<h2>Held-out results</h2><div class="wrap">{table(ops)}</div>
<p>Rows group the same 48 runs in different ways. A premature alarm occurs by wear onset and consumes the episode’s first alarm. Misses have no alarm by 24 s. The median includes post-onset detections only. Detected delays ranged from {delay_range}. Healthy episodes contributed {summary['healthy_at_risk_seconds']:.2f} s of monitored time to first alarm or episode end, giving {summary['first_false_alarms_per_healthy_hour']:.2f} observed first false alarms per healthy hour.</p>
<h2>Split and controls</h2><div class="wrap">{table(design)}</div>
<p>The test crosses both temperatures, both masses, both base motions and all three health conditions, with two runs per cell. Seeds change measurement noise and initial base phase. Each wear family uses two distinct onset, duration and peak combinations. Quadratic ramps reach 1.15 or 1.65 Nm in 11 or 13 s. Smoothstep ramps reach 2.4 or 1.85 Nm in 9 or 12 s. Differences between families combine shape, severity and timing.</p>
<h2>How the alarm works</h2><p>The first six seconds are healthy. After discarding the startup cycle, the detector averages two cycles of torque at each arm phase. A regression learned on healthy development runs adjusts for base motion. A pattern learned from the linear wear runs determines which torque changes count as evidence of wear. At each step, the detector scores the preceding two seconds and alarms after three successive scores above {threshold:.3f} Nm. The threshold is the largest healthy calibration score. Monitoring starts at 8 s. Onsets range from 7 to 10 s, so some wear starts during initialization of the first scoring window.</p>
<h2>Scope of the result</h2><p>The benchmark assumes a healthy startup, one instrumented elbow, a repeated diagnostic trajectory, and a fixed payload and temperature within each episode. Temperature modifies the simulated friction law. Physical validation, operation with changing loads midway through a run, and a long-duration false-alarm rate remain open. Use the condition manifest, sensor traces and standalone scorer in the benchmark archive to reproduce or extend the test.</p></html>"""
Path("outputs/PandaOmron-v1-results.html").write_text(html)
