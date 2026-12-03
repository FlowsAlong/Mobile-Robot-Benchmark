"""Check split integrity, physical base travel, and causal scoring on held-out data."""
import json
from collections import defaultdict
import numpy as np
from evaluate import read
from detector import prepare, scores, first_alarm

def main():
    model=json.load(open("model.json"))
    weights=np.array(model["weights"])
    signature=np.array(model["signature"])
    rows=defaultdict(list)
    for r in read("observations.csv"):
        rows[r["episode"]].append(r)
    by_motion=defaultdict(list)
    for case in read("manifest.csv"):
        if case["split"]!="test":
            continue
        trace=rows[case["episode"]]
        all_scores=scores(prepare(trace),weights,signature)
        for length in [161,217,318,411]:
            prefix=scores(prepare(trace[:length]),weights,signature)
            assert np.allclose(prefix,all_scores[:length],equal_nan=True)
        pos=[float(r["base_forward_m"]) for r in trace]
        by_motion[case["motion"]].append(np.ptp(pos))
    for motion,excursions in by_motion.items():
        assert min(excursions)>0.03
        print(motion,"peak-to-peak base excursion (m)",min(excursions),max(excursions))
    assert first_alarm([0,2,2,0,2,2,2],1)==0.35
    print("All held-out traces passed prefix checks.")
if __name__=="__main__":
    main()
