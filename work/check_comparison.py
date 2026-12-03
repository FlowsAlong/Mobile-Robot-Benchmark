import numpy as np,csv
from pathlib import Path
for dirname in ['transfer-eval','comparison']:
    folder=Path('work')/dirname
    rows=list(csv.DictReader((folder/'episode-results.csv').open()))
    assert len(rows)==96
    forward=[]
    for start in range(0,24,3):
        with np.load(folder/'runs'/f'{start:02}.npz') as z:
            ctrl=z['q']
        for off,onset in [(1,11),(2,17)]:
            with np.load(folder/'runs'/f'{start+off:02}.npz') as z:
                q=z['q']
                np.testing.assert_allclose(ctrl[:onset*20+1],q[:onset*20+1],atol=1e-10,rtol=0)
                forward.append(np.ptp(q[:,0]))
    print(dirname,'matched pre-onset trajectories; forward excursions',min(forward),max(forward))
