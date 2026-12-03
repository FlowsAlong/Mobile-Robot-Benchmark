from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from io import BytesIO
import numpy as np
root=Path('work')
with ZipFile('outputs/PandaOmron-four-detector-comparison.zip','w',ZIP_DEFLATED) as z:
    z.write(root/'comparison/README.txt','README.txt')
    for name in ['compare_runs.py','compare_transfers.py','transfer.py','momentum.py','friction_est.py','drive_classifier.py','v1/simulate.py','v1/protocol.py','v1/requirements-macos.txt']:
        z.write(root/name)
    for folder in ['comparison','transfer-eval']:
        for name in ['report.py','episode-results.csv','summary.csv']:
            z.write(root/folder/name)
        for p in sorted((root/folder/'runs').glob('*.npz')):
            z.write(p)
    for name in ['momentum-scores','friction-scores','transfer-detector','classifier-scores']:
        p=root/(name+'.npz')
        buf=BytesIO()
        np.savez(buf,threshold=np.load(p)['threshold'])
        z.writestr(str(p),buf.getvalue())
