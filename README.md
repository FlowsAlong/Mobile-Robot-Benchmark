# PandaOmron joint-wear benchmark

This repository preserves the PandaOmron robosuite handoff and its held-out
pick-and-place comparison of a torque baseline, generalized momentum observer,
friction estimator, and drive classifier. The separate diagnostic sweep lives
in [work/v1](work/v1/README.txt).

## Audit the held-out results

From the repository root, run `python audit_comparison.py`. It uses only the
Python standard library and reads both protocols directly from the
[comparison archive](outputs/PandaOmron-four-detector-comparison.zip).
It checks the factorial coverage and recomputes outcomes and delays from
the recorded first alarms. The [original report](outputs/PandaOmron-held-out-comparison.html)
contains the aggregate results and the other condition breakdowns.

| Carry-only detector | Detected / 16 worn | Premature | Silent misses | Healthy false alarms / 8 |
| --- | ---: | ---: | ---: | ---: |
| Torque baseline | 0 | 16 | 0 | 8 |
| Momentum observer | 0 | 16 | 0 | 8 |
| Friction estimator | 6 | 8 | 2 | 4 |
| Drive classifier | 0 | 16 | 0 | 8 |

The friction estimator detected 6/8 worn carry-only runs at 12 °C with
no healthy false alarms. At 48 °C, all eight worn runs alarmed prematurely
and all four healthy runs alarmed. Under continuous forward motion it
detected 6/8 and 7/8 worn runs at 12 °C and 48 °C, respectively, with two
healthy false alarms at each temperature. Transfer completion fell from
72/96 attempts to 44/96 under continuous motion. Temperature here is a
parameter of the synthetic friction model.

## Reproduce from simulation

Extract the comparison ZIP into a separate directory and follow its
`README.txt`. The recorded simulation environment is Apple Silicon with
CPython 3.12 and `work/v1/requirements-macos.txt`. From the extracted root,
`python work/compare_transfers.py` rebuilds the carry-only runs and
`python work/compare_runs.py` rebuilds the continuous-motion runs. The two
`report.py` scripts in the archive summarize their respective score CSVs.
The rebuild commands overwrite extracted results. Some historical video
scripts reference the original Mac's fonts and ffmpeg path.

## Next experiment

Use the published comparison as historical evidence. Test whether an
episode-specific startup friction reference improves carry-only performance.
Compare the frozen friction estimator, a recalibrated scalar threshold, and
the startup-reference variant so any improvement from threshold recalibration
can be measured separately.

Generate disjoint development, healthy calibration, and final test sets.
Vary initial conditions, payload, temperature proxy, and motion parameters
across splits, with distinct torque-noise seeds. Within each final test cell
match the healthy and worn runs on their initial conditions and noise seed.
Reserve up to 10 s of healthy startup for the reference and put all wear
onsets after that point. Use the same monitoring window for all variants and
freeze model and threshold choices before opening the final test labels.

Report healthy false alarms, premature alarms, silent misses, detections and
conditional median delay by temperature and motion protocol. Include all
episodes in the primary results and report transfer completion separately.
This experiment is specified here for a future simulation run.

## Push to GitHub

Create an empty repository in your GitHub account, then run these commands
from this checkout with your repository URL.

```sh
git remote add origin https://github.com/OWNER/REPO.git
git push -u origin main
```
