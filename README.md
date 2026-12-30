# Multistage Target Defense Games Under Sensing Constraints

Simulation code and numerical data accompanying the manuscript by Shaocong Wang, Weisheng Chen, Jing Chang, Wei Liu, and Hao Dai.

## Model and experiments

A defender protects a circular target in the presence of a known line-segment obstacle and limited sensing. The code evaluates joint selection of the deployment radius, deployment orientation, and first mutual-detection states.

The representative numerical scenario uses target radius 1 m, defender speed 1 m/s, attacker speed 0.414 m/s, surveillance extension 0.27 m, attacker sensing radius 0.128 m, obstacle midpoint (1.135, 0) m, and obstacle length 0.232 m.

## Install

Python 3.10 or later is recommended. From this folder:

```bash
python -m pip install -r requirements.txt
```

## Run

```bash
python run_reproduction.py
```

This reruns the primary coverage and trajectory calculations, independently integrates 320 capture trajectories in four Cartesian coordinates, checks 45 additional trajectories across three prescribed clearance margins, and regenerates the five numerical figure panels. The computation uses the stored feasible deployment and global-bound certificate as input. It does not rerun the expensive global certificate by default.

Additional computations:

```bash
python scripts/experiments.py sweep
python scripts/certify_revision.py
```

The first command recomputes the 39 parameter scenarios. The second recomputes the interval upper bound at 35-digit arithmetic precision and can take substantially longer than the default reproduction.

## Main outputs

- `qa/primary.json`: deployment, two detection-state templates, common response, directional grid checks, and representative event times.
- `qa/sweep.json`: 39 parameter scenarios for obstacle length and attacker speed.
- `qa/outward_interval_certificate_20261127.json`: stored global enclosure.
- `qa/margin_trajectory_checks.json`: 45 additional trajectory checks.
- `qa/独立核验结果.json`: independent Cartesian-coordinate verification of 320 trajectories.
- `qa/multistage.csv`: complete representative attacker and defender trajectories.
- `figures/sim01_deployment_map.pdf` through `sim05_response_comparison.pdf`: numerical figures. Subpanel lettering and caption placement are handled in the manuscript.

## Reported numerical design

The selected deployment has radius approximately 0.742949 m and orientation 46.1481 degrees. The directional coverage is approximately 24.1467%, compared with 22.9627% for the jointly optimized collinear-response family implemented here. These values compare the explicitly implemented policy families in this repository.

The stored enclosure is 1.517179671314 to 1.517362681432 radians, corresponding to a coverage gap below 0.002913 percentage points.

## Layout

- `research/`: geometry, coverage, state selection, interval bounds, independent integration, and input data.
- `scripts/`: experiment and plotting entry points.
- `qa/`: reference numerical results and newly computed verification outputs.
- `figures/`: numerical figure outputs.
- `run_reproduction.py`: default reproduction workflow.
- `requirements.txt`: Python dependencies.

Plotting requests Times New Roman. Matplotlib uses an installed fallback if that font is unavailable. PDF plots remain vector graphics.

## Publication and citation

Manuscript title: *Multistage Target Defense Games Under Sensing Constraints*.

Authors: Shaocong Wang, Weisheng Chen, Jing Chang, Wei Liu, and Hao Dai.

The manuscript has no publication DOI assigned in this repository.
