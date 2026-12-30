# Multistage Target Defense Games Under Sensing Constraints

<p align="center"><img src="docs/images/fig01_scene_stages.png" alt="Circular target, known obstacle, deployment location, and transitions from unilateral observation to mutual observation and capture" width="960"></p>

*Target-defense environment and information stages. The defender deploys before the attacker arrival direction is known and responds after surveillance detects the attacker.*

Research code and numerical data accompanying the manuscript by **Shaocong Wang, Weisheng Chen, Jing Chang, Wei Liu, and Hao Dai**.

This project studies how a defender can protect a circular target with limited sensing and a known line-segment obstacle. Obstacle geometry changes the attacker approach path and the time available for the defender to respond. The method jointly selects the deployment radius, deployment orientation, and first mutual-detection states to maximize guaranteed directional coverage.

**Explore:** [Defense sequence](#defense-sequence) · [Method geometry](#method-geometry) · [Numerical results](#numerical-results) · [Verification](#verification) · [Install](#install) · [Run](#run)

## Defense Sequence

<p align="center"><img src="docs/images/sim04_multistage_sequence.png" alt="Four successive snapshots of endpoint sensing, endpoint passage, mutual detection, and capture" width="960"></p>

*Four snapshots of one continuous defense process: the attacker senses an obstacle endpoint, passes it, detects the defender, and is captured. Red denotes the attacker trajectory and blue denotes the defender trajectory.*

In this example, endpoint sensing occurs at approximately **0.012 s**, endpoint passage at **0.321 s**, mutual detection at **0.562 s**, and capture at **0.658 s**. The snapshots use the same deployment and attacker approach throughout.

## Method Geometry

### Obstacle Endpoint Approach

<p align="center"><img src="docs/images/fig02_endpoint_approach.png" alt="Attacker endpoint bypass, selected detection state, and enlarged endpoint sensing geometry" width="960"></p>

*An obstacle-intersecting radial approach becomes an endpoint bypass. The enlarged sensing geometry determines when the endpoint is detected and how much response time is available.*

The route and sensing event enter the reachable detection-state calculation. This connects the known obstacle location to the defender response instead of treating the obstacle as a separate plotting element.

### Joint Deployment and Detection-State Selection

<p align="center"><img src="docs/images/fig04_deployment_geometry.png" alt="Selectable noncollinear detection states and the resulting obstacle-dependent joint deployment geometry" width="960"></p>

*Selectable mutual-detection states and their associated coverage geometry. The deployment position and subsequent responses are chosen under the same directional coverage objective.*

Under the manuscript conditions, two detection-state templates suffice to attain maximum coverage within the prescribed deployment region and admissible state family. One provides direct and near-endpoint coverage, and the other provides the far-endpoint response.

### Common Response Before Route Identification

<p align="center"><img src="docs/images/fig05_common_response.png" alt="Intersection of reachable disks defining a shared defender response before endpoint choice is observed" width="520"></p>

*The feasible intersection defines an intermediate defender position shared by both endpoint branches before observations distinguish them.*

The defender follows a common initial motion while the attacker endpoint choice remains unresolved. After branch identification, it follows the corresponding response to the selected detection state.

### Capture Geometry

<p align="center"><img src="docs/images/fig06_capture_geometry.png" alt="Apollonius equal-arrival disk and nested disks with a defender capture envelope" width="960"></p>

*Equal-arrival geometry and the nested-disk capture construction. The defender envelope links the selected detection state to obstacle avoidance and subsequent capture.*

The post-detection control preserves target and surveillance clearance and achieves finite-time capture for the covered directions under the stated conditions.

## Numerical Results

### Deployment Coverage Maps

<p align="center"><img src="docs/images/sim01_deployment_map.png" alt="Coverage heatmaps over candidate defender deployment positions with enlarged views near the returned deployments" width="860"></p>

*Coverage obtained with collinear responses and selectable detection states. Enlarged panels resolve the variation around the selected deployments.*

Colors show coverage attained by the sampled state family at each deployment position. Gray marks positions with no feasible sampled state. The magenta target boundary, dashed surveillance boundary, and black obstacle locate the defense environment.

### Covered Directions and Coverage Components

<p align="center"><img src="docs/images/sim02_directional_coverage.png" alt="Circular scene showing covered angular arcs and a comparison of direct, near-endpoint, and far-endpoint coverage components" width="960"></p>

*Covered arrival directions shown on the circular scene and as angular intervals. The component values distinguish direct, near-endpoint, and far-endpoint responses.*

| Design | Deployment radius | Deployment orientation | Guaranteed directional coverage |
| :--- | ---: | ---: | ---: |
| Reference-radius collinear | 0.715330 m | 43.9732° | 22.9597% |
| Joint collinear | 0.706565 m | 43.9677° | 22.9627% |
| Joint state selection | 0.742949 m | 46.1481° | 24.1467% |

The selected-state design increases coverage by **1.183944 percentage points** over the jointly optimized collinear-response family implemented in this repository.

### Obstacle Length and Attacker Speed

<p align="center"><img src="docs/images/sim03_parameter_map.png" alt="Coverage-gain heatmap and coverage curves across obstacle lengths and three attacker speeds" width="960"></p>

*Coverage variation across obstacle lengths and attacker speeds. The heatmap summarizes the gain over collinear responses, and the curves compare selected-state and collinear designs.*

The parameter study contains **39 scenarios**, combining 13 obstacle lengths with three attacker speeds. These plots show how the deployment benefit changes with obstacle geometry and attacker capability.

### Same Deployment and Route, Different Detection-State Selection

<p align="center"><img src="docs/images/sim05_response_comparison.png" alt="Matched attacker route and defender deployment: target breach with a fixed collinear response versus capture with a selected noncollinear response" width="960"></p>

*Matched response comparison. Both panels use the same initial defender deployment and the same obstructed attacker path. The lower insets resolve the different terminal outcomes.*

With the fixed collinear response, the attacker reaches the target while the players remain approximately **16.7 mm** apart. With the selected noncollinear state, capture occurs with approximately **1.44 mm** target clearance. The comparison isolates the effect of detection-state selection.

## Verification

| Verification item | Reproduced result |
| :--- | :--- |
| Independent Cartesian-coordinate trajectory integrations | 320 trajectories, all captured |
| Additional prescribed-clearance tests | 45 trajectories, all captured |
| Largest capture-duration difference between integration formulations | 4.91 × 10⁻⁸ s |
| Parameter sweep | 39 scenarios |
| Independent incident-angle grids | 3,600 / 14,400 / 57,600 directions |
| Stored global coverage gap | Below 0.002913 percentage points |

The default reproduction script recomputes coverage and trajectory checks and generates the five numerical figure files. It uses the stored global certificate as input. The interval-certification command below recomputes that bound separately.

## Model Parameters

The representative scenario uses target radius **1 m**, defender speed **1 m/s**, attacker speed **0.414 m/s**, surveillance extension **0.27 m**, attacker sensing radius **0.128 m**, obstacle midpoint **(1.135, 0) m**, and obstacle length **0.232 m**.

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

Publication information will be added when available.
