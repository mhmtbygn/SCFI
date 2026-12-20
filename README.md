# SCFI (source-conditioned flow identifiability): code and computational results

Repository: https://github.com/mhmtbygn/SCFI

This repository holds the analysis code of SCFI (source-conditioned flow identifiability). It runs on two public archives: the HCP structural connectomes of Fallon et al. and the five MR-AIV mouse inferred-speed maps and front-tracking velocity vectors of Stevens Boster et al. Synthetic network, circuit and inversion analyses run on these graphs or on seeded random graphs and are labelled as synthetic in the outputs. The input archives are not redistributed.

## Reproduction

Tested with Python 3.12.16 and the package versions in `requirements.txt`. On two CPU cores, the structural, theoretical and benchmark stages take about a quarter of an hour, the long-chain null (`null_sensitivity.py`, 1,200 chains of 2,420,000 moves) about two core-hours, and the optional helicity test longer still because of its 2,000-resample bootstrap on 200 synthetic fields per condition; `--workers` sets the number of processes.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python run_all.py --connectome "/path/to/connectome (1).zip" --speed "/path/to/nifti_results.zip" --frontdata "/path/to/Data.zip" --output reproduced --workers 2
unzip "/path/to/connectome (1).zip" -d connectomes
python revision_analyses.py --data connectomes --out reproduced/results --workers 2 --long-chains
python revision_tables.py --results reproduced/results
python -m pip install pytest && python -m pytest -q tests
```

`run_all.py` checks the SHA-256 of every input before use and writes all CSV files to `reproduced/results` and all figures to `reproduced/figures`. The output folder must be new or empty. With `--frontdata`, `run_all.py` also runs `helicity.py` on the front-tracking vectors in `Data.zip` of the same MR-AIV record; without it, the helicity test is skipped.

| Input archive | SHA-256 | Source |
|---|---|---|
| `connectome (1).zip` | `fb4ab259791cc718ac377a4cf0f5608eedf3ddf9e46ffd4b668875b09f8356ab` | Fallon et al., DOI 10.5281/zenodo.4643074; three MAT files (68, 200 and 360 regions), 100 shared participants |
| `nifti_results.zip` | `84563dd3b653cf48259b7c34932589c2a6df390ace15c22ed54a2782413e58bd` | Stevens Boster et al., DOI 10.5281/zenodo.15345392; five scalar speed maps |
| `Data.zip` | `7e826173cafb3a303174d2d39aaa32bc8bf76ba392bf64999b3cf7fe62066719` | Same record; front-tracking velocity vectors in `Data/Real_Data/M1`–`M5/Front_Tracking.mat` |

Running the scripts writes outputs to `results/` and `figures/`; these folders are not tracked in this repository. Values can differ in the last floating-point digits across BLAS builds.

## Scripts and outputs

| Script | Outputs | Content |
|---|---|---|
| `structural.py` | `structural_subjects`, `structural_nulls`, `structural_ablation` | GWTS, four finite null protocols, weight sensitivity, ranked and matched ablation |
| `null_sensitivity.py` | `long_null`, `long_null_summary` | Four dispersed-start N2 chains of 2,400,000 moves per participant, with split R-hat, effective sample size and the recorded null states used for per-graph empirical p-values |
| `probe_geometry.py` | `probe_geometry` | Numerical rank, spectral participation rank and local Gaussian index under one, two and five probes |
| `fluid.py` | `speed_summary`, `fluid_*` | Speed summaries, in-sample, spatial-block and leave-one-mouse-out maximum-entropy models, threshold and smoothing sensitivity |
| `theory.py` | `theorem_tests`, `counterexamples`, `compliance`, `adaptive`, `memory_trace`, `logic`, `stability` | Numerical checks of the theorems on seeded synthetic networks and circuits |
| `sequential.py` | `sr_latch`, `d_latch`, `ring`, `sequential_summary` | Feedback circuit simulations |
| `summarize.py` | summary tables, `planned_power`, `physical_scales`, figures | Participant-level inference, exact signed-rank tests, dimensional scales and figures |
| `active_design.py` | `active_design_*` | Partial-readout source design on all 300 graphs (518,400 trial records) |
| `design_robustness.py` | `design_robustness_*` | Reference-conductance mismatch and correlated noise (172,800 records) |
| `ensemble_design.py` | `ensemble_design_*` | Uncertainty-ensemble design and linear minimum-MSE decoding (172,800 records) |
| `joint_power.py` | `joint_power` | Joint decision power for the prospective design |
| `extension_figures.py` | figures | Source-design and joint-power figures |
| `boundary_observability.py` | `boundary_*` | Static and frequency-domain terminal readout (54,000 records, 1,800 Jacobian checks) |
| `copula_validation.py` | `copula_*` | Gaussian-copula baseline for the scalar speed patterns |
| `boundary_figures.py` | figure | Terminal readout and copula figure |
| `extended_checks.py` | `geometric_null`, `clustering_comparator`, `dipole_placement`, `benchmark_mc` | Distance-matched exponential-distance-rule null for GWTS, Onnela weighted-clustering comparator, single-source placement with the dissipation bound, Monte Carlo spread of the 360-region benchmarks over five further seeds |
| `weight_remap.py` | `weight_remap` | N2 states with the default schedule and their rank-remapping onto the observed weight values, with the share of low null weights and the strength error after remapping |
| `dipole_bound.py` | `dipole_bound`, `probe_bound`, `edge_leverage` | Dipole locality bound: participation rank of single dipoles across motif edges against the trace-share, refined and leverage bounds, and of sums of two to five dipoles against the sum of their single-probe ranks |
| `edge_control.py` | `edge_control` | Weight-weighted triangle share and the edge-weight–detour-conductance correlation on the observed graph and on short N2 and distance-rule null states, as simpler controls for GWTS |
| `tables.py` | `long_null_pergraph`, `table_long_chains`, `weight_remap_summary`, `table_distance_rule`, `table_clustering`, `table_dipoles`, `table_dipole_bound`, `table_edge_control` | Participant-level summaries of the long chains, distance-rule null, clustering comparator and dipole checks, the per-graph empirical p-values and the weight-remap summary |
| `helicity.py` | `helicity_test`, `helicity_summary`, `helicity_power` | Signed helicity test (the column `voxels` counts valid voxels before block screening and `voxels_tested` the voxels of the retained blocks that enter the statistic) of passive Darcy transport on the front-tracking vectors with a spatial block bootstrap, regional octant test, Fisher combination across mice and size and power on synthetic fields (Python 3.12 with the pinned NumPy, SciPy and pandas) |
| `bound_tables.py` | `dipole_bound_ratios`, `distributed_vs_five_dipoles`, `rhat_filtered_contrast`, bound-tightness figure | Summaries computed from saved outputs only: realised rank as a fraction of the dissipation, trace-share, refined and leverage bounds; one distributed source against five dipoles per participant (bootstrap interval, Clopper–Pearson interval, exact signed-rank test with Holm adjustment); the long-chain GWTS contrast restricted to graphs with split R-hat < 1.05 |
| `revision_analyses.py` | `actuator_selection_subject`, `practical_identifiability`, `gain_normalisation`, `n2_move_span`, `long_null_clustering` | Prespecified scope analyses: actuator selection by motif, gain, leverage, weight and matched random rules; recoverable write directions against noise level; GWTS under five edge weightings; rank of the N2 move set against the constraint dimension; with `--long-chains`, a replay of the long N2 chains of `null_sensitivity.py` with the same seeds that records Onnela clustering (about two core-hours) |
| `revision_tables.py` | `table_actuator_selection`, `table_practical_partial`, `table_practical_motif`, `table_gain_normalisation`, `table_n2_move_span`, `table_long_clustering` | Participant-level summaries of the scope analyses, with paired Wilcoxon tests and Holm correction |

Figure files are written to `figures/` under descriptive names. Conceptual schematics are not generated by the analysis code.

## Statistical units

Inference is at the participant level for the connectomes and at the animal level for the speed maps. Null snapshots from one chain are dependent and are averaged within each participant before testing. The three atlases reuse the same 100 participants.

## Tests and integrity

`tests/test_identities.py` checks Foster's sum, the weighted Hodge projector, the exact single-edge (Sherman–Morrison) update, the triangle-closure ratio, the exact signed-rank p-value, the zero helicity of an analytic Darcy field, the sign of the helicity of right- and left-handed Beltrami fields, the dissipation bound and the dipole locality and subadditivity statements.

## Scope and interpretation

The connectome analyses treat HCP tractography graphs as weighted network topologies; their edges are not hydraulic channels. The five MR-AIV maps are model-inferred scalar speeds, and the front-tracking vectors used by `helicity.py` are initial estimates of that reconstruction rather than independent velocimetry. The two archives are unpaired, so no output of this package measures neural–fluid coupling or a biological computation.

## License

MIT; see `LICENSE`.
