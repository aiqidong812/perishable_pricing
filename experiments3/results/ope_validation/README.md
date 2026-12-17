# OPE validation results

All tables are frozen outputs of `src3/ope_validation/`. No file in this
directory is an input to the A/B/C simulators.

| File | Content |
|---|---|
| `phase1_audit.json` | Simulator accounting, inventory, expiry, propensity and field audit. |
| `phase2_policy_values_b_conditional.csv` | 200-seed policy values with 95% CI, B-conditional. |
| `phase2_policy_values_dgp.csv` | Same policies under full DGP resampling. |
| `phase2_seed_values_*.csv` | Per-seed policy values and operating metrics. |
| `phase2_diagnostics.json` | Paired differences, CRN checks, B coverage. |
| `phase2_replay_checks.json` | Mechanical replay identities for one seed. |
| `ope_estimates.csv` | True values and IPS/SNIPS/DM/KernelDM/DR estimates. |
| `ope_bootstrap.csv` | Date-cluster bootstrap bias, RMSE, CI, coverage. |
| `ope_episode_values.csv` | Episode-level weights and estimator contributions. |
| `ope_diagnostics.json` | ESS, support, ranking, true values. |
| `ope_config.json` | Frozen evaluation configuration. |
| `figure_metrics.csv` | Exact numbers plotted in the figures. |
| `fig_policy_values.png` | Simulator truth with 95% CI. |
| `fig_ope_estimates.png` | OPE estimates vs truth, log scale. |
| `fig_support.png` | ESS fraction and action overlap. |
| `figure_geometry.json` | Layout/geometry check report. |

Key negative result: target-policy ESS is 1.49–11.48 out of 480 episodes;
the OPE estimates do not recover the simulator ranking. See
`reports3/ope_feasibility_conclusion.md`.
