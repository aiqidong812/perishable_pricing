# OPE validation module

This directory implements the Issue #2 audit without changing the A/B/C
generators.

| File | Purpose |
|---|---|
| `audit_simulator.py` | Phase 1: accounting, inventory, expiry, action feasibility, propensity reconstruction, field audit. |
| `replay.py` | Phase 2: independent policy replay with common random numbers, 200 seeds, policy value and paired differences. |
| `validate_replay.py` | Mechanical replay checks for one seed (profit, inventory, transition, expiry). |
| `ope.py` | Phase 3: SKU-day IPS/SNIPS/DR, naive DM, kernel DM, date-cluster bootstrap, support diagnostics. |
| `make_figures.py` | Three result figures; reads the frozen CSVs and JSON only. |

Run from the repository root:

```bash
python -m src3.ope_validation.audit_simulator
python -m src3.ope_validation.replay
python -m src3.ope_validation.validate_replay
python -m src3.ope_validation.ope
python -m src3.ope_validation.make_figures
```

`replay.py` uses `OPE_SEEDS` (default 200). The results in this repository were
produced with 200 seeds and 500 date-cluster bootstrap replicates.

Boundaries:

- The behavior policy uses the simulator's `daily_shock`; it is the logging
  mechanism, not a deployable policy.
- `demand_forecast` is an expanding mean of censored `units_sold`, not an
  uncensored demand forecast.
- `DM` and `KernelDM` are row-level plug-ins at logged states, not sequential
  OPE; they are reported as naive baselines.
- C is not in the repository; no independent C replication is claimed.
