# 01 · Problem Brief: Turbofan Engine Remaining Useful Life (RUL)

## 1. The decision
A maintenance planning team looks after a fleet of turbofan engines. Every operating
cycle (one flight), each engine reports operating settings and sensor readings.
The team must decide **which engines to inspect or service next, and when**.

The model is **advisory**: it ranks engines and suggests an inspection window.
A human planner makes the final call. It does not ground aircraft automatically.

## 2. Users
| User | What they need |
|---|---|
| Maintenance planner | A ranked queue of engines with a predicted RUL and a risk tier |
| Reliability engineer | Sensor trends and the features driving each prediction |
| Operations manager | Fleet-level risk summary and the cost trade-off of the policy |

## 3. Prediction targets
| Task | Definition | Unit |
|---|---|---|
| **RUL regression** (primary) | Operating cycles left before failure, after the latest observed cycle | cycles |
| Failure-risk classification | Will the engine fail within the next **30** cycles? | probability |
| Anomaly detection | Is the current sensor pattern different from healthy early-life behaviour? | anomaly score |
| Maintenance prioritisation | Convert predicted RUL into risk tiers | tier |

## 4. Operating assumptions (configurable in `configs/config.yaml`)
- **Prediction horizon:** we predict at the latest available cycle for each engine.
- **Maintenance lead time:** 15 cycles to schedule an inspection.
  An engine must be flagged at least this early to be useful.
- **Risk tiers (predicted RUL):** Critical ≤ 15 · High ≤ 30 · Medium ≤ 60 · Low > 60.

## 5. Cost of errors
Errors are **asymmetric**:
- **Over-estimating RUL** (predicting more life than is left) → missed failure,
  unplanned downtime, safety risk. *Expensive.*
- **Under-estimating RUL** → inspection too early, wasted part life. *Cheaper.*

Working assumption: a missed failure costs **10×** an unnecessary inspection.
This is a scenario assumption, not an operational figure, and we will run a
sensitivity analysis on it. This asymmetry is why we also report the NASA PHM08
asymmetric score, which penalises late predictions more than early ones.

## 6. Success criteria
We set numeric targets **only after a baseline exists**. Success means:
1. A reproducible improvement in RMSE / MAE over the baseline on **held-out engines**
   (the official test set, never used for training or tuning).
2. Acceptable error in the **low-RUL range (true RUL ≤ 30)**, where decisions matter most.
3. A maintenance policy whose trade-off (inspections vs. missed failures) is quantified.

## 7. Data
NASA C-MAPSS Turbofan Engine Degradation Simulation (Saxena et al., PHM08).
We start with **FD001** (one operating condition, one fault mode: HPC degradation)
and extend to FD002–FD004 as experiments. See `data/README.md`.

## 8. Key risks and constraints
- **Leakage:** rows from the same engine are highly correlated. We never randomly
  split rows; we split by engine, and fit all preprocessing on training engines only.
- **Simulated data:** results show method quality, not real-world savings.
- **Label definition:** training RUL is derived from run-to-failure trajectories; the
  choice of an RUL cap changes the metric and must be justified and reported.
