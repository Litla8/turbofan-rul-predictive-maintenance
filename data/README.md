# Data: NASA C-MAPSS Turbofan Engine Degradation Simulation

## Source
- **Dataset:** C-MAPSS (Commercial Modular Aero-Propulsion System Simulation), "Turbofan Engine Degradation Simulation Data Set"
- **Publisher:** NASA Ames Prognostics Center of Excellence (PCoE)
- **Where to get it:** NASA Open Data portal (https://data.nasa.gov/, search "C-MAPSS" or "turbofan"); also the NASA PCoE data repository.
- **Reference:** A. Saxena, K. Goebel, D. Simon, N. Eklund, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation", PHM08, Denver CO, 2008.
- **Terms:** NASA public data. Cite the reference above. Raw files are **not committed** to Git (see `.gitignore`); place them in `data/raw/CMaps/`.

## Expected layout
```
data/raw/CMaps/
  train_FD001.txt ... train_FD004.txt   # run-to-failure trajectories
  test_FD001.txt  ... test_FD004.txt    # trajectories cut off before failure
  RUL_FD001.txt   ... RUL_FD004.txt     # true RUL at the last test cycle, one row per test engine
  readme.txt, Damage Propagation Modeling.pdf
```

## Subsets
| Subset | Train engines | Test engines | Operating conditions | Fault modes |
|---|---|---|---|---|
| FD001 | 100 | 100 | 1 (sea level) | 1 (HPC degradation) |
| FD002 | 260 | 259 | 6 | 1 (HPC degradation) |
| FD003 | 100 | 100 | 1 (sea level) | 2 (HPC + fan degradation) |
| FD004 | 249 | 248 | 6 | 2 (HPC + fan degradation) |

## Data dictionary
Files are space-separated, no header, 26 columns. Each row is one engine at one operating cycle.

| # | Column | Description | Unit |
|---|---|---|---|
| 1 | `unit` | Engine ID (unique within a file) | – |
| 2 | `cycle` | Operating cycle number, starts at 1 | cycles |
| 3 | `setting_1` | Operational setting 1 (altitude-related) | – |
| 4 | `setting_2` | Operational setting 2 (Mach-related) | – |
| 5 | `setting_3` | Operational setting 3 (throttle resolver angle) | – |
| 6 | `s1` | T2, total temperature at fan inlet | °R |
| 7 | `s2` | T24, total temperature at LPC outlet | °R |
| 8 | `s3` | T30, total temperature at HPC outlet | °R |
| 9 | `s4` | T50, total temperature at LPT outlet | °R |
| 10 | `s5` | P2, pressure at fan inlet | psia |
| 11 | `s6` | P15, total pressure in bypass duct | psia |
| 12 | `s7` | P30, total pressure at HPC outlet | psia |
| 13 | `s8` | Nf, physical fan speed | rpm |
| 14 | `s9` | Nc, physical core speed | rpm |
| 15 | `s10` | epr, engine pressure ratio (P50/P2) | – |
| 16 | `s11` | Ps30, static pressure at HPC outlet | psia |
| 17 | `s12` | phi, ratio of fuel flow to Ps30 | pps/psi |
| 18 | `s13` | NRf, corrected fan speed | rpm |
| 19 | `s14` | NRc, corrected core speed | rpm |
| 20 | `s15` | BPR, bypass ratio | – |
| 21 | `s16` | farB, burner fuel-air ratio | – |
| 22 | `s17` | htBleed, bleed enthalpy | – |
| 23 | `s18` | Nf_dmd, demanded fan speed | rpm |
| 24 | `s19` | PCNfR_dmd, demanded corrected fan speed | rpm |
| 25 | `s20` | W31, HPT coolant bleed | lbm/s |
| 26 | `s21` | W32, LPT coolant bleed | lbm/s |

Sensor names follow the PHM08 paper (Saxena et al., Table 2). The NASA readme only
numbers the columns; the physical names are documented in the paper.

## Derived target
- **Train:** `RUL = max(cycle for that unit) − cycle` (the engine fails after its last cycle).
- **Test:** `RUL = RUL_FDxxx[unit] + (max test cycle for that unit − cycle)`.
  Official evaluation uses only the **last** cycle of each test engine.

## Notes from ingestion
- Raw rows end with trailing spaces, which produce two empty columns that the loader drops.
- NASA's `readme.txt` lists FD004 as 248 train / 249 test engines. The files actually hold **249 train / 248 test** (and `RUL_FD004.txt` has 248 rows); the table above uses the verified counts.
- `x.txt` in the raw folder is not part of the official NASA release and is ignored by the pipeline.
