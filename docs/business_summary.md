# Business Summary: Predictive Maintenance for Turbofan Engines

**Problem.** Unplanned engine failures cause downtime, safety risk and expensive emergency repairs. Fixed-interval maintenance avoids failures, but replaces parts with plenty of life left.

**What we built.** A system that reads engine sensor data every flight cycle, estimates each engine's **remaining useful life**, flags abnormal behaviour, and produces a **ranked maintenance queue** with a recommended inspection window. Planners use it through a web dashboard; other systems can use the scoring API.

**Results (NASA turbofan simulation, 100 held-out engines).**
- Typical error of the life estimate: **about 12 cycles overall** and **about 3.5 cycles for engines close to failure**, where decisions matter. A simple baseline is off by 18 and 16 cycles respectively.
- Scheduling maintenance when predicted life drops to 30 cycles: **no missed failures** in a 100-engine simulation, with about 12 cycles of unused life per engine.
- Against the best fixed-age schedule, that's roughly **38% lower maintenance cost** under our stated assumptions (a missed failure costs 10× a planned intervention). It also uses about **85% less discarded life** (12 vs 79 cycles per engine).
- Risk tiers are stable: engines move through Low → Medium → High → Critical without flip-flopping.

**How to read these numbers.** The data is a NASA simulation and the costs are assumptions, so these figures show what the method can do, **not** realised savings. A pilot on real fleet data, with the monitoring plan in place, is the next step before any operational use.

**Recommendation.** Run a shadow pilot. Score the real fleet alongside the current maintenance schedule for 3 to 6 months, compare recommendations with actual findings, then decide on adoption.
