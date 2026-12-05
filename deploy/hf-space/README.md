---
title: AeroSentinel Fleet Control Room
emoji: ✈️
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 8501
pinned: false
license: mit
short_description: Turbofan RUL intervals and maintenance decisions (N-CMAPSS)
---

# AeroSentinel: Fleet Control Room

Replays 29 simulated turbofan engines (NASA N-CMAPSS test engines) flight by flight:
remaining-useful-life intervals from a conformalized quantile LightGBM, the removal decision
they trigger, residual-sensor attributions and the simulated maintenance cost of each policy.

The app reads only a precomputed bundle (`app/demo_data/`, < 10 MB). Code, method, every
number and its limitations: https://github.com/voidutk/aerosentinel

Simulated data and illustrative costs; not for operational use.
