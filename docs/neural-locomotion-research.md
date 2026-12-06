# v0.11.1 neural locomotion research

This is a **neural-only** investigation. Reference walking in v0.10.4 is driven by
FlyGym's external CPG; none of the runs here command MuJoCo or demonstrate walking.
The graph, `shiu_lif_v1.yaml`, and all existing bridge profiles are unchanged.

## Published source and limits

- Pugliese et al., *Connectome simulations identify a central pattern generator
  for fly walking*, [Nature DOI](https://doi.org/10.1038/s41586-026-11195-y),
  publication metadata dated 2026-10-28. The full Nature article and its
  supplementary PDF were not available in this audit; detailed claims below
  come from the [released repository](https://github.com/smpuglie/Pugliese_2026)
  at commit `10e7661bf414ba7b4c2edf795cd36d0f878c17c0`.
- The repository supplies MANC/FANC model tables, notebooks, JAX rate-model
  code and DNg100/DNb08 experiment configurations. Its DNg100 default uses a
  T1 MANC network, 2 s simulated time with 1 ms timestep, and model-unit input
  amplitude 250. Those amplitudes and body IDs are **not** transferable to our
  MaleCNS v1.0 Shiu LIF. The repository does not contain a MaleCNS graph.
  The checked README still describes the earlier bioRxiv preprint; repository
  contents were used as released code evidence, not as a substitute for
  uninspected Nature supplementary material.
- [Zenodo concept record 22260923](https://doi.org/10.5281/zenodo.22260923)
  resolves to version [22260924](https://doi.org/10.5281/zenodo.22260924),
  which lists 27 experiment files. The multi-hundred-MB core-CPG results were not downloaded.
  Published JAX experiments were not reproduced in this milestone.

The checked source defaults use a 20 ms mean rate-neuron time constant,
model-unit threshold `7.5`, firing-rate cap `200`, and excitation/inhibition
multipliers `0.03`; the default experiment uses 2 s duration, nominal 1 ms
sampling and solver tolerances `rtol=2e-6`, `atol=5e-9`. Our unchanged Shiu
spiking LIF has membrane/synaptic state, refractory period, 1.8 ms delay,
0.1 ms integration and contacts×0.275 mV weights. A negative result here
cannot falsify the published rate-model result; the models and connectome
versions differ.

## Exact local identities

`neural_locomotion_audit` verifies these against `io-v1` and the built
`published-v1` graph. The profile is
[`neural_locomotion_v1.yaml`](../configs/research/neural_locomotion_v1.yaml).

| Group | MaleCNS v1.0 body IDs | Evidence |
| --- | --- | --- |
| DNg100 L / R | 10045 / 10056 | Exact local `type`, `side`, `role` |
| DNb08 L / R | 12189, 12550 / 12044, 12075 | Exact local annotations |
| DNg97 L / R | 13805 / 230783 | Exact local annotations |
| T1L E1 | 800173 | MANC 10707 via local `mancBodyid` |
| T1L E2 | 800863 | MANC 11751 via local `mancBodyid` |
| T1L I1 | 801884 | MANC 13905 via local `mancBodyid` |

The MANC mini-circuit table labels E1/E2/I1 as `IN17A001`, `IN15A001`,
`IN16B007`; local MaleCNS types are `IN17A001`, `INXXX466`, `IN16B036`.
The repository's *Extended Data Figure 3* notebook explicitly labels the
MaleCNS-style E2/I1 type names. The exact T1L crosswalk uses `mancBodyid`,
not a guessed type-name match. The other 15 cells with these three types are
**type-level candidates**, not individually established rhythm generators.

The audit selects 381 curated leg-class motor cells for **observation only**,
plus 18 core candidates and eight descending cells: 407 unique cells. It
finds 696 directed edges and 17,373 contacts **from selected DN/core cells
to selected cells**. This is a focused edge view, not all induced motor-to-motor
edges. The
full 25,582,938-edge graph remains intact for dynamics. The existing 49
reviewed tibia motor cells are a diagnostic subset of the 381, not new mappings.

The exact T1L trio is recurrent in the local graph: E1→E2 has 465 contacts,
E2→E1 11, E1→I1 6, E2→I1 38, I1→E1 526 and I1→E2 121. Under the unchanged
Shiu sign policy, E1/E2 are excitatory and I1 is inhibitory. These counts
establish anatomical loops; they do not establish oscillation under LIF.

## Reproduction commands

Run from the repository root, with the built graph and `io-v1` catalogue.
Each output path must be new; commands refuse overwrites.

```powershell
uv run --frozen python -m malecns_sim.analysis.neural_locomotion_audit `
  --output outputs/analysis/my_neural_locomotion_audit

uv run --frozen python -m malecns_sim.analysis.neural_locomotion_experiment `
  --audit outputs/analysis/my_neural_locomotion_audit `
  --condition DNg100_L --seed 42 `
  --output outputs/analysis/my_dng100_left_seed42

uv run --frozen python -m malecns_sim.analysis.neural_locomotion_rhythm `
  outputs/analysis/my_dng100_left_seed42 `
  --audit outputs/analysis/my_neural_locomotion_audit `
  --output outputs/analysis/my_dng100_left_rhythm
```

Conditions: `no_input`, `DNg100_L`, `DNg100_R`, `DNg100_bilateral`,
`DNb08_bilateral`, `DNg97_bilateral`. The default protocol is 2 s with
100–1900 ms drive. The input is stationary Poisson with nominal 100 Hz and
68.75 mV **external** gain, inherited as an engineering drive from the neural
reference profile; it is not a physiological conversion of the published
rate-model input. The Poisson realization is irregular, with no imposed gait
period. CLI timing/rate overrides are recorded in each experiment report.
`DNg97_bilateral` matches DNg100 on bilateral cell count and stimulus
schedule, providing a parameter-matched descending comparison; DNg97 itself
is a walking candidate, so it is **not** an unrelated biological control.

Saved outputs: selective `observed_spikes.parquet` with exact body/node IDs,
10 ms `population_activity.parquet`, and provenance. The backend also reports
the full-CNS total spike count. Rhythm analysis writes population metrics,
2–40 Hz power spectra, autocorrelation curves, and same-subclass left/right
and reviewed tibia flexor/extensor phase estimates only when both populations
pass the candidate gate. The gate is an **engineering
diagnostic** (20+ spikes, four cycles, 999 permutations, p≤0.05, Benjamini–Hochberg
q≤0.05 across tested populations, and period ACF≥0.2),
not proof of a biological CPG. When activity is insufficient, frequency and
phase claims are withheld. No unreviewed flexor/extensor pairing is inferred.

## Findings and remaining work

Windows full-CNS, 2 s conditions (100–1900 ms, 100 Hz stationary Poisson
where applicable):

| Condition / seed | CNS spikes | Leg-motor spikes | Reviewed tibia spikes | Corrected rhythm populations |
| --- | ---: | ---: | ---: | --- |
| No input / 42 | 0 | 0 | 0 | none |
| DNg100 L / 42 | 1,539,573 | 2,671 | 461 | one right-middle-leg subgroup candidate |
| DNg100 R / 42 | 157,559 | 1,493 | 189 | none |
| DNg100 bilateral / 42 | 1,556,835 | 2,745 | 504 | none |
| DNb08 bilateral / 42 | 130,663 | 1,016 | 123 | none |
| DNg97 bilateral / 42 | 1,430,018 | 2,564 | 375 | none |
| DNg100 L / 43 | 1,544,001 | 2,709 | 467 | none |
| DNg100 L / 44 | 1,532,335 | 2,572 | 453 | none |

The audit and 300 ms DNg100-L smoke pilot completed on Windows (seed 42,
50–250 ms drive): 12 source-cell spikes, 91,675 full-CNS spikes, 259 observed
leg-motor spikes, 37 in the reviewed 49-cell tibia subset. No population met
the rhythm-candidate gate in that short pilot. The 2 s no-input control
produced zero CNS spikes. The 2 s DNg100-L seed-42 run produced 1,539,573
full-CNS spikes, 2,671 leg-motor spikes and 461 mapped-tibia spikes. One
middle-leg right subgroup had a 15.56 Hz **candidate** (permutation p=0.003,
corrected q=0.048 over 16 tested populations, including reviewed antagonist
groups; period ACF=0.237) under the 999-permutation policy.
The whole leg-motor population, the 49 mapped tibia cells and the T1L core
candidate groups did not pass. This one subgroup result failed replication
across the two additional seeds. These runs establish propagation;
they do **not** establish a locomotor CPG or coordinated gait.

In the corresponding 2 s seed-42 DNg100-R and bilateral runs, full-CNS
spikes were 157,559 and 1,556,835; observed leg-motor spikes were 1,493 and
2,745. Neither run produced a population passing the corrected rhythm gate.
The large left/right response difference is observed but not yet explained.
The 2 s seed-42 DNb08-bilateral and DNg97-bilateral comparisons produced
130,663 / 1,430,018 full-CNS spikes and 1,016 / 2,564 leg-motor spikes;
neither had a population passing the corrected rhythm gate.
No same-subclass left/right pair qualified together, so inter-leg phase is
recorded as `not_estimated`; the data do not support a coordination claim.
The identically timed DNg100-L seed-43/44 runs produced 2,709/2,572
leg-motor spikes and **no** corrected rhythm candidate. The seed-42
15.56 Hz subgroup hit did not replicate in either additional seed. In
seed 43 the same subgroup peaked at 10.56 Hz, p=0.282 and period ACF=-0.016.
Thus the tested Shiu-LIF protocol produced descending-driven motor activity,
but **no seed-robust motor rhythm** in these three runs. This is a negative
result for the tested configuration, not a conclusion about fly physiology.

The 2 s DNg100 conditions and additional seeds are complete; Docker parity
is verified for the 300 ms DNg100-L seed-42 pilot: all 294 observed spike
times/node/body IDs, population activity, five count fields, provenance and
29-population rhythm/PSD/autocorrelation/phase tables matched Windows exactly.
This short parity run does not establish platform parity for the 2 s rhythm
candidate. Causal silencing was not run because no seed-robust rhythm emerged.
Windows full regression passed 177 tests (20 existing Brian2 warnings);
the three new focused tests passed in both Windows and Docker.
An apparent frequency peak under tonic drive must be compared with no-input and seed
controls. If Shiu LIF does not yield qualified rhythmic motor activity, retain
that negative result and compare model assumptions with the released rate
model in a separate experiment. Do not retune the frozen LIF or bridge to
manufacture a rhythm.
An unrelated descending-neuron control would require a separately reviewed
functional identity; none is claimed by the present profile.

## Follow-up if rhythm remains unreplicated

First reproduce the upstream rate-model experiment **in the upstream
environment**, pinned to the checked commit: run its
`configs/experiment/DNg100_Stim.yaml` with the supplied MANC T1 table and
compare E1/E2/I1 rate traces and motor-population spectra against the
corresponding Zenodo file. Keep the source's model-unit drive and solver
tolerances there. Record the upstream commit, data checksum, numerical
environment and any deviation before adapting the model. Only then consider
a separate `pugliese-rate-experimental-v1` profile and MaleCNS v1.0
crosswalk; do not change `shiu-lif-v1` or reinterpret rate-model amplitude
as a LIF spike rate. The large Zenodo archive and source JAX environment
have not been installed or run in this milestone.

The locomotion FlyGym body has six adhesion actuators and different tuning and
joint ordering from the CNS bridge body. No CNS commands should be applied to
it before a versioned body/mapping compatibility audit.
