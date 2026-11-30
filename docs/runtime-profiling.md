# Runtime profiling — v0.9.4

Measure the unchanged NumPy Brian2 reference engine before choosing optimizations.
The failed RF functional target in [bilateral.md](bilateral.md) is preserved; this
work does not change neurons, graph, signs, weights, clocks, mappings or encoders.

## Protocol

Run from the repository root after the graph, catalogue and bridge artifacts exist.
Use a new output directory every time. `configs/profiling/runtime_v1.yaml` permits
20, 100, 500, 1000 and 5000 ms; select trials after reviewing shorter measurements.
Trials execute sequentially on otherwise idle hardware. Record host and thread
settings. Docker and native Windows share hardware and are not independent machines.

```powershell
uv run --frozen python -m malecns_sim.bridge.closed_loop.runtime_benchmark `
    --workload no_input --duration-ms 20 --repeat 2 `
    --output outputs/runtime/my_windows_20_on

uv run --frozen python -m malecns_sim.bridge.closed_loop.runtime_benchmark `
    --workload no_input --duration-ms 20 --repeat 2 --detail off `
    --output outputs/runtime/my_windows_20_off
```

Each repeat constructs a fresh network. First trial means **fresh process, OS cache
uncontrolled**; later trials mean **same-process repeat**, not reuse of neural state.
No caches are flushed. Validation reads/checks the graph before construction, warming
file pages itself. A genuinely cold OS-cache baseline has not been measured.

Increase no-input duration with the same 1 ms call window. A separate diagnostic
compares one bulk call against repeated calls at unchanged neural `dt=0.1 ms`:

```powershell
uv run --frozen python -m malecns_sim.bridge.closed_loop.runtime_benchmark `
    --workload no_input --duration-ms 1000 --advance-ms 1000 `
    --output outputs/runtime/my_no_input_bulk
```

Bulk calls are allowed only for no-input experiments. They cannot batch unknown
future sensory inputs. Closed-loop workloads keep their reviewed 1000 ms duration,
loads, safety limits, recording policy and 1 ms scheduler windows:

```powershell
uv run --frozen python -m malecns_sim.bridge.closed_loop.runtime_benchmark `
    --workload lf --duration-ms 1000 --output outputs/runtime/my_lf
uv run --frozen python -m malecns_sim.bridge.closed_loop.runtime_benchmark `
    --workload bilateral --duration-ms 1000 --output outputs/runtime/my_bilateral

docker compose build
docker compose run --rm sim python -m malecns_sim.bridge.closed_loop.runtime_benchmark `
    --workload no_input --duration-ms 20 --repeat 2 `
    --output outputs/runtime/my_docker_20
```

LF and bilateral workloads have their original, different recording policies; retain
them for scientific regression and disclose the difference when comparing timings.
`--detail off` keeps coarse phase timers and RSS sampling but disables detailed
wrappers, cProfile and Brian2 runner profiling. Thus it measures detailed observation
overhead, not an entirely uninstrumented process. Compare scientific tables against
the earlier uninstrumented runs as well.

## Recorded measurements

Each `trial_XX/run` contains the normal scientific results plus:

- `runtime_profile.json`: inclusive phases, per-window Brian2 wall times, accumulated
  runner timings by object class, sampled Python function times and sampled peak RSS.
- `python_profile.pstats`: construction and the first three `Network.run` windows.
  Override `--python-windows N` for an explicit diagnostic. Do not extrapolate these
  sampled Python cumulative times to the entire execution.
- `final_neural_state.npz`: final `v` and `g` arrays only, for determinism checks.

`benchmark.json` records the protocol, config/source/lock hashes, library versions,
cache labels and trial wall time. Trial wall time excludes interpreter startup/imports,
between-trial garbage collection and benchmark-manifest bookkeeping. The separate
`*_process_times_20261130.json` files include whole-worker/container launch time for
the measured series; their residual is not pure import time. The scientific provenance of
physical runs remains unchanged. Detailed observation files are hashed in their report.

Separate graph loading, full validation, materialization, network construction and
input construction. First `Network.run` includes code generation and `before_run`;
subsequent calls also invoke `before_run`. The backend uses `NumpyCodeObject`:
Python/NumPy code generation is not a newly compiled C++ simulation kernel.

`StateUpdater` measures integration; `SynapticPathway` measures recurrent/input pathway
execution; `SpikeMonitor`, selected monitoring and finite guards have separate categories.
Physics includes its guards; nested guard reads are reported separately. Existing
scheduler recording timings cover timeline assembly; list recording inside other
phases remains inclusive. Body construction includes MuJoCo composition/compilation. Snapshot copy,
replay compression and scientific serialization are distinct phases. Scheduler residual
includes Python orchestration and observation overhead. **Never sum nested timing levels.**

Execution RTF is simulated seconds / execution wall seconds; total RTF includes measured
initialization and writing. Neural steps/s counts `duration/dt`, not neurons × steps.
Synaptic throughput counts **queued recurrent edge dispatches** from emitted spike counts
times outgoing degree, including zero-weight edges and delayed events still pending at
the end. Delivered events, contacts and nonzero voltage updates are not equated with this
quantity; delivered event count is unavailable. RSS is sampled every 20 ms, so the maximum
is a lower bound on peak resident memory, not an exact process high-water mark.
It covers the instrumented trial including final-state/event-count diagnostics;
it is not an isolated neural-array memory measurement.

## Comparisons

```powershell
uv run --frozen python -m malecns_sim.bridge.closed_loop.runtime_report `
    outputs/runtime/my_windows_20_on outputs/runtime/my_windows_20_off `
    --output outputs/runtime/my_summary.json
uv run --frozen python -m malecns_sim.bridge.closed_loop.runtime_report `
    --compare outputs/runtime/my_windows_20_on/trial_00/run `
              outputs/runtime/my_windows_20_off/trial_00/run `
    --output outputs/runtime/my_final_state_comparison.json
```

Use `multi_compare` for exact sensory events, motor activity and commands plus bounded
physical trajectories in matching physical workloads. State comparison defaults to
exact numeric equality; cross-OS tolerance must be explicitly recorded. A speed result
never implies biological accuracy, locomotion or direct RF motor control.

## Results and optimization decisions

Pilot runs under `outputs/runtime/no_input_*_20261130` used full-window Python tracing
and overlapped setup/tests. They are retained diagnostics, not controlled baseline
or a cold-cache claim. No runtime optimization is part of this milestone.

The sequential native series uses `outputs/runtime/baseline_windows_*_20261130`;
external process totals are in `baseline_windows_stage1_process_times_20261130.json`.
Native Python is 3.12.14, Windows 11, 14 physical/20 logical CPUs, 31.69 GiB RAM,
with OMP/MKL/OpenBLAS thread environment variables unset. First/repeat results:

| Workload | Duration | Detail | Execution first / repeat (s) | Total first / repeat (s) |
| --- | ---: | --- | ---: | ---: |
| No input, 1 ms calls | 20 ms | on | 15.223 / 13.620 | 36.081 / 35.086 |
| No input, 1 ms calls | 20 ms | off | 13.773 / 13.238 | 35.652 / 33.334 |
| No input, 1 ms calls | 100 ms | on | 65.009 / 62.956 | 87.712 / 84.231 |

The warm 20 ms execution ratio is 1.029 (on/off); this single pair is an observed
ratio, not a statistically established profiler overhead. Graph validation alone
took 17.62 s in the first detailed 20 ms trial. At 100 ms, `StateUpdater` runners
accounted for 10.05 s of 65.01 s execution. The remaining time is not automatically
all Python scheduler work: Brian2's repeated `before_run` also occurs outside runner
timings.

The matched 100 ms detail-off diagnostic took 65.145 s with 100 one-ms calls versus
12.280 s with one 100-ms call (5.31× execution-time difference). This supports a
substantial repeated-call preparation cost; it is not a production optimization.
Future physical sensory states cannot be supplied in advance for a bulk call.
The 1000 ms bulk no-input diagnostic took 155.493 s execution, 179.404 s total,
with execution RTF 0.006431 and sampled peak RSS 1.889 GiB.

The initial 500 ms bulk measurement overlapped a short config verification process;
retain it but use the explicitly named `...500_confirm_20261130` repeat as the clean
trial. The repeat was slower, illustrating variability rather than a chosen fast
result. CPU affinity/frequency and external desktop activity were not explicitly
controlled. These are workload baselines, not calibrated hardware microbenchmarks.

**Selected scope:** 20/100 ms repeated-call trials, 100/500/1000 ms no-input bulk
diagnostics, and unchanged 1000 ms LF/bilateral physical workloads. The protocol
supports 5000 ms, but that duration is deferred after reviewing the substantial
1000 ms cost; no 5000 ms result or linear long-run speed projection is claimed.
The Cartesian product of workload × duration × platform was not run.

The 500 ms confirmation measured 78.910 s execution / 105.617 s total (RTF
0.006336), compared with the retained overlapping trial's 68.037 / 91.188 s.
Both have identical scientific results. Do not select the faster one as the baseline.

### Linux and physical workloads (2026-11-30)

Docker used Python 3.12.11 on WSL2 Linux 6.6.87.2, 20 visible logical CPUs,
10 reported physical cores and 15.46 GiB visible RAM on the same host. This differs
from native Windows resource reporting. Source was mounted read-only at `/app/src`
with `PYTHONPATH=/app/src`; run metadata authenticates the exact files. CPU placement,
frequency and OS cache were not pinned. Local platform timings are not universal rankings.

| Workload | Duration | Detail | Execution first / repeat (s) | Total first / repeat (s) |
| --- | ---: | --- | ---: | ---: |
| No input, 1 ms calls | 20 ms | on | 6.299 / 5.894 | 40.671 / 31.436 |
| No input, 1 ms calls | 20 ms | off | 5.836 / 5.952 | 26.355 / 29.429 |
| No input, one bulk call | 100 ms | off | 3.835 / — | 28.718 / — |

| Full-CNS 1000 ms workload | LF | Bilateral |
| --- | ---: | ---: |
| Initialization, before execution (s) | 28.209 | 27.155 |
| Execution (s) | 263.974 | 231.982 |
| Total trial (s) | 293.299 | 260.327 |
| Execution RTF | 0.003788 | 0.004311 |
| First Brian2 call (s; inside execution) | 0.998 | 1.201 |
| Later untraced windows, mean ms/window | 256.824 | 225.023 |
| Sampled peak process RSS (GiB) | 2.445 | 2.477 |
| Neural steps / wall second | 37.883 | 43.107 |
| Queued recurrent edge dispatches | 204,482 | 316,279 |
| Queued dispatches / wall second | 774.630 | 1363.377 |
| All-neuron spike count | 1460 | 2307 |

Do not infer negative channel overhead because this bilateral trial was faster:
workloads have different activity, load and replay policies, and only one physical
timing replicate each. Both use one CNS; this is not an isolated scaling experiment.

Selected **nested** components, in seconds (do not add these rows):

| Component | LF | Bilateral |
| --- | ---: | ---: |
| Graph loading | 0.168 | 0.160 |
| Graph structural/checksum validation | 21.224 | 21.166 |
| Network construction | 3.419 | 2.303 |
| Neural advance, inclusive | 258.770 | 227.145 |
| StateUpdater integration runners | 26.855 | 22.555 |
| SynapticPathway runners, recurrent + input | 0.392 | 0.329 |
| SpikeMonitor + selected monitoring | 1.179 | 0.908 |
| Finite-state guard runner | 1.954 | 1.672 |
| Event injection API | 0.010 | 0.010 |
| Sensory encoder | 0.501 | 0.712 |
| Motor decoder | 0.020 | 0.019 |
| Physics including guards | 4.075 | 3.541 |
| Scheduler residual, including observation | 0.439 | 0.411 |
| Scientific serialization | 0.436 | 0.428 |
| Replay snapshot copies | disabled | 0.00077 |
| Replay compression | disabled | 0.03260 |

Machine-kernel compilation is **not applicable** to this NumPy execution path.
Python code generation and repeated preparation are visible in the first-call and
sampled `compile` / `create_code_objects` / `before_run` function records; they
are not an exclusive, additive compilation total. Raw Python profiles are retained.

### Integrity and next optimization experiments

`outputs/runtime/baseline_summary_20261130.json` contains **17 selected trials**;
`baseline_parity_20261130.json` passed all eleven comparison groups. Same-platform
detail-on/off, repeat and call-window tests have exactly equal final `v/g` arrays
and sparse spikes. Native/Linux no-input comparisons also had zero numeric `v/g`
difference (the recorded allowed tolerance is `1e-12` V). LF matches the preserved
Windows feedback-on run; bilateral matches both preserved Windows and Linux runs
under the existing discrete/continuous validator. All eight scientific bilateral
tables are exactly equal to the old Linux run, including the all-neuron per-window
spike counts. Both physical trials completed with zero MuJoCo warnings and clock
drift at most `9.4474e-11 ms`.

The bilateral run still has LF 1216 sensory events / 3 mapped motor spikes / 51
nonneutral commands, RF 732 / **0** / **0**. It does not establish direct RF control.
The failed RF outcome and the earlier clamp/effect analysis remain in place.

`baseline_sources_20261130.zip` archives sources/configs/lock and both observer
source variants, authenticated against per-run hashes. Its checksum is recorded in
`baseline_sources_20261130.json`. Scientific sources remain based on `5e12cf2`;
the uncommitted observation/report code is preserved for reproducibility.

Recommendations, **not implemented optimizations**:

1. Investigate avoiding repeated Brian2 preparation of unchanged code objects and
   synaptic queues while retaining persistent state, 1 ms causal inputs and delays.
   The matched 100 ms diagnostic and sampled `before_run` costs support this target.
   Time outside Brian2 runner measurements includes library lifecycle/observation;
   do not label all of it as scheduler overhead.
2. Profile structural validation versus checksum work and consider safe reuse of an
   already validated immutable graph within a process. Loading itself is small;
   full validation is a material startup cost. Preserve integrity checks/provenance.
3. Rerun the same protocol after a separately reviewed change. Current encoding,
   decoding, monitoring, recording and physics are small relative to neural advance.
   These measurements do not justify a new engine/GPU implementation or changed dt.

RF pathway and subtype physiology research remain independent. Next main feature:
v0.10.1 independent I/O channels and the six-leg motor interface, with controlled
replay reported separately from genuine CNS-driven activity.

## Verification

On 2026-11-30, native Windows:

```powershell
.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider -o log_cli=false
```

**155 passed, 0 failed, 0 skipped**, 20 upstream Brian2/Pyparsing warnings,
238.30 s. The new tests cover active neural/physical parity, wrapper restoration,
identity/hash validation and completed-time RTF after an aborted interval.

The current source/test Linux check:

```powershell
docker compose run --rm --volume "${PWD}/src:/app/src:ro" `
    --volume "${PWD}/tests:/app/tests:ro" --env PYTHONPATH=/app/src sim `
    pytest tests/neural/test_runtime_profile.py `
    tests/bridge/test_multichannel.py::test_observation_preserves_closed_loop_routing_and_physics `
    -q -p no:cacheprovider
```

**5 passed**, 18 upstream warnings, 23.65 s. Changed Python files pass
`ruff check` and `ruff format --check`. Repository-wide lint remains at the
pre-existing `I001` in `src/malecns_sim/cns/graph/query.py`; the format check
still flags `docs/io-catalogue.md`, `docs/neural-reference.md`,
`src/malecns_sim/bridge/sensory/validate.py` and `src/malecns_sim/cns/graph/query.py`.
Those unrelated files were preserved. `git diff --check` passes.

The final standard image also built successfully and passed the same five tests
without source/test overrides (**5 passed**, 18 warnings, 16.12 s):

```powershell
docker compose build
docker compose run --rm sim pytest tests/neural/test_runtime_profile.py `
    tests/bridge/test_multichannel.py::test_observation_preserves_closed_loop_routing_and_physics `
    -q -p no:cacheprovider
uv sync --locked --offline
```

The locked native sync succeeded and reinstalled only the editable project;
no dependency versions changed.
