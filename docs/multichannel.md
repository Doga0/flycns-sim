# v0.9.1–v0.9.2 multi-channel closed loop

This guide describes the legacy paired-channel profiles. v0.10.1 also supports
independent motor-only, sensory-only and bidirectional endpoints; see
[six-leg-interface.md](six-leg-interface.md). The paired profiles below retain
their original requirements and results.

The new entry point accepts any number of **reviewed, active joint channels** on
one full MaleCNS graph, one persistent Brian2 network and one compiled MuJoCo
body. Each joint channel has an explicit motor mapping and one or more sensory
channels from its sensory mapping. No body ID, actuator or physiology is
inferred. RF in the example configuration is disabled until its mapping is
reviewed. This stage does not validate a bilateral biological pathway.

```powershell
uv run --frozen python -m malecns_sim.bridge.closed_loop.multi_runner `
    --config configs/closed_loop/multichannel_lf_v1.yaml `
    --output outputs/closed_loop/<new-run-name>
uv run --frozen pytest tests/bridge/test_multichannel.py tests/bridge/test_closed_loop.py -q
```

The runner refuses existing outputs. `ChannelRegistry` sorts channel IDs and
rejects duplicate sensory nodes, motor nodes, source names, joints and
actuators. Every active mapping must carry matching graph and I/O catalogue
hashes. A disabled channel has no mapping paths. Unknown channel clamps fail
before the run. All sensory channels read the same pre-step body snapshot;
their events enter the one neural backend. Physics then advances under the
previous motor target. Every 10 ms, all decoded commands are applied at the
same boundary, with no physics step between commands. `sensory_clamped_channels`
and `motor_clamped_channels` are lists of channel IDs; the global modes remain
`feedback_on`, `feedback_off`, `sensory_clamp`, and `motor_clamp`.

The new `run/` output contains a shared timeline plus `channel_timeline`,
body states, sensory activity/events, neural spikes, motor activity/commands,
provenance and a report. The report separates per-channel counts from global
counts. Wall time, phase times, sampled peak process RSS and real-time factor
are **performance measurements**, not deterministic simulation results.
`recording` phase time covers per-tick timeline creation. `wall_seconds`
measures scheduler execution only; v0.9.3 adds a separate
`serialization_seconds` for writing tables/provenance. Graph/model/network
construction and replay compression are outside scheduler wall time; Brian2
setup performed inside the first advance is included. These figures are
machine dependent.

## Validation on 2026-11-28

- A six-cell synthetic Brian2 graph had two sensory inputs and cross-channel
  edges. Both opposite motor channels activated; channel order and repeated
  seed produced identical events, spikes and commands. Motor and sensory clamps
  withheld only their selected channel. No event was lost or duplicated.
- The new single-LF configuration ran 20 ms on the real 166,700-neuron graph
  (`outputs/closed_loop/multichannel_lf_regression_2026-11-28/`). It produced
  eight sensory events and zero mapped-motor spikes, as expected for this short
  no-load condition. The old LF runner was run with the same seed, duration and
  initial offset (`outputs/closed_loop/lf_tibia_legacy_regression_2026-11-28/`).
  Body states, sensory activity/events, recorded neural spikes, motor activity
  and motor commands matched exactly in row values and types.
- The first multi-run smoke reported 20 ms simulated in 21.85 s wall time,
  real-time factor 0.000915, and sampled peak process RSS 1.75 GB. These are
  architecture measurements on this Windows host, not a speed target.
- The final 20 ms LF run on Windows and Docker matched sensory events,
  recorded neural spikes and motor commands exactly. Continuous body-state
  values differed by at most `4.09e-14` rad/units in the compared tables.
  The final Windows run took 7.43 s (warm cache), compared with 5.16 s in
  Docker; sampled process RSS was about 1.79 GB and 2.08 GB respectively.
  All five focused multi-channel tests passed on both platforms, including
  empty-event recording under feedback-off.

The 20 N·m four-condition v0.8.1 benchmark and its runner are untouched. The
new LF profile is a no-load architecture probe, not a reproduction of the
five-seed physical-effect experiment. v0.9.3 requires an explicit RF motor
and sensory mapping before any bilateral MaleCNS result can be claimed.
