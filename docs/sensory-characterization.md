# v0.8.2 sensory interface characterization

Run from the repository root after the v0.4 I/O catalogue and v0.7.x pathway
audit/subset sweep exist:

```powershell
uv run --frozen python -m malecns_sim.analysis.sensory_annotation_audit --output outputs/analysis/<new-name>
```

The command refuses an existing output directory. It reads the 23 explicit
body IDs in `configs/bridge/sensory_lf_tibia_v1.yaml`, the I/O catalogue, the
saved pathway tables and saved subset sweeps. It does **not** run a new CNS or
MuJoCo simulation. The output contains `sensory_catalogue.parquet`,
`functional_responses.parquet`, `subtype_evidence.json`,
`unresolved_mappings.json`, `mapping_candidates.yaml`, `provenance.json`,
`report.json`, and `report.md`. The YAML is a research record, not an active
sensory encoder profile. `provenance.json` hashes every data file read.

## Audited result (2026-11-28)

Artifact: `outputs/analysis/sensory_characterization_v3_2026-11-28/`.

- 23/23 reviewed LF/ProLN chordotonal cells match the published I/O catalogue;
  11 distinct types, all annotated ACh.
- 12 have `mancBodyid`; all 23 have `vfbId`. FANC IDs and individually verified
  morphology matches: none in this audit.
- 11 direct mapped-motor pairs and 1,052 enumerated two-hop mapped-motor paths
  in the existing pathway artifact. The latter count describes enumerated
  paths, not a complete functional influence or a count of distinct partners.
- Of the direct pairs, SNpp51 contributes 9 and SNpp50 contributes 2;
  SNpp39 has no direct mapped-motor pair in this saved pathway table. Two-hop
  path counts are 709, 130, and 132 respectively. These are anatomical graph
  counts, not measured causal effects.
- 7 cells have a **type-level** hook/claw candidate (SNpp39/50/51). Zero have
  a confirmed cell subtype or measured sensory tuning. The other 16 remain
  unresolved at this level.
- The saved subtype sweep yields 12 mapped-motor spikes at 200 Hz and 36 at
  1000 Hz for SNpp51; SNpp39, SNpp50, and all-but-SNpp51 yielded zero mapped
  motor spikes at those two rates. These are results of the current LIF model
  under artificial drive, not biological firing measurements.

The catalogue retains released annotation columns, node/body IDs, direct
pair and two-hop counts, enumerated two-hop premotor body IDs, candidate
type labels and sources, plus null fields for unresolved cell physiology.
`encoder_eligible` is false throughout. See [literature review](sensory-literature-review.md)
and [mapping decision](sensory-subtype-mapping.md).

## Next evidence-gathering experiments

1. Compare the 12 explicit MANC-linked cells against their MaleCNS skeletons,
   entrance geometry, and major downstream partners. Review FANC matches only
   when a documented cell-level mapping is available.
2. If matching is verified, select single-cell and leave-one-out LIF tests to
   localize model effects within SNpp51. These tests still cannot measure
   natural sensory tuning.
3. Define prescribed LF tibia static-position, ramp/hold, both directions,
   velocity sweep, sinusoid, and small-oscillation protocols **after** angle
   range, direction convention, and cell measurement methods are specified.
   No amplitudes or frequencies are asserted by this research stage.

The 20 N·m v0.8.1 physical probe remains a separate engineering benchmark.
No v1 graph, LIF, motor/sensory bridge, scheduler, or decoder was changed.
