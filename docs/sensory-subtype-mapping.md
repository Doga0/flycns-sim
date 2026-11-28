# Evidence status for a subtype sensory interface

The v0.8.2 [catalogue](sensory-characterization.md) keeps the v1 sensory profile
unchanged. `candidate_subtype` records a type-level analogy; `confirmed_cell_subtype`
and measured tuning remain null. `encoder_eligible` is false for all 23 cells.

| MaleCNS type | Mapped LF cells | Candidate | Evidence level | Encoder decision |
| --- | ---: | --- | --- | --- |
| SNpp39 | 3 | hook | supported at type level by the [MaleCNS explorer](https://reiserlab.github.io/celltype-explorer-drosophila-male-cns/types/SNpp39.html) and [MANC annotation](https://elifesciences.org/reviewed-preprints/97766v1) | no cell-level tuning assignment |
| SNpp50 | 1 | claw | supported at type level by the [MaleCNS explorer](https://reiserlab.github.io/celltype-explorer-drosophila-male-cns/types/SNpp50.html) and MANC | no cell-level tuning assignment |
| SNpp51 | 3 | claw | supported at type level by the [MaleCNS explorer](https://reiserlab.github.io/celltype-explorer-drosophila-male-cns/types/SNpp51.html) and MANC | no cell-level tuning assignment |
| Other 8 types | 16 | unknown | unresolved in this audit | no new mapping |

The three SNpp51 cells activated mapped flexors in the existing high-rate LIF
subset sweep. That is a **model response** to artificial input. It does not
confirm claw physiology, position tuning, or an angle-to-rate transfer function.
The SNpp39 and SNpp50 subsets produced no mapped-motor spikes at 200 or
1000 Hz in that sweep; silence is also not a sensory identity result.

**v0.8.3 decision:** subtype-aware encoders are deferred. The type-level
anatomy is useful for designing experiments, but individual LF tuning, sign
conventions, response ranges, and adaptation remain unresolved. A later
experimental profile must be versioned separately and state its transfer
assumptions explicitly. The existing v1 linear encoder remains the engineering
regression reference.
