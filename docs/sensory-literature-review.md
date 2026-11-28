# LF tibia sensory literature review (v0.8.2)

This review distinguishes **cell-type annotations**, **measured physiology in other
flies**, and **measured physiology of these 23 MaleCNS cells**. The last category
has no evidence in the local data or sources reviewed on 2026-11-28.

| Evidence | Finding | Limit |
| --- | --- | --- |
| [MaleCNS type explorer: SNpp39](https://reiserlab.github.io/celltype-explorer-drosophila-male-cns/types/SNpp39.html) | Type is labelled FeCO hook | Type page does not establish each mapped LF cell's direction tuning |
| [MaleCNS type explorer: SNpp50](https://reiserlab.github.io/celltype-explorer-drosophila-male-cns/types/SNpp50.html) | Type is labelled FeCO claw | Position tuning and range for the mapped LF cell are unknown |
| [MaleCNS type explorer: SNpp51](https://reiserlab.github.io/celltype-explorer-drosophila-male-cns/types/SNpp51.html) | Type is labelled FeCO claw | The three LF cells have no directly measured tuning in this project |
| [MANC systematic annotation](https://elifesciences.org/reviewed-preprints/97766v1) | SNpp39 hook, SNpp50/51 claw; predicts different tibia premotor effects | MANC circuit predictions are not physiology or a verified MaleCNS cell-by-cell match |
| [Mamiya et al., 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6481666/) | Claw signals position, hook movement direction, club dynamic movement/vibration in studied FeCO populations | Does not assign a tuning curve to a MaleCNS body ID |
| [Biomechanical origins of proprioceptor feature selectivity](https://pmc.ncbi.nlm.nih.gov/articles/PMC10644877/) | Mechanical coupling contributes to FeCO feature selectivity | No direct mapping to the present MuJoCo angle convention or these cells |
| [Divergent neural circuits for proprioceptive and exteroceptive sensing](https://pmc.ncbi.nlm.nih.gov/articles/PMC12048489/) | FeCO subpopulations participate in distinct circuits | Does not provide the missing cell-specific encoder parameters |

The released MaleCNS I/O table contains `mancBodyid` for **12 of 23** mapped
cells and a `vfbId` for all 23. These are useful cross-dataset identifiers, but
we have not compared individual skeletons, entry geometry, soma location, and
downstream partners against MANC. We found no reviewed FANC body-ID mapping in
the local catalogue. Published [FANC-to-MANC spatial transforms](https://pmc.ncbi.nlm.nih.gov/articles/PMC12222017/)
show a possible comparison method, but do not by themselves supply a reviewed
match for these 23 cells. FANC matching therefore remains unresolved. Type labels
alone are insufficient to assert individual matches. The current project has
no locally downloaded sensory skeletons or direct electrophysiology for these
cells; this review did not perform a morphology match.

Before a subtype encoder, review the 12 MANC-linked skeletons and corresponding
MaleCNS skeletons cell by cell, then seek physiological measurements or a
clearly labelled transfer hypothesis for LF position and movement responses.
Do not infer preferred flexion/extension direction, baseline rate, adaptation,
or absolute angle range from the v0.7.x LIF subset sweeps.
