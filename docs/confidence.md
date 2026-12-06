# Confidence features

`extract_confidence(confidence_path, distogram_path, summary_path, token_map_path,
interface)` returns scalar `features`, mapped per-pair/per-residue `details`, and
`warnings`, plus directly consumable `residue_support` profiles. JSON, JSON.gz and numeric NPZ are accepted. Object/pickle arrays are
rejected. An optional `confidence.npz.json` supplies NPZ metadata. Native JSON
tensor keys may sit directly in the JSON object or inside `arrays`.

The token map contains `chains`, `tokens` and `tensors`. Each token needs its
zero-based `index`, `chain`, and either its canonical `seqpos` or original
`resnum` plus `icode`. Token indices are the array indices; sequence position is
never inferred from chain alphabetic order or coordinate residue numbers.
Missing-coordinate tokens remain in complete-block statistics and are omitted
only from geometric/contact features. Their canonical residue identifiers are
saved as null where a structural mapping is unavailable. `seqpos` must use the same sequence-position definition as
the geometry artifact. A multichain antigen remains several explicitly mapped
antigen chains.

For atomized modified residues, mark all nonrepresentative tokens with
`is_representative: false`; exactly one representative token may map to each
protein residue. Duplicate residue mappings fail explicitly. Array dimensions
still use the complete native token index space.

Each tensor's metadata must declare `axes`; currently only token-level arrays
are scored. Examples of axis names are `token_i`, `token_j`, and `bin`; a pLDDT
vector uses just `token`. PAE/PDE must declare `units: "angstrom"`. A pLDDT
vector must declare `scale: "0-100"` or `scale: "0-1"`; B-factors never stand in
for pLDDT. Metadata is merged from file metadata and `token_map.tensors`, with
the token map taking precedence. All tensors in one prediction must use the
same index space. Per-seed/per-sample provenance belongs in the input manifest
and metadata and is not changed by scoring.

| Metric | Inputs and definition |
| --- | --- |
| Native chain-pair ipTM | Native `chain_pair_iptm` summary plus explicit `chain_ids`/`chain_order`, or a dictionary keyed by chain IDs. Global complex ipTM is not relabeled as chain-pair ipTM. |
| ColabFold chain-pair ipTM | PAE logits and explicit PAE bin centers. Compute expected TM kernel with ColabFold's full-protein-length d0 convention, restrict to opposite chain, maximize row score over both directions. Nonrepresentative atom tokens are excluded from protein length. Kept distinct from native predictor summaries. |
| ipSAE | Dunbrack protein-only d0res definition: retain PAE <10 Å by default, determine d0 separately for each row from its retained partner-residue count (minimum d0 1 Å), average the TM kernel over retained partner residues, maximize across rows. Both directions and their maximum are saved. The coordinate cutoff used by some scripts for auxiliary contact counts does not filter ipSAE. |
| LIS | Average `1 - PAE / 12` over complete directional chain-pair PAE entries ≤12 Å; zero if none qualify. Both directions and their mean are saved. The inclusive original-LIS definition matches the archived author reference, while the current IPSAE script excludes exactly-12 Å entries. |
| Pairwise pDockQ2 | The pairwise implementation in Dunbrack's IPSAE code: Cβ–Cβ ≤8 Å (glycine Cα), mean interface pLDDT across both chains times mean `1/(1+(PAE/10)^2)` over these pairs; sigmoid `1.31/(1+exp(-0.075*(x-84.733)))+0.005`. Both directions and maximum are saved. Omitted without explicit Cβ coordinates and native pLDDT. This is the documented pairwise IPSAE implementation, not a newly calibrated antibody-specific score. |
| actifpTM | Original ColabFold binary-contact implementation: PAE logits with real bin centers plus Cβ/pseudo-beta contact probability at 8 Å, retain residues participating in contact probability ≥0.6, compute maximum opposite-chain expected TM kernel with ColabFold's full-protein-length d0. Omitted when logits, distance probabilities or representative-atom metadata are missing. No PAE-only approximation is substituted. |
| Interface pLDDT | Mean native pLDDT across unique residues in actual antibody–antigen heavy-atom contacts; both interface sides included once. |
| PAE/PDE | Separate complete-block and actual-contact statistics in both native array directions. Minimum, maximum, mean, median, population SD, 10/25/75/90 percentiles, fractions below 5/10/15 Å and contact-probability-weighted mean when weights exist. Per-row block statistics are saved. |
| Distogram probability and entropy | Stable softmax of logits or validated probability bins, actual model-specific bin definitions, Shannon entropy in nats, contact probability at configurable distance cutoffs. |

The scalar names start with the actual antibody/antigen chain pair, e.g.
`H__A_pae_ab_to_ag_contacts_mean`. `ab_to_ag` denotes native array rows from the
antibody and columns from antigen; `ag_to_ab` selects the reverse block. The
model metadata must identify which native axis is the aligned token. Each
scalar also has `_max` and (when contact counts are nonzero)
`_contact_weighted` aggregates across chain pairs. These aggregates are ranking
features; for PAE a maximum need not be favorable. VH–VL blocks are excluded.

To avoid duplicating quadratic arrays as JSON, `details` preserves both
directional selections through `row_tokens`, `column_tokens`, original tensor
paths and tensor metadata, and keeps per-row descriptive statistics. Retain
the original numeric tensor files alongside features. A pair's `pae`/`pde`
details distinguish the two directions and the `block`/`contacts` scopes.

When only `pde_logits` is present, PDE is the expected native error computed
using explicitly supplied finite bin centers. Its provenance is recorded in
`details.pde_source`; no model-specific bins or open-tail centers are invented.

Distograms describe the model's representative atoms, not minimum heavy-atom
separation. Specify `representative_atom` in metadata. `bin_centers` defines
the operational CDF `sum(probability[center < cutoff])`. With B+1 `bin_edges`,
the operational value uses bin midpoints and additional `_lower`/`_upper`
values give CDF bounds when the cutoff splits a bin. `bin_lower_bounds` supports
an explicitly requested lower-bound convention (as in ColabFold). There is no
invented uniform-within-bin interpolation. Scalar probabilities should be
compared with their declared convention. Low entropy in a distant bin is not
interpreted as contact. Precomputed `contact_probs` needs a declared
`distance_threshold` and `representative_atom`.

Antigen distogram support is the maximum probability over antibody residues,
saved separately from confidence. Local PAE support for actual epitope residues
is `exp(-mean_contact_PAE / 10)`; this is explicitly a weighting feature and is
not a published confidence metric or calibrated probability. Neither standard
error across seeds nor normalized epitope support is a reliability estimate.

`residue_support.local_pae` takes the exponential weighting over all actual
contact PAE values for each canonical antigen residue, including both antibody
chains. `residue_support.distogram_contact_probability_5` (and `_8`, `_10` by
default) takes the maximum over antibody residues/chains. `distogram` aliases
the first configured cutoff profile. Missing tensors produce no placeholder
support profile. These profiles allow aggregation without repeating extraction.

## Sources and validation scope

Definitions were checked against the authors' code:

- [IPSAE source (MIT)](https://github.com/DunbrackLab/IPSAE/blob/main/ipsae.py),
  source SHA `77a62fc0b0c3c1d4bc8c27f5a8bf19919afe2d7b`; and
  [ipSAE paper](https://doi.org/10.1101/2025.02.10.637595).
- [ColabFold extra_ptm.py](https://github.com/sokrypton/ColabFold/blob/main/colabfold/alphafold/extra_ptm.py),
  source SHA `6059c78000f994a9d305f5fdd215935cb0a0c5a6`;
  [actifpTM paper](https://doi.org/10.1093/bioinformatics/btaf107).
- [Original LIS authors' repository](https://github.com/flyark/AFM-LIS) and
  [LIS paper](https://doi.org/10.1101/2024.02.19.580970).
- [pDockQ2 paper](https://doi.org/10.1093/bioinformatics/btad424).

The implementations here are concise independent numerical implementations;
no upstream script or model weight is bundled. Unit tests check numerical
properties, bin ambiguity, missing inputs and unsafe NPZ rejection. A small
real AF3 AURKA/TPX2 regression fixture contains both directional PAE blocks and
Cβ coordinates/confidences selected from the IPSAE authors' example; ipSAE
matches the authors' six-decimal outputs and pDockQ2/LIS match their four-decimal
outputs in both directions. Source content hashes are recorded in the fixture.
This non-antibody fixture checks metric arithmetic, not antibody prediction
performance. It is not end-to-end validation against every predictor or an
empirical validation of actifpTM reconstruction across model families.

The fixture is redistributed with the original
[`IPSAE_LICENSE.txt`](../tests/fixtures/IPSAE_LICENSE.txt), copyright 2025 Lab of
Dr. Roland Dunbrack. It retains source JSON and mmCIF blob hashes and records
the author-reference output values in `expected`.
