# Agreement, landscapes, clusters and direct pairing

`consensus.ensemble(records, score_key=None, higher_is_better=True,
contact_support="binary", jaccard_threshold=0.5, rmsd_threshold=8.0)` consumes
the saved interface artifacts. Each record has `pose_id`, `model`, independent
`seed`, diffusion `sample`, optional IDs and scalar `features`, plus `interface`.
Run separately for each complex and antibody. The interface includes canonical
sequence-mapped antigen and antibody residue keys, contacts, antigen CA
coordinates and aligned antibody atom arrays. Coordinates must already share a
named `antigen_reference_id`; a missing frame blocks spatial comparison or
pairing. A rigid-domain fit is supplied through the geometry alignment step.

The returned dictionary is JSON serializable and saves pose weights, landscapes,
pairwise agreement, model-pair summaries, ranking, cluster membership, real
representatives, support by model and operation timings. Save it once and use
the same representatives for pairing. There is no coordinate averaging.

## Weights and residue support

Every `model::checkpoint` source has equal total mass. Within each source independent seeds have equal
mass, and samples within a seed split its mass. This avoids increasing a model's
influence by generating more samples. A missing archived seed stays an unknown
seed group and does not become a claim about independent sampling.

Archived and new checkpoints remain distinct in weights, landscapes, native-score
rankings, pairwise agreement and cluster support. Saved source metadata retains
the original model family, checkpoint, origins and inference generations.
Checkpoint sources are comparison units, not independent model families; an
ensemble containing many versions of one family can give that family more total
mass. Choose comparable source sets for method comparisons, and normally report
retrospective archive and new-inference results separately.

With `score_key`, finite native scores are percentile-ranked separately per
checkpoint source, exponentiated at the requested temperature and multiplied into the base
masses. Each source is renormalized to equal total mass. Scores from different
models are never treated as calibrated on a shared scale. The score's direction
must be explicit: for an energy use `higher_is_better=False`. A missing score
raises, requiring the caller to choose an explicit complete-case comparison.

The binary landscape is weighted contact frequency. Other saved per-antigen
residue features can be supplied as `record["residue_support"][name]`, for
example `local_pae`, `distogram` or `delta_sasa` (`dsasa` is an accepted alias). Values must be
finite and nonnegative. Binary contact values are never substituted when a
named feature is absent. Confidence-conditioned support values should incorporate
contact support explicitly. Distogram distances refer to the model's
representative atoms, whereas the binary footprint uses heavy-atom contacts.
Physical and inverse-folding scalar scores weight poses via `score_key`.
Delta-SASA values preserve their area units unless the caller explicitly
normalizes each footprint. Normalizing pose mass does not estimate reliability.

## Agreement and selection

For pose pairs the implementation saves soft Jaccard (sum of pointwise minima
over maxima), Spearman correlation, discrete epitope Jaccard, overlap coefficient,
epitope CA centroid distance, antigen-aligned matched-heavy-atom antibody RMSD,
and residue-pair contact-map Jaccard. Atom identity is `(canonical residue key,
atom name)`; matched count and coverage are saved. There is no antibody refit.
Centroid distance is Euclidean, not a surface-geodesic distance. Spearman is
undefined for constant profiles and saved as null. The standalone mathematical
Jaccard helper assigns two empty sets one, but pose comparisons save null for
mutually empty interface or support comparisons. Such pairs provide no
agreement evidence for reranking. The overlap coefficient is null when either
set is empty. All-empty ensembles carry a warning and zero interface-contact
support; reliability remains null.

Cross-model pose reranking averages agreement with seed-balanced poses in each
other model, then averages those model contributions. A single model has no
cross-model evidence, so its reranking score is null. Individual native-score
rankings are also saved. Strict all-pose intersection and thresholded per-model
agreement are comparison baselines, not required consensus rules.

`cluster_poses` uses complete linkage on the maximum of scaled Jaccard distance
and scaled antigen-aligned RMSD. Consequently every pair in a cluster must meet
both configured thresholds; missing coordinates or inadequate atom coverage
prevent merging. The representative is an actual weighted medoid. Each cluster's
weight is its member pose mass; weights describe relative support, not a
calibrated posterior. Set `score_key=None` for equal-weight cluster aggregation.

`subsample_seeds(records, n_seeds, random_state=0)` keeps all diffusion samples
for each selected independent seed. Use 1, 5, 10, 15 and 25 for new inference.
Subsets are reproducible and nested for increasing budgets. Missing seed IDs
are rejected. Never use sample counts as seed counts or seed standard error as
biological uncertainty.

## Pairing

`pairing.pair_ensembles(ensemble_a, ensemble_b, clash_overlap=0.4,
max_clashes=0)` reuses each cluster's actual representative coordinates and
caches its KD-tree for the cluster-pair comparisons. It returns the sum of
`weight_a * weight_b * compatible`, all cluster-pair metrics, and weighted
expected geometric features. Compatibility is a configurable heavy-atom clash
criterion: Bondi-style radius overlap must exceed `clash_overlap` angstrom to
count as a clash; at most `max_clashes` are allowed. The continuous overlap
penalty is the sum of squared positive radius overlaps in angstrom squared,
not a force-field energy. Hydrogen and deuterium are excluded. Unknown element
radii are errors. No dense atom-distance matrix is constructed.

Also reported are epitope Jaccard distance, minimum antibody heavy-atom distance,
overlap pair count and delta-SASA-weighted footprint overlap. The latter needs
saved `residue_support["delta_sasa"]` in both representatives; incomplete coverage
leaves its ensemble expectation null. Nonoverlapping epitopes alone do not
imply sterically compatible orientations.

`reliability_a` and `reliability_b` are returned separately from compatibility.
The separate `interface_contact_evidence_support` records cluster-pair mass for
which both representatives contact antigen. Missing contact evidence triggers
a warning; steric compatibility alone does not validate a binding pose.
Reliability is null unless independently supplied; normalized pose mass does
not fill it in. Set `reference_kind="structural_proxy"` when comparing
experimentally determined complexes superposed on their common antigen. That
provides a geometric structural proxy, not experimental competition or
sandwich-assay labels. All results concern the modeled variable-domain
constructs; full-IgG architecture and assay behavior need separate evidence.

The `abpair pair` command accepts `--clash-overlap`, `--max-clashes` and
`--reference-kind`. It prepares each antibody's representative KD-trees once
for the entire panel and writes both detailed JSON and a flat summary CSV beside
it. The CSV includes every expected pair metric plus the two independent
reliability fields. In Python, reuse `prepare_ensemble` results through the
`prepared_a` and `prepared_b` keyword arguments for equivalent panel throughput.

Both `abpair score` and `abpair evaluate` accept `--seed-count` and
`--random-state`; supply identical values to compare the same independently
sampled seed subset, including all diffusion samples for those seeds. An
insufficient seed count raises rather than mislabeling the sampling budget.
