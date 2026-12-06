# Antibody pairing and epitope benchmark

A small Python pipeline for known antibody binders: extract antibody–antigen
interfaces, compare pose rankings and epitope landscapes, cluster actual poses,
and estimate variable-domain steric compatibility on a common antigen frame.
GPU co-folding inference is external. No model weights or benchmark archive are
included.

## Install

```bash
git clone https://github.com/yzhong5021/antibody_pairing_benchmark.git
cd antibody_pairing_benchmark
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
```

Python 3.10 or later is required. Optional extras: `.[sasa]` for FreeSASA,
`.[dockq]` for the official DockQ implementation. FoldX, Rosetta, ANARCI,
AntiFold and ProteinMPNN are separately installed optional integrations. Their
absence does not block geometry, confidence statistics or ensemble analysis.

## VM commands

Run these commands on the inference VM after pulling this repository. Paths
below refer to existing inference outputs and the inference agent's selection;
this repository does not choose another development subset.

```bash
git pull
python -m pip install -e '.[test]'

# Existing standardized predictions. Add split=development to selected rows.
abpair extract --manifest /results/predictions.csv --results-dir /results \
  --output /results/features --split development

# Repeat extract to resume. A changed input, mapping, option or extraction
# implementation invalidates the affected cache. Failed poses are retried.
abpair extract --manifest /results/predictions.csv --results-dir /results \
  --output /results/features --split development

# Geometry-only ranking is a baseline, not an established confidence score.
abpair score --features /results/features --split development \
  --score n_contacts --output /results/ensembles.contacts.json
abpair score --features /results/features --split development \
  --output /results/ensembles.equal.json
abpair evaluate --features /results/features --split development \
  --score n_contacts --ensembles /results/ensembles.contacts.json \
  --output /results/evaluation.contacts.json

# Independent seed budget: keep all diffusion samples from selected seeds.
abpair evaluate --features /results/features --split development \
  --score n_contacts --seed-count 5 --random-state 0 \
  --output /results/evaluation.contacts.5seeds.json

# For ensembles at this budget, run score with the same --seed-count and
# --random-state, then pass that matching file to evaluate --ensembles.

# Use a saved scalar column from features.csv to compare other rankings.
# For energy or PAE use --lower-is-better for both score and evaluate.
# Named residue support requires the corresponding tensors or SASA features.
abpair score --features /results/features --split development \
  --support local_pae --output /results/ensembles.local_pae.json

# Optional licensed tools, after installing them separately:
abpair extract --manifest /results/predictions.csv --results-dir /results \
  --output /results/features --split development --freesasa --dockq \
  --foldx /opt/foldx/foldx --rosetta /opt/rosetta/bin/rosetta_scripts.default.linuxgccrelease

# Inventory timing logs separately from accuracy reports.
abpair runtime --events /results/features/runtime.jsonl \
  /results/ensembles.equal.runtime.jsonl --antibodies 100 \
  --poses-per-antibody 250 --output /results/runtime.json
```

Use `abpair --help` and individual command help for options. Scoring and
evaluation read saved features; they never rerun geometry, FoldX or models.
Default score/evaluate split is `development`. Add a `split` column to manifests.
Evaluate `heldout` only after freezing the ranking and thresholds. A selected
pose requires an explicit finite ranking feature; no arbitrary pose is chosen
when the feature is absent. Empty/missing inputs are reported as such.

### Archived predictions

Extract only the files listed by the inference agent's selection manifest on
the VM. Create a local index from the actual archive members. It has the same
columns as the standardized manifest and optional explicit role-map paths:

```bash
abpair import-archive --selection /results/development_selection.csv \
  --archive-root /archive/extracted --index /archive/extracted/index.csv \
  --output /results/archive_predictions.csv
abpair extract --manifest /results/archive_predictions.csv --results-dir /results \
  --split development --output /results/archive_features
```

The adapter validates selected complexes and paths, records archive provenance,
and preserves original model/checkpoint names. Original ESMFold2/OpenDDE are
not relabeled ESMFold2.1/OpenDDE-v2. The upstream GitLab/Zenodo archive could not
be inspected from this execution environment; **native member-name autodetection
has not been implemented or validated**. The explicit index avoids inventing
an archive layout. See [archive import](docs/archive.md).

### Common antigen frame and pairing

Each antibody must be aligned to **the same antigen reference coordinates**.
Per-complex native structures are suitable epitope truths but can have different
frames. Supply one shared antigen file and a role JSON containing its antigen
chains; optional rigid-domain alignment residue keys live in the role metadata.

```bash
abpair extract --manifest /results/panel_predictions.csv --results-dir /results \
  --output /results/panel_features --alignment-reference /results/common_antigen.cif \
  --alignment-roles /results/common_antigen_roles.json
abpair score --features /results/panel_features --split development \
  --output /results/panel_ensembles.json
abpair pair --ensembles /results/panel_ensembles.json \
  --clash-overlap 0.4 --max-clashes 0 --output /results/pairing.json
```

Pairing reports weighted compatibility over real cluster representatives,
epitope overlap, minimum heavy-atom distance, clash counts and continuous
radius-overlap penalties. A radius-overlap penalty is geometry, not an energy.
Prediction reliability is a separate, uncalibrated field. Native-superposition
references use `--reference-kind structural_proxy`. Experimental competition
or sandwich labels can be evaluated with `evaluation.evaluate_pairing`; labels
must be supplied. No pairing accuracy is reported without labels. Results
describe the modeled variable domains, not complete IgGs or assay performance.

```bash
abpair evaluate-pairs --predictions /results/pairing.json \
  --labels /results/experimental_pairs.csv --output /results/pair_accuracy.json
abpair evaluate-bins --labels /results/antibody_bins.csv \
  --predictions /results/predicted_bins.csv \
  --output /results/bin_accuracy.json
```

Label formats and confidence-threshold/accessibility baselines are documented
in [evaluation](docs/evaluation.md).

### Inverse folding

Run the official optional tools in their own environment. The wrapper exports
complex and antibody-only contexts with identical antibody coordinates and
saves residue maps, native log likelihood, full amino-acid distributions,
entropy and conditioned-minus-isolated log likelihood.

```bash
python -m antibody_pairing.inverse_folding /results/prediction.cif \
  --roles /results/roles.json --metadata /results/interface.json \
  --tool proteinmpnn --tool-path /opt/ProteinMPNN \
  --python /opt/mpnn-env/bin/python --mode conditional \
  --output /results/inverse/pose-id
```

`roles.json` for this standalone tool maps chain IDs directly to roles;
`interface.json` contains the extracted `residues` and `paratope` fields.
Use `--mode backbone` for the cheaper unconditional backbone baseline, or
`--tool antifold --tool-path /opt/AntiFold` for native AntiFold scoring.
Measure the two-context runtime on a few real poses before scaling.
See [inverse-folding commands and feature attachment](docs/inverse_folding.md).

```bash
abpair inverse-import --features /results/features --results /results/inverse
```

The import checks source-coordinate hashes and canonical residue identities,
then updates scalar feature columns without rerunning structure analysis.

## Input and output contracts

`predictions.csv` contains:

```text
dataset,complex_id,antigen_id,antibody_id,model,checkpoint,seed,sample,structure_path,confidence_path,distogram_path,summary_path,token_map_path,reference_structure_path,status
```

Paths are relative to `--results-dir`, defaulting to the manifest's directory.
Blank optional tensor paths are supported. `seed` and `sample` stay distinct.
Successful status values are `ok`, `success`, `complete`, `completed`, `done`.
Optional columns include `split`, `antibody_type`, `role_map_path`, and `pose_id`.
Without a supplied pose ID, the program constructs a deterministic ID from
the manifest identity and structure path. This ID changes when a run is moved.

An explicit role-map JSON is mandatory via `token_map_path` or `role_map_path`.
Its `chains` dictionary maps chain IDs to `VH`, `VL`, `VHH`, or `antigen`.
Additional supported fields:

| Field | Meaning |
| --- | --- |
| `chain_sequences` | Full polymer sequences keyed by author chain ID; recommended for PDBs with missing residues. |
| `reference_chains` | Explicit roles for the native file if its chain IDs differ. |
| `reference_chain_map` | Prediction chain → native chain. Required for ambiguous repeated chains. |
| `alignment_residues` | Native antigen canonical residue keys used for a rigid-domain CA fit. |
| `common_reference_chain_map` | Prediction chain → shared antigen reference chain. |
| `native_common_reference_chain_map` | Native chain → shared reference chain. |
| `common_alignment_residues` | Shared-reference antigen keys used for the common-frame fit. |
| `tokens` | Explicit zero-based token index, chain, and seqpos or author resnum/icode; optional IMGT number/CDR. |
| `tensors` | Tensor axes, units, scales, representative atoms and real model bin definitions. |

Canonical keys are `reference_chain:sequence_position` when a native/common
reference is supplied. Original author chain IDs, residue numbers, insertion
codes and prediction sequence positions are retained. Sequence alignment maps
observed residues; unsupported residues and absent coordinates are not invented.
With an antigen-only reference, unique antibody roles use
`antibody:role:sequence_position` so author-chain renaming across predictors
does not prevent pose comparison; this does not imply native correspondence.
IMGT CDRs require supplied annotations or `--anarci` with the established
ANARCI dependency installed. Missing CDR annotation remains unavailable.
VH–VL contacts are excluded from all antibody–antigen metrics.

Each extraction output contains:

| File | Contents |
| --- | --- |
| `poses/<pose_id>.json` | Manifest metadata, interface/native interface, scalar features, directional confidence statistics, residue support, tool status, warnings and content fingerprint. |
| `features.csv` | One successful pose per row with scalar columns for reranking. |
| `runtime.jsonl` | Timed operations, status, hardware and pose IDs. |
| `external/<pose_id>/` | Optional tool inputs, raw outputs, chain maps and execution logs. |

Both directional tensor blocks are preserved by source paths and explicit row/
column token selections instead of duplicating quadratic arrays as JSON. Keep
the original tensors. Confidence, physical and sequence-compatibility scores
are distinct features. Do not equate representative-atom distograms with
minimum heavy-atom contacts, low entropy with contact, normalized support with
reliability, or FoldX energies with measured binding free energies.

## Definitions, tests and limitations

- [Confidence definitions and required metadata](docs/confidence.md)
- [Physics and optional tool commands](docs/physics.md)
- [Ensemble normalization, agreement, clustering and pairing](docs/ensembles.md)
- [Evaluation, DockQ and runtime interpretation](docs/evaluation.md)
- [Validation record](docs/validation.md)
- [Licensing and provenance](docs/licensing.md)

```bash
python scripts/fetch_smoke_data.py
python -m pytest -q
```

Tests use a few real public antibody structures and small real upstream output
excerpts. Coordinates, archives and model weights are excluded from Git.
Smoke self-comparisons check the plumbing; they do not measure co-folding
accuracy. Optional unavailable tools are explicitly unexecuted. Real predictor
schemas still need a small VM validation run before large-scale extraction.
Macro metrics distinguish Fv/VHH and oracle sampling quality from selected-pose
ranking. No learned meta-model is fitted to the small development set.
