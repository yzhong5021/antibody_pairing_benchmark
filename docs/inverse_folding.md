# Optional inverse folding

No inverse-folding model is installed or downloaded by this package. Install the
official [AntiFold](https://github.com/oxpig/AntiFold) and
[ProteinMPNN](https://github.com/dauparas/ProteinMPNN) in their own environments,
with locally available weights, before using these commands. Check each
checkout's license and weight terms: AntiFold advertises BSD 3-Clause;
ProteinMPNN code is MIT. This repository redistributes no weights.

The wrappers were implemented against the upstream CLI and output source, but
neither external model was executed locally. Perform one real-pose pilot on the
VM and inspect the saved commands, residue maps, logs and runtime before running
the entire collection. Source revisions inspected: AntiFold `main.py` blob
`a228ae9e95075e3d5e8ba119390aff25d4e152ef`, ProteinMPNN `protein_mpnn_run.py` blob
`27816ee63736544f59653b10fcca797216015d4f`. These identify inspected files,
not pinned whole-repository commits.

## Commands

`roles.json` is an object mapping original structure chain identifiers to `VH`,
`VL`, `VHH`, or `antigen`. Assign exactly one heavy chain, optionally one light
chain, and all antigen chains. Input constructs should contain variable domains;
this wrapper does not guess and crop full antibodies. `interface.json` may be
the extraction artifact containing a `residues` list and `paratope` residue-key
list; supplying it preserves canonical keys and real IMGT CDR annotations.

```bash
python -m antibody_pairing.inverse_folding prediction.cif \
  --roles roles.json --metadata interface.json \
  --tool proteinmpnn --tool-path /opt/ProteinMPNN \
  --python /opt/envs/mpnn/bin/python --mode conditional \
  --weights /opt/ProteinMPNN/vanilla_model_weights \
  --output results/if/pose_id/proteinmpnn_conditional

python -m antibody_pairing.inverse_folding prediction.cif \
  --roles roles.json --metadata interface.json \
  --tool proteinmpnn --tool-path /opt/ProteinMPNN \
  --python /opt/envs/mpnn/bin/python --mode backbone \
  --output results/if/pose_id/proteinmpnn_backbone

python -m antibody_pairing.inverse_folding prediction.cif \
  --roles roles.json --metadata interface.json \
  --tool antifold --tool-path /opt/AntiFold \
  --python /opt/envs/antifold/bin/python --weights /opt/AntiFold/models/model.pt \
  --device cuda --output results/if/pose_id/antifold
```

ProteinMPNN uses `--conditional_probs_only 1` for
`p(s_i | all other native residues, backbone)`. Antigen chains remain fixed;
the antibody residues are evaluated one at a time by the upstream conditional
routine. The `backbone` baseline uses `--unconditional_probs_only 1`, the cheaper
single-forward-pass backbone-only implementation. No sampled sequences are
rescored as if they were native-sequence conditional probabilities. `--repeats`
controls repeated evaluations with an explicit positive seed; repeated output
distributions are averaged in probability space. Conditional scoring can be
expensive because the upstream routine evaluates positions individually.

AntiFold uses its native teacher-forced sequence decoder with the same chain
order, native antibody sequence, no sequence sampling, and default probability
temperature in both contexts. Antibody chains precede antigen chains, with
all antigen chains listed explicitly in the official chain CSV. These are
autoregressive probabilities, not ProteinMPNN leave-one-out conditional
probabilities. The two tools' likelihood magnitudes should not be pooled as
calibrated values.

## Coordinate and residue policy

The wrapper writes `inputs/complex.pdb` and `inputs/antibody.pdb` from the same
selected-altloc coordinates. Removing the antigen changes neither antibody
coordinates nor sequence. It exports assigned protein chains only, remaps chains
to single characters, and numbers observed residues consecutively in each chain
to avoid ProteinMPNN gap-padding ambiguities. `inputs/residue_map.json` retains
original chain, author numbering, insertion code, canonical key, sequence
position, residue identity, role, and supplied CDR annotation. PDB format limits
are checked; the wrapper refuses unsupported chain/residue counts.

AntiFold is run with `--skip_anarcii_numbering` to retain this explicit map.
The export numbers are bookkeeping numbers. AntiFold's output `assumed_region`
column is therefore ignored. CDR and framework aggregates use only externally
supplied IMGT annotations. They are absent when those annotations are unknown;
raw PDB or export residue numbers are never treated as IMGT positions.

ProteinMPNN's official output order is sorted designed chains followed by sorted
fixed chains. The importer reconstructs this order from the export map and
validates the saved native sequence `S`, dimensions and antibody backbone mask
before accepting any probability row. All amino-acid alphabet entries are
preserved: twenty canonical amino acids for AntiFold, twenty plus `X` for
ProteinMPNN. No `X` mass is silently dropped. Rounded upstream CSV
log-probabilities are renormalized only within a tolerance of 0.002.

## Outputs and interpretation

`inverse_folding.json` stores scalar aggregate features plus each antibody
residue's full complex/antibody-alone distributions, native log-likelihoods,
Shannon entropies, and `complex - alone` native log-likelihood difference, all
in nats. Aggregates include CDR-H3, each CDR, all CDRs, paratope, annotated
framework, individual domains and all variable-domain residues. Native sequence
likelihood and entropy remain separate features. The context difference is an
experimental scoring feature, not a binding free energy.

`context_log_probabilities.npz` preserves imported upstream probability arrays
and canonical residue keys for rescoring. Native tool outputs and logs remain
beside it. API users can call `process_probabilities()` directly on explicitly
mapped arrays without executing either model.

Each context's measured runtime includes interpreter startup, model loading,
featurization and inference. `initialization_seconds` is `null` because the
official CLI does not expose a separate reliable measurement; the wrapper does
not invent one. Coordinate-export runtime is recorded separately. Use these
end-to-end per-pose runtimes for conservative throughput estimates, and use
upstream profiling or a persistent-model runner if initialization separation is
needed. CUDA device selection for ProteinMPNN follows its environment, e.g.
`CUDA_VISIBLE_DEVICES`; AntiFold additionally supports `--device`.

Successful runs resume only when the input-coordinate and configuration
signature matches. Model checkpoint changes at an unchanged path require
`--no-resume` (weights are not hashed). Failed runs are retried. A missing optional
script returns explicit `unavailable`; command failures retain logs and return
`failed`, with no successful scoring features.

For scores computed after geometry extraction, place each tool's output beneath
`if_results/<pose_id>/<tool>/`. The `import_inverse_results(features_dir,
results_dir)` API scans that layout for `inverse_folding.json` or `result.json`,
validates the original coordinate SHA256 and complete canonical antibody residue
map, then updates saved pose artifacts and `features.csv`. Multiple tool results
are retained separately. Geometry and confidence tensors are not recomputed.
`attach_inverse_features(record, result)` performs the same checked join for a
single cached pose. Run the scorer with extracted interface residue metadata so
reference-aligned canonical keys match; mismatches are rejected.

```bash
abpair inverse-folding --structure prediction.cif --roles roles.json \
  --metadata features/poses/POSE_ID.json --tool proteinmpnn \
  --tool-path /opt/ProteinMPNN --python /opt/envs/mpnn/bin/python \
  --output if_results/POSE_ID/proteinmpnn_conditional

abpair inverse-import --features features --results if_results
```

The top-level command accepts either a complete extracted pose artifact or its
interface JSON in `--metadata`. It returns a nonzero exit status when an optional
tool is unavailable or fails; import similarly returns nonzero for rejected
attachments and prints the rejection details.

Reciprocal antigen-side ProteinMPNN scoring is not included in this initial
wrapper. The upstream `log_p` NPZ preserves antigen rows but fixed-chain
conditional probabilities may be unevaluated, so those rows are deliberately
not reported as antigen compatibility.

## Real-output test provenance

`tests/fixtures/antifold_6y1l_excerpt.csv` contains the first six residue rows of the
official [6Y1L AntiFold example output](https://github.com/oxpig/AntiFold/blob/master/output/single_pdb/6y1l_imgt.csv),
blob `6c7f2e98107af0197645b73679b15572482a5c0a`, under the upstream project's
BSD 3-Clause terms. It tests CSV parsing, native-sequence checks, probability
normalization and identity-context arithmetic. It is not a model benchmark or
evidence that either external integration was executed.
