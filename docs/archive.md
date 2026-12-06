# Selected archive import

The adapter consumes the inference agent's existing selection. It neither chooses a development subset nor downloads the prediction archive. Extract only selected predictions on the VM. Keep the original archive and license notices outside this repository.

Upstream sources:

- [Sormanni benchmark repository](https://gitlab.doc.ic.ac.uk/sormanni-lab/cofolding-benchmarking)
- [SAbDab2 selection metadata](https://gitlab.doc.ic.ac.uk/sormanni-lab/cofolding-benchmarking/-/blob/master/data/summary_sabdab2_bench.csv?ref_type=heads)
- [Prediction archive](https://zenodo.org/records/22874923)

The GitLab and Zenodo resources could not be retrieved in the implementation environment. The adapter therefore uses an explicit index of real extracted paths, rather than an unverified archive naming convention. This integration has not been tested against the full upstream archive. Check the live archive's license and upstream notices before use or redistribution. No archive structures are bundled here.

Create `archive_root/index.csv` from the actual extracted members. Its header uses the standardized prediction manifest columns:

```
dataset,complex_id,antigen_id,antibody_id,model,checkpoint,seed,sample,structure_path,confidence_path,distogram_path,summary_path,token_map_path,reference_structure_path,status,role_map_path
```

Each row describes one real prediction. Structure and provided optional paths must exist beneath `archive_root`; they may be relative or absolute. `role_map_path` or `token_map_path` must explicitly identify chain roles. Leave unavailable confidence paths empty. The adapter does not infer PAE, distograms, or pLDDT from coordinates. `checkpoint` should identify the actual historical checkpoint; when unknown, it becomes `archive_unspecified`, never a newer checkpoint. Historical `ESMFold2` and `OpenDDE` model names are preserved. Imported rows add `origin=sormanni_archive`, `inference_generation=archived`, and the archive URL.

The selection CSV/TSV/JSON requires `complex_id`, with `dataset` whenever identifiers are ambiguous. It may provide `split`, `antibody_type`, `antigen_id`, `antibody_id`, and reference/role paths to override the index. All input paths resolve against `archive_root`. Every selected complex must have an indexed prediction or import fails before writing. Pose identities must be unique. No missing selection is silently replaced.

Python API:

```python
from antibody_pairing.archive import import_archive
import_archive(
    "selection.csv", "archive_root", "results/archive_manifest.csv",
    index_path="archive_root/index.csv", results_dir="results",
)
```

Output paths are relative to `results_dir`, defaulting to the output manifest's parent. Keep that directory as the results root when extracting features. `inventory_archive(archive_root)` lists available structure paths and sizes to assist index creation; it does not guess biological identifiers or roles. New inference manifests remain separate and can be combined only after retaining model, checkpoint, and generation provenance.
