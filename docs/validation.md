# Local validation

Two small real experimental coordinate exports from the official AntiFold repository were used:

| Structure | Coordinate source | Explicit chain roles |
| --- | --- | --- |
| 3HFM | [AntiFold antibody–antigen example](https://github.com/oxpig/AntiFold/blob/master/data/antibody_antigen/3hfm.pdb) | H: VH; L: VL; Y: antigen |
| 9HZJ | [AntiFold IMGT nanobody–antigen example](https://github.com/oxpig/AntiFold/blob/master/data/nanobody/nanobody_antigen_9hzj_imgt.pdb) | B: VHH; A: antigen |

These files are processed upstream exports, rather than a claim that their contents match current unmodified PDB downloads. They contain genuine experimental coordinates; the IMGT-numbered 9HZJ export includes insertion codes. The 3HFM export includes Fab constant-domain residues; roles identify chains, and variable-domain cropping must be explicit for a variable-domain-only benchmark. Coordinates are downloaded into ignored `tests/data/`, never redistributed in this repository.

```bash
python scripts/fetch_smoke_data.py
python -m pytest -q
```

Seven real-data tests passed locally. They exercise PDB and mmCIF parsing, insertion-code preservation, sequence correspondence, antigen self-superposition, heavy-atom antibody–antigen contacts, pose clustering with actual representative coordinates, and steric exclusion of two coincident copies of an actual antibody pose. The PDB-to-mmCIF test converts real coordinates without changing them. A further regression aligns the same real 3HFM coordinates to an antigen-only reference under two antibody chain-name conventions: canonical antibody residue keys, contact maps, and aligned antibody coordinates agree.

The local CLI smoke run extracted both structures using their experimental exports as their own references. At a strict distance below 5 Å, 3HFM had 59 residue-pair contacts and 9HZJ had 40. Both self-reference controls gave epitope IoU and F1 of 1; antigen-aligned interface CA RMSD was approximately numerical zero (below 2 × 10⁻¹⁴ Å). This validates correspondence and evaluation plumbing, not prediction accuracy. Scoring, evaluation across 22 available selection/aggregation methods, and runtime reporting completed. Repeating extraction reused both cached results (`extracted=0, skipped=2, failed=0`).

Comparing each actual antibody pose with an identical coincident copy gave 21,191 and 3,166 steric clash pairs respectively, correctly rejecting simultaneous occupation of the same pose. These are geometric controls, not experimental antibody-pairing results. Cross-antigen pairing generated no pairs, as required.

FreeSASA and DockQ were unavailable in this environment and were reported as unavailable, without substitute metric values. FoldX, Rosetta, AntiFold inference and ProteinMPNN inference were not executed locally. Their wrappers and supported output-processing portions have separate tests; successful end-to-end execution of those tools is not claimed. No co-folding model was installed or run. No archive-wide benchmark or benchmark accuracy result is claimed.
