# Licensing and provenance

New pipeline code uses the root MIT license. No model code, weights, licensed
executables, full prediction archives or structural coordinate files are
redistributed. Upstream excerpt notices are retained in `tests/fixtures`.

| Resource | Use and licensing boundary |
| --- | --- |
| [RCSB PDB](https://www.rcsb.org/pages/policies) | Small real smoke structures downloaded by the user; excluded from Git. RCSB's public structural archive is available under CC0; cite original structure publications when reporting science. |
| [Sormanni benchmark](https://gitlab.doc.ic.ac.uk/sormanni-lab/cofolding-benchmarking) and [Zenodo record](https://zenodo.org/records/22874923) | External data. The record and repository could not be opened in this environment; the exact archive/data license is unverified. Inspect their current terms before downloading, using or redistributing on the VM. Adapter does not redistribute them. |
| [FreeSASA](https://github.com/mittinatten/freesasa) | Optional separately installed MIT implementation. |
| [FoldX](https://foldxsuite.crg.eu/) | Separate licensed executable. Obtain the appropriate academic/commercial license; no bundled binary. |
| [Rosetta](https://www.rosettacommons.org/software/) | Separate installation and applicable Rosetta license; no bundled binary. |
| [DockQ](https://github.com/wallnerlab/DockQ) | Optional upstream MIT package. |
| [IPSAE](https://github.com/DunbrackLab/IPSAE) | MIT; metric definitions and real regression excerpt provenance documented in confidence docs/fixture. |
| [ColabFold](https://github.com/sokrypton/ColabFold) | MIT; metric definitions independently implemented. |
| [AntiFold](https://github.com/oxpig/AntiFold) | BSD-3-Clause software. Small real output excerpt retains its upstream notice. Check current model-weight and underlying model terms separately. |
| [ProteinMPNN](https://github.com/dauparas/ProteinMPNN) | MIT code; separately obtain weights and check current distribution terms. |
| [ANARCI](https://github.com/oxpig/ANARCI) | Optional separately installed numbering implementation; check its BSD-3-Clause and HMMER dependencies. |

New inference checkpoints are supplied by the separate workflow. Their weight
and output terms are not inferred from an older checkpoint's software license.
