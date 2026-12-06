# Physical interface features

`extract_physics` always computes a geometric antibody–antigen clash diagnostic.
Only roles `VH`, `VL`, `VHH`, and `antigen` participate. All variable-domain chains
form one antibody partner, so VH–VL contacts are excluded. Hydrogen and deuterium
are excluded. Neighbor searches use SciPy `cKDTree`, with no dense all-atom matrix.

For each cross-partner atom pair, overlap is
`max(radius_a + radius_b - distance, 0)` in Å. The default clash threshold is an
overlap greater than 0.4 Å; severe clashes exceed 1 Å. The continuous overlap
penalty sums squared positive overlaps in Å². These are geometric diagnostics,
not molecular mechanics energies or chemically classified hydrogen bonds.
Standard Bondi element radii are used; selenium uses 1.90 Å. Unrecognized elements
use 1.70 Å and are explicitly reported. The minimum heavy-atom distance is exact.

## FreeSASA

Install `pip install -e '.[sasa]'` and enable `--freesasa` during extraction.
The Python API computes SASA using Lee–Richards, one thread, a configurable water
probe radius (default 1.4 Å), and FreeSASA's default ProtOr atom classifier.
The complex and each isolated partner contain identical atom coordinates.
All antibody chains remain together in the isolated antibody; all antigen chains
remain together in the isolated antigen. No partner relaxation or repacking occurs.

For each residue, `delta_sasa = isolated_sasa - complex_sasa`, in Å². Antigen-side
and antibody-side deltas, polar and apolar components, and unknown classifications
are saved separately. The `buried_sasa_total` is the sum of both partner deltas.
`interface_area` is half that sum; this convention is the denominator used for
area-normalized FoldX features. Both values are retained to avoid the common
factor-of-two ambiguity. Very small numerical negative deltas are retained.
The separate `residue_support.delta_sasa` footprint uses antigen-side deltas
clipped at zero for nonnegative consensus weights; unaltered values remain in
`details.per_residue`.

The per-residue values can be joined to the geometry artifact's CDR annotations.
SASA features do not infer solvent-accessible residue numbers from PDB numbering;
native keys are retained through a one-character internal chain mapping.

## FoldX

Supply a licensed executable with `--foldx /path/to/foldx`. The original source
file is copied unchanged to the scoring directory. A separate protein-only PDB
copy remaps chain identifiers and uses consistent sequence positions as residue
numbers. `input.mapping.json` preserves the correspondence to native residue
keys. The original coordinates are never overwritten.
Each invocation gets a fresh run directory, preventing stale outputs from a prior
failed or interrupted invocation being mistaken for a successful score.

The wrapper executes `RepairPDB`, then `AnalyseComplex` on `input_Repair.pdb`.
`--analyseComplexChains=AB,C` is the form used when mapped chains A and B are
VH/VL and chain C is antigen; multichain antigens are grouped similarly.
Complete `.fxout` files and logs are preserved, and every parsable tabular term
is saved in `details.tables`. Scalar energy decomposition is exported only when
exactly one interaction row is present. Repair and scoring wall times are
recorded separately. `foldx_args` is an API option for installation-specific
arguments such as a rotabase location.

More negative FoldX interaction energy is more favorable. Report its empirical
score and decomposition; do not interpret these as calibrated experimental
binding free energies. Area normalization requires a successful FreeSASA run in
the same extraction, using the original predicted coordinates for the area.
The wrapper reports all numeric decomposition terms;
residue-count columns are retained raw and excluded from area normalization.

## Rosetta shape complementarity

`--rosetta` expects the licensed **RosettaScripts** executable, for example
`rosetta_scripts.default.linuxgccrelease`, rather than InterfaceAnalyzer.
The wrapper writes a minimal RosettaScripts protocol using the established
`InterfaceAnalyzerMover` with `interface_sc="true"`, grouped partner chains,
`pack_input="false"`, and `pack_separated="false"`. `sc_value` becomes
`rosetta_shape_complementarity`. It also retains `fa_rep` and `dG_separated` if
the score file includes them. A missing `sc_value` is reported as a failure,
never replaced by a geometric approximation. `rosetta_args` can supply a database
location. PDB adapters reject structures outside their format limits.

## Optional dependencies, runtime, and execution status

Missing executables, missing FreeSASA, command failures, and timeouts are recorded
as warnings and statuses without preventing geometry/confidence extraction.
Each operation records wall-clock seconds, including process startup; external
tool stdout and stderr are retained in logs. These wrappers do not install,
redistribute, or bundle external tools. The runtime report must include machine
and installation details; the recorded times alone do not establish throughput
on different hardware.

FreeSASA is MIT-licensed. FoldX and Rosetta require users to obtain an appropriate
license for their use. Check current license terms before VM execution or
redistribution. FoldX and Rosetta wrappers have not been executed locally unless
the validation report explicitly states otherwise.

Primary documentation:

- [FreeSASA Python classes](https://freesasa.github.io/python/classes.html)
- [Bondi van der Waals volumes and radii](https://doi.org/10.1021/j100785a001)
- [FreeSASA source and license](https://github.com/mittinatten/freesasa)
- [FoldX AnalyseComplex](https://foldxsuite.crg.eu/command/AnalyseComplex)
- [FoldX RepairPDB](https://foldxsuite.crg.eu/command/RepairPDB)
- [Rosetta InterfaceAnalyzer](https://docs.rosettacommons.org/docs/latest/application_documentation/analysis/interface-analyzer)
- [Rosetta InterfaceAnalyzerMover](https://docs.rosettacommons.org/docs/latest/scripting_documentation/RosettaScripts/Movers/movers_pages/analysis/InterfaceAnalyzerMover)
- [Rosetta licensing](https://rosettacommons.org/software/)
