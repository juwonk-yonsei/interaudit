# interaudit 1.0.0

Copyright (c) 2026 Juwon Kang and Junjeong Choi

The software is distributed under the [MIT License](LICENSE). The license
does not grant rights to third-party source datasets. See the
[source list](data/external/SOURCES.txt) and
[Supplementary Methods S4](reports/supplementary_information_NARGAB.md)
for inputs and access information.

## Scope of the software archive

`MANIFEST.sha256` identifies the files shared with Supplementary Software S1.
Run `sha256sum --check MANIFEST.sha256` from a fresh checkout **before**
regenerating outputs. `python scripts/n38_artwork.py` recreates the print
layouts in `submission/artwork/` directly from the archived results.
Run `scripts/n35_make_figures.py` in a scratch copy: it overwrites the
print PDFs in `figures/` with working plots.

The `n07` and `n32` matrix bundles are not distributed with this software
or its Zenodo archive. The `n40` skip message refers to an upstream input,
not a download provided by this release. Only rerunning that optional
block requires the original `n07` bundle. Use the archived
`results/n40/part1b_C_n07_*.csv` to reproduce the displays.

The protocols are preserved verbatim. “Reviewer #2” in the Step 1 protocol
refers to internal review during study development, not a journal decision.
Supplementary Table S4 records deviations and subsequent analyses.
