# Assignment 3 report

The final report is `NNs_A3_Report.pdf` (30 pages). The English LaTeX source follows the A1/A2
report organization: `main.tex` controls document order, and `preamble.tex` controls formatting.

- `frontmatter/cover.tex`: title and team; `abstract.tex`: findings and experimental evidence.
- `sections/01`–`03`: problem, dataset/EDA, preparation and split integrity.
- `sections/04`–`07`: pipeline, model architectures, losses and evaluation protocol.
- `sections/08`–`13`: curves, main/per-class results, examples, compute, errors and ablations.
- `sections/14`–`16`: limitations, conclusion and reproducibility.
- `backmatter/references.tex`: 17 references, all cited in the text and ordered by first use; `ai_usage.tex`: AI disclosure;
  `appendices.tex`: individual runs, reference-only results, extra curves, reconstruction commands and the member workload table (Appendix D).
- `assets/`: local logo, class-distribution EDA, regenerated English plots from saved histories,
  tokenizer-summary and confusion-matrix plots, letterboxed training inputs and a qualitative panel.
  `overall_pipeline.pdf` is the vector pipeline diagram. `dataset_native_examples.jpg` adds one
  native image/title pair per class to the data section; `dataset_native_examples.csv` records the
  item IDs, source image paths and training split. Each is the first item ID within its class.
  The panel uses the first item in each of four saved matched-analysis groups: image rescue,
  text rescue, all wrong, both unimodal predictions correct but fusion wrong. Item IDs and full
  titles are displayed. Images are credited to Amazon.com under CC BY 4.0.

The report describes experiment snapshot `ef95456`, using the three-seed CUDA comparison.
Metrics were cross-checked against individual saved JSONs and the fixed manifests; this report-writing
pass did not rerun training or independently evaluate newly downloaded checkpoints. Text seed-42
hardware provenance is inferred in the experiment records. The dataset approval record remains
pending in the repository. Nguyễn Nhật Nam reviewed the report and requested final formatting on
2 December 2026. This report review is separate from the instructor dataset decision. The original
M1 proposal and approval record are preserved.

## Build

From `reports/a3/`:

```bash
tectonic main.tex
cp main.pdf NNs_A3_Report.pdf
```

From the repository root:

```bash
tectonic --outdir reports/a3 reports/a3/main.tex
cp reports/a3/main.pdf reports/a3/NNs_A3_Report.pdf
```

Times New Roman is used when installed, otherwise TeX Gyre Termes. All report assets are local;
checkpoint files are unnecessary for compilation. Intermediate `main.pdf` and TeX logs are ignored.
The LMS submission filename is `NNs_A3_Report.pdf`. The earlier
`NNs_A3_Report_Draft.pdf` is retained as the reviewed copy; use the final PDF for submission.
