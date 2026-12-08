# OrthoScan AI — Project Stage-I Report

- `OrthoScan_Stage-I_Report.pdf` — the compiled report (83 pages), in the format of the college Stage-I template
  (`template_original/stage1_template.tex`, `Report-Stage-I.pdf`) of Pune Vidyarthi Griha's College of Engineering
  and Shrikrushna S. Dhamankar Institute of Management (PVGCOE & SSDIOM), Nashik, with the college logo.
- `OrthoScan_Stage-I_Report.docx` — the same report as an editable Word document (71 pages in Word).
- `OrthoScan_Stage-I_Report_latex_source.zip` — LaTeX source as a single file (`OrthoScan_Stage-I_Report.tex`) with
  `references.bib` and `assets/`; build with `pdflatex`, `bibtex`, `pdflatex` twice. The modular sources (one file per
  chapter) are in `report/` (`main.tex` and `report/parts/`), built with `bash build.sh`.

Chapters: 1 Introduction, 2 Literature Survey, 3 Research Overview and Problem Statement, 4 Software Development
Life Cycle, 5 Design and Modeling (DFD and UML diagrams drawn in TikZ), 6 Project Plan, 7 Project Implementation,
8 Software Testing (tests, results, screenshots), 9 Conclusion and Future Scope, References.

## Blanks to fill in
All at the top of `report/main.tex` (in Word: type over `____________`):

| Macro | Currently | Replace with |
|---|---|---|
| `\prnPoddar`, `\prnShinde`, `\prnKamble`, `\prnSonar` | blank line | each student's PRN |
| `\hodname` | blank line | Head of Department's name |

Also confirm in `report/parts/front.tex`:
- the **Principal's name** (Dr. M. V. Bhalerao) — taken from the college template, not checked;
- the **project guide** on the title page and certificate (Prof. Pradeep Patil);
- the Gantt-chart dates in Chapter 6 (approximate: the project plan, not a record of dated work).

Student names are printed as supplied. After editing the Word file, refresh its INDEX and page numbers: right-click
the INDEX → *Update Field* → *Update entire table*.

## Sources of content
- All numbers come from the verified research paper and its saved experiment outputs
  (`03_experiments/results/`); the knee, spine, robustness, explanation and latency results are the paper's.
- KLOC (15.14) was measured from the repository; the automated tests (46 passed, 1 skipped) are a real `pytest` run
  on the project code.
- Screenshots (Section 8.5) were taken from the running system.
- References are the DOI-verified bibliography of the research paper plus the clinical standards.

## Rebuild the Word version
```
python E:\Reaserch_Paper_work\_tools\tex2docx.py
powershell -ExecutionPolicy Bypass -File E:\Reaserch_Paper_work\_tools\word_update.ps1 <docx path> <pdf path>
```
The converter is purpose-built for this report's LaTeX subset; it reads cross-reference and citation numbers from
`report/main.aux` and `main.bbl`, so build the LaTeX first. Intermediate files are in `report/docx_build/`. The LaTeX
PDF and the Word file have the same content; page numbers differ (83 against 71 pages) because Word and LaTeX lay out
text differently.
