# OrthoScan AI — Project Stage-II Report

- `OrthoScan_Stage-II_Report.pdf` is the compiled report (122 pages). It uses the same college format as the Stage-I
  report (PVGCOE & SSDIOM, Nashik).
- `OrthoScan_Stage-II_Report.docx` is the same report as an editable Word document (100 pages in Word). After any
  edit, right-click the INDEX and choose *Update Field* → *Update entire table*.
- `OrthoScan_Stage-II_Report_latex_source.zip` is the complete LaTeX source. Build it with `bash build.sh`, or upload
  the zip to Overleaf (compiler pdfLaTeX). It was compile-tested from the zip: 122 pages, no errors.

## What is new compared with Stage I
| Part | Content |
|---|---|
| Title page, abstract, Chapter 1 | "Stage II"; a paragraph that explains how Stage II completes Stage I; new chapter outline |
| Chapter 6 Project Plan | The Gantt chart now shows the Stage-II report as done and the reader study and hosting as still planned |
| Chapter 8 Software Testing | Test strategy, automated suite (46 passed, 1 skipped), test cases and a summary of outcomes; the experimental results moved to Chapter 9 |
| **Chapter 9 Results and Performance Evaluation** (new) | Evaluation set-up (data, ten experiments, metrics, compute); the results (knee, ablation, ensembles, spine, Cobb, router, robustness, explanations, refusal, latency); a verdict on each objective; **twelve weaknesses with their remedies and status**; the re-measurement of the served system; threats to validity |
| **Chapter 10 Deployment and User Manual** (new) | System requirements, installation, configuration settings, deployment on a college server, user manual (roles, analysing a radiograph, reading the report, refusals, history/dashboard/model page, administrator tasks), screenshots, maintenance |
| **Chapter 11 Conclusion** (updated) | Conclusion, lessons learned, future scope |
| **Annexure A** | The research paper (9 pages, as images) |
| **Annexure B** | Plagiarism report: attach the college's similarity report and fill in the table (a preliminary self-check is described) |
| **Annexure C** | Points to the project log book (a separate document) |

## Status of the remedies
Chapter 9 (Section "Weaknesses Found, Remedies and Their Effect") marks each weakness as *Implemented*, *Mitigated*,
*Not changed* or *Open*. Open items are the ones that need something the project did not have: real annotated
spine data, clinicians for a reader study, authentication and audit logging, hosting. Do not claim more than that
section does. The numbers of the served system (the validation-selected knee ensemble, the spinal-column locator,
the refusal checks) are those recorded in the code repository (`E:\Final Year Projects\Khushi Poddar\scoliosis-oa-classification`,
README and `PAPER_COMPLIANCE.md`); the numbers of the research paper come from `03_experiments/results/`.

## Blanks to fill in
The same as in Stage I: PRNs and the HoD name (macros at the top of `report/main.tex`, or type over `____________`
in Word); confirm the Principal's name and the guide on the title page. In Annexure B add the similarity percentages.

## How it is built
`report/parts_src/` holds the new chapters as written; `tools/assemble_stage2.py` turns them into `report/parts/`
(and re-applies the small Stage-II edits to chapters 1–7, `front.tex` and `main.tex` from the untouched Stage-I
sources in `../10_college_report`, so it can be re-run at any time).

```
python -X utf8 tools/assemble_stage2.py
cd report && bash build.sh && cd ..
python -X utf8 tools/make_tex2docx_stage2.py        # derives the Word converter from ..\..\_tools\tex2docx.py
python -X utf8 tools/tex2docx_stage2.py             # writes OrthoScan_Stage-II_Report.docx
powershell -ExecutionPolicy Bypass -File ..\..\_tools\update_docx_fields.ps1 OrthoScan_Stage-II_Report.docx
python -X utf8 tools/render_paper_pages.py ..\FINAL_PAPER\1_Research_Paper\OrthoScan_IEEE_paper.pdf   # only if the paper changed
python -X utf8 tools/package_stage2.py              # PDF + source zip (compile-tested)
```
`tools/split_ch8.py` is the one-off script that split the Stage-I testing chapter into Chapters 8, 9 and the screenshots.
The Word step needs Microsoft Word; it writes a `*.word_check.pdf` (kept in `report/docx_build/`) for visual checking.
