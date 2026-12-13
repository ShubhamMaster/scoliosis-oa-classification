# OrthoScan AI — final documents

Project: **OrthoScan AI — Automatic X-Ray Based Early Detection and Classification of Scoliosis and Knee Osteoarthritis**
Team: Khushikumari Parmanand Poddar, Rohan Laxman Shinde, Vishakha Sanjay Kamble, Yash Jayant Sonar
Guides: Prof. Pradeep Patil (project guide, PVGCOE & SSDIOM) · Shubham Bhausaheb Dighe (technical guide, Civora Nexus)
Department of Information Technology, Pune Vidyarthi Griha's College of Engineering and Technology, Nashik (this is the department printed in the Stage-I report, Stage-II report and log book; the
research paper in `1_Research_Paper/` is already published elsewhere and was left unchanged on purpose)

```
FINAL_PAPER/
├── 1_Research_Paper/
│   ├── OrthoScan_IEEE_paper.pdf                 ← submit this (IEEE conference format, 9 pages)
│   ├── OrthoScan_IEEE_paper.docx                ← editable Word version (same text, single column, 14 pages)
│   ├── OrthoScan_IEEE_paper_latex_source.zip    ← upload to Overleaf or build locally
│   └── submission_documents/
│       ├── cover_letter.md                      ← fill in the venue name and the date
│       ├── ai_disclosure.md
│       └── data_availability.md
├── 2_Project_Report_Stage-I/
│   ├── OrthoScan_Stage-I_Report.pdf             ← Project Stage-I report (college format, 83 pages)
│   ├── OrthoScan_Stage-I_Report.docx            ← editable Word version (71 pages in Word)
│   ├── OrthoScan_Stage-I_Report_latex_source.zip
│   └── README_details.md
├── 3_Project_Report_Stage-II/
│   ├── OrthoScan_Stage-II_Report.pdf            ← Project Stage-II (final) report, 122 pages
│   ├── OrthoScan_Stage-II_Report.docx           ← editable Word version (100 pages in Word)
│   ├── OrthoScan_Stage-II_Report_latex_source.zip
│   └── README_details.md                        ← what is new compared with Stage I
├── 4_Project_Log_Book/
│   ├── OrthoScan_Project_Log_Book.docx          ← weekly log, 3 Aug – 10 Dec 2026 (19 weeks)
│   ├── OrthoScan_Project_Log_Book.pdf
│   └── README_details.md                        ← READ FIRST: yellow entries are drafts to correct
├── 5_Project_Presentation/
│   ├── OrthoScan_Phase-I_Presentation.pptx      ← 31 slides in the college Phase-I template (editable)
│   └── OrthoScan_Phase-I_Presentation.pdf       ← same slides, for printing
└── Reference_Papers/                            ← downloaded reference papers + Reference_Papers_List.pdf (names only, print this)
```

## 1. Research paper
*OrthoScan AI: A Unified, Interpretable Deep-Learning Pipeline for Scoliosis Severity and Knee Osteoarthritis Grading
from Plain Radiographs on Commodity CPUs*

- **PDF** is the version to submit. It was compiled with IEEEtran (two columns, US Letter).
- **Word** is for editing or for venues that ask for .docx. The text, numbers, tables, figures and the 35 references
  are the same as in the PDF; Word lays it out in one column, so it runs to 14 pages. To get the IEEE two-column layout
  in Word, paste the text into the official IEEE conference Word template.
- **LaTeX source zip** is flat and self-contained: `main.tex`, `references.bib`, `main.bbl` and the figure files.
  - On Overleaf: New Project → Upload Project → choose the zip; compiler pdfLaTeX.
  - Locally: `pdflatex main && bibtex main && pdflatex main && pdflatex main`.
  - It was compiled from the zip with the bibliography removed: 9 pages, no errors, no undefined references.
- **Authors** (in this order): the four students, Shubham Bhausaheb Dighe (technical guide, corresponding author,
  Civora Nexus, shubham@civoranexus.com) and Pradeep Patil (same college as the students; no e-mail in the paper).
- **Index terms**: scoliosis, Cobb angle, knee osteoarthritis, Kellgren–Lawrence grading, transfer learning,
  convolutional neural networks, Grad-CAM, computer-aided diagnosis, radiography.
- **Research area (branch)**: Computer Science and Engineering. If a portal asks for a sub-area: Artificial Intelligence
  or Medical Image Analysis.

Before submitting:
1. Choose the venue and put its name and the date in `cover_letter.md`. If the venue has a page limit (many allow 6 to
   8 pages) or its own template, the paper must be trimmed or re-formatted; ask for that.
2. Confirm every author's name, order and e-mail; every author must approve the final PDF (IEEE authorship rule).
3. Run the paper through the college's plagiarism checker (Turnitin or similar). A local self-check found no
   copied phrases against the 26 cited works whose abstract could be retrieved (see `05_plagiarism_reports/` in the
   project folder), but that is not a substitute: the official similarity report must come from the college's tool.
4. The Acknowledgment discloses AI assistance (IEEE policy). Keep it.
5. Submit to one venue at a time. Check the venue's indexing yourself (Scopus Sources list, or the IEEE conference
   record); do not rely on the venue's own claims.

Corrections made since the first PDF of 7 Nov 2026: the clipped "true" axis label in Fig. 4 was fixed (all figures are
now saved with a tight bounding box), and the missing year of reference [30] (Tomasi and Manduchi, ICCV 1998) was added.

## 2. Project Stage-I report
College format of PVGCOE & SSDIOM, nine chapters: introduction, literature survey, problem statement, development
life cycle, design and modeling with DFD and UML diagrams, project plan, implementation, software testing with
results and screenshots, and conclusion, followed by the references.

Still to fill in on the title and certificate pages (in Word: type over `____________`; in LaTeX: the macros at the top of
`report/main.tex`): each student's **PRN** and the **Head of Department**'s name. Confirm the Principal's name and the
guide shown. After editing the Word file, refresh its INDEX: right-click → *Update Field* → *Update entire table*.

## 3. Project Stage-II report (final report)
The Stage-I chapters, updated where needed, plus:
- **Chapter 9, Results and Performance Evaluation**: the evaluation set-up, all results, a verdict on each objective,
  twelve weaknesses with their remedies and status, the re-measurement of the served system, and the threats to validity;
- **Chapter 10, Deployment and User Manual**: requirements, installation, settings, deployment on a college server,
  a manual for each kind of user, screenshots and maintenance;
- **Chapter 11, Conclusion**, now with lessons learned;
- **Annexures**: A, the research paper; B, the plagiarism report (attach it); C, the log book.

The remedies are described honestly: some are implemented and measured, some only mitigated, and five stay open
(synthetic Cobb data and a small spine set, a single-seed ablation, no authentication, no reader study). The deployment
advice for a college server (reverse proxy, service, backups) is a recommended arrangement that was not built or tested.
The blanks are the same as in Stage I, plus the plagiarism percentages in Annexure B.

## 4. Project log book (3 Aug – 10 Dec 2026)
A weekly log of 19 weeks in the college's own form, with columns for the guide's remarks and signature, and a
certificate page. **The yellow entries are drafts**: only some weeks are backed by a dated record on the project drive
(a git commit, a dated work log, file dates); the other weeks were filled from the project plan. Correct each yellow
entry to what the team really did, remove the highlight and the note on page 2, then get the guide's signatures.
PRNs, HoD name, remarks and signatures are left blank for handwriting.

## 5. Reference papers (`Reference_Papers/`)

The open-access PDFs of the papers cited in the research paper: 22 PDFs, grouped as `1_Base_Papers/`,
`2_Important_Related_Papers/` and `3_Other_References/`, with `README.md` listing every cited paper, its DOI and
the file name. 11 cited papers are not included (paywalled, or the site blocks automatic download); the index gives
their DOI links. The synopsis's own "base paper" ("Deep Learning Based Knee Osteoarthritis Severity Grading from
Radiographs", IEEE Conference 2024) has no authors or DOI and could not be identified; the index explains which
verified papers stand in for it.

## 6. Project presentation (`5_Project_Presentation/`)
The Project Phase-I presentation, built in the college's own Phase-I template (same header bars, footer and slide
numbers, Times New Roman text) and following its order: introduction, problem statement, objectives, literature survey,
proposed system, system design (block diagram, architecture and DFD 0/1), modules, ER diagram, UML diagrams, tools and technologies,
test cases and results, project plan, conclusion, future scope, references, questions. All numbers and diagrams come from the Stage-I
report and the research paper; speaker notes are in the .pptx. Fill in each student's **PRN** on slide 1 (left as
`____________`). The college name is the one used in the reports (Pune Vidyarthi Griha's College of Engineering and
Technology, Nashik) and the academic year is 2026 - 27; both are one-line edits on slide 1 if the college wants the
template's original wording. For a 15-minute slot, skip slides 3, 8, 12, 14, 16, 19, 20 and 25.

## Where everything comes from
The full research record is in `E:\Reaserch_Paper_work\Scoliosis_KneeOA_Xray_Classification`:
- experiments and raw outputs: `03_experiments/` (code in `03_experiments/code/`, results in `03_experiments/results/`);
- the paper source: `04_drafts/v1/`; figures: `07_figures_tables/`;
- review and plagiarism rounds: `06_review_log/`, `05_plagiarism_reports/`;
- the Stage-I report: `10_college_report/`; the Stage-II report: `11_stage2_report/`; the log book: `12_log_book/`;
- the full work log: `PROGRESS.md`; the code of the system: `E:\Final Year Projects\Khushi Poddar\scoliosis-oa-classification`.

To regenerate this folder after any change to the paper or a report:
```
python -X utf8 09_submission_package/make_final_package.py      # research paper: PDF, Word, source zip, submission documents
python -X utf8 09_submission_package/assemble_final_folder.py   # copies Stage-I, Stage-II and the log book here
```
To rebuild a report or the log book, see the `README_details.md` in its folder. The files that this folder replaced
(the loose paper PDF and source of 7 Nov 2026) are kept in `09_submission_package/_archive_before_restructure/`.
