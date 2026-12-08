# OrthoScan AI — Project Log Book (3 Aug – 10 Dec 2026)

- `OrthoScan_Project_Log_Book.docx` is the editable log book, built on the college's own blank form
  (`template/ProjectLogBook_college_form.docx`, a copy of `01_synopsis/ProjectLogBook.docx`). It keeps the
  form's college header, wording, cover layout and its five log columns (Sr. No., Date, Work Done / Task
  Description, Remarks / Issues, Guide's Signature). Contents, 7 pages:
  1. cover page: title, guide, four group members with Roll No. / PRN left blank, instructions;
  2. project details, planned phases (from the Stage-I report, Chapter 6) and the yellow note for the team;
  3. weekly progress log, Sheets 1–3: 19 weekly entries (Week 11 is split into 15 Oct and 16 Oct), the rest of
     Sheet 3 blank;
  4. Sheet 4: blank, as in the college form, for sessions after 10 Dec 2026 (Stage-II);
  5. certificate page for the Project Guide and the Head of Department.
- `OrthoScan_Project_Log_Book.pdf` is the same log book exported from Word.
- `make_log_book.py` rebuilds the .docx; `template/` holds the college form it is built on.

## Before printing: check the yellow entries
**Yellow text is a draft, not a record.** Nothing on the project drive records what the team did in weeks 1–4,
6, 7, 9, 10, 12, 17 and 19. Those entries were written from the project plan (Stage-I report, Chapter 6: literature
survey and synopsis, requirement analysis and design, backend and web application, testing and reports) and
spread over the weeks.

For each yellow entry:
1. Correct it to what the team actually did that week (meetings with the guide, review dates, who did what).
2. Remove the highlight (Home → Text Highlight Color → No Color).

Then delete the yellow note and, if the guide does not want it, the planned-phases table on page 2, and have the
guide sign each row. Guide's remarks, signatures, Roll No. / PRNs and the HoD name are left blank for handwriting.

## What is dated evidence (plain text) and what is plan (yellow)
Plain entries (9 rows entirely plain, plus the plain part of week 19), each backed by a dated record:

| Week / date | Evidence |
|---|---|
| Wk 5 (5 Sep) | Document metadata: Review-I slides (14 slides, created 5 Sep 2026), synopsis .docx (internal file dates 5 Sep 2026), project log book and student-undertaking forms (created 5 Sep 2026). File metadata only. |
| Wk 8 (22 Sep) | Git commit `9c9fbc7`, 22 Sep 2026 23:18, repository `scoliosis-oa-classification` (65 files, 12,565 lines). |
| Wk 11 (15 Oct, 16 Oct) | `PROGRESS.md` entries of 15 and 16 Oct; Colab timestamps in `03_experiments/results/run_all.log` (15–16 Oct); `06_review_log/` rounds 1–2; `05_plagiarism_reports/` self-check (16 Oct). |
| Wk 13 (30 Oct) | `PROGRESS.md` entries of 30 Oct (submission version, author block, affiliation, venue advice). |
| Wk 14 (7 Nov) | File dates only: `FINAL_PAPER/` and `04_drafts/v1/main.tex` rebuilt 7 Nov 2026 20:03–20:14, author block now lists Prof. Pradeep Patil. `PROGRESS.md` has no entry for this day. |
| Wk 15 (15 Nov) | File dates only: `03_experiments/results/e11_knee_v2/` (6 runs) and `e12_knee_selection/report.json` saved 15 Nov 2026 20:12; repository file `PAPER_COMPLIANCE.md` dated 15 Nov. |
| Wk 16 (16 Nov) | Git commits `c90a960` (11:26) and `93431aa` (15:04), 16 Nov 2026. |
| Wk 18 (6 Dec) | `PROGRESS.md` entries of 6 Dec; Stage-I report files in `10_college_report/` dated 6 Dec 2026. |
| Wk 19 (8 Dec) | This log book itself (generated 8 Dec 2026). The rest of week 19 is yellow. |

The Remarks / Issues column holds only issues that `PROGRESS.md` records (for example the unreachable AASCE
dataset, the Colab session limits, the unchosen venue); it is blank for yellow entries.

Limits of the evidence: the repository has three commits only (22 Sep, 16 Nov twice), so nothing is recorded for
Aug–mid-Sep or for the weeks without a dated entry; file dates and document metadata show when a file was saved, not
who worked on it. The synopsis was not dated ~10 Oct as first assumed: its internal file dates are 5 Sep 2026, and
`PROGRESS.md` (15 Oct) only records when it was copied into the research folder.

## Rebuild
```
python -I -X utf8 12_log_book/make_log_book.py
powershell -ExecutionPolicy Bypass -File _tools/word_update.ps1 -Docx <full path to the .docx> -Pdf <full path to the .pdf>
```
Rebuilding overwrites any edits made in Word, so edit the entries in the script (list `E` and `SHEET_SPLIT`) if you
want to rebuild. Entry kind `D` = yellow draft, `R` = dated record.
