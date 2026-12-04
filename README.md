# EE5438 Group 12 — Technical Report (final build)

**Project:** Research on Low-cost IMU Time-series Vibration Event
Classification Based on Lightweight Deep Learning
**Course:** EE5438 Applied Deep Learning, City University of Hong Kong
**Project type:** Type 2 — *Beat the Classics* (implement a DL method, compare
to a non-DL baseline)
**Compiled length:** 42 pages (body 35; cover, references and appendices 7)

---

## 1. Build

The report uses a classic `thebibliography` environment, so **no Biber backend
is required**.

**Overleaf (recommended):** upload the whole folder, set Compiler: **pdfLaTeX**
(no Biber backend required), then Recompile twice.

**Local:**

```bash
pdflatex technicalReport.tex
pdflatex technicalReport.tex
```

Run twice so cross-references, citations and figure references resolve.

---

## 2. Files

```
technicalReport.tex            main file: preamble, \input order
technicalReportStyle.tex       page geometry, title block, headers, listing styles
sections/00_abstract.tex        abstract
sections/01_introduction.tex   background, related work, problem, objectives
sections/02_definitions.tex    acronyms, symbols, class semantics, metrics
sections/03_dataset.tex        source data, split, simulator, frequency, corruption
sections/04_methods.tex         baselines, four architectures, ablation, fusion, loss
sections/05_setup.tex          environment, hyper-parameters, statistics, deployment
sections/06_results.tex         ten result subsections and result tables/figures
sections/07_discussion.tex      findings, type-2 reading, mechanism, limits
sections/08_conclusion.tex      conclusion + future work
sections/references.tex         thebibliography (12 entries; no .bib compile)
sections/appendixA_contributions.tex   REQUIRED: per-member contributions
sections/appendixB_code.tex            notebook section map (full source in the Jupyter notebook)
sections/appendixC_reproducibility.tex manifest + proposal-vs-final deviations
code/                            excerpt extracts backing the two inline code listings in Section 3; the complete implementation is the accompanying notebook
figures/                        selected result figures and the university logo
references.bib                  backup bibliography source (not compiled)
```

---

## 3. Division of labour

The final, three-dimensional division (experiment/code, report writing,
presentation) is fixed in **Appendix A**, Table 24:

| Member | Report sections |
|---|---|
| YANG Jiayi | Abstract, §1 Introduction, §7 Discussion, §8 Conclusion; full-text integration; INT8 PTQ; deck and demo-video production |
| YAO Liyun | §3 Dataset, §5 Experimental Setup, Appendix C |
| HAN Qiuchi | §2 Definitions; §6 Results (jointly with LIN Hanwen) |
| CHEUNG YuetLam | §4 Methods (full chapter) |
| LIN Hanwen | §6 Results (jointly with HAN Qiuchi); all result figures and tables |

The single joint chapter is §6; every other section has one responsible
member. Every member narrates one part of the demo video: Part 1 CHEUNG,
Part 2 YANG, Part 3 LIN, Part 4 YAO, Part 5 HAN.

---

## 4. Claim discipline (grading red lines)

1. **Never write that DL beats the baseline on clean data.** The random forest
   is the strongest clean-test model; the DL advantage exists only under
   additive/composite corruption.
2. **The spectral-branch claim rests on the ablation (Table 23).** The evidence
   is model-dependent; do not claim a general clean-set benefit from the branch.
3. **McNemar covers the clean condition only.** Robustness differences are
   descriptive; §5.3 and §7.5 state this explicitly.
4. **Proposal vs final differences are declared in Table C.III** (4 models not
   3, AdamW not Adam, subject-disjoint split, 8 corruptions, INT8).
5. **Terminology:** *sudden overturning* (not "dumping"), *dilated temporal
   CNN (TCN)*, *low-frequency vibration*, *subject-disjoint*.

---

## 5. House style

- Third person, no contractions; one idea per paragraph.
- Every table and figure is referenced in the text; equations are numbered and
  referenced.
- Citation style: numeric; add entries to `sections/references.tex`.
- Avoid *novel*, *state of the art*, *surpass* unless the measurement supports
  them (this project type does not require them).

## 6. Pre-submission checklist

- [ ] `pdflatex` runs clean; no `??` references, no `Citation undefined`
- [x] Appendix A has all five members: student ID, responsibilities, tasks, outcomes
- [ ] numbers in Tables 14–23 match the final notebook run
- [ ] no grey placeholder frames; all figures resolve
