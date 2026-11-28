# Synthetic test pack (v2): school + company standards

All fictional. Every value is invented and the correct answers are known.

## School (Riverside Grammar School)
Staff_Handbook.docx (+ _scan_mild, _scan_rough)         fees, complex leave table (merged 2-row header), grades, term dates
Annual_Budget_2026.pdf (+ _scan_mild, _scan_rough)      quarterly budget with totals, 35-row enrolment table across 2 pages

## Company standards (Halden Industrial Products)
HIP-STD-101_RevC.pdf (+ _scan_mild)                     hex bolt standard, numbered clauses, 2 spec tables, revision history, CURRENT
HIP-STD-101_RevB_SUPERSEDED.pdf                         older revision with different values (yield 600, zinc 8, no M20): must NOT be used for answers
HIP-STD-205_RevA.docx (+ _scan_rough)                   inspection procedure, sampling plan, defect classes (merged cells), cross-references
HIP-DS-310_CableGland.pdf (+ _scan_rough)               datasheet style, Min/Typ/Max columns with units and blank cells

## Checking
ground_truth/*.json     exact cell values of 15 tables
gold_questions.json     52 questions: school (26) + standards (26: lookups, revision traps, calculations, cross-document, must-refuse)
score_conversion.py     python3 score_conversion.py ground_truth converted
                        (v2 fixes a bug: a digital file's score could include text from its scan files)

Limits: synthetic scans are cleaner than real ones. They test the pipeline, not real OCR quality.
In the ground truth, +/- is written as "+/-" in headers and units use plain ASCII (um, N.m, MOhm, C).
Real documents will have symbols such as ±, µ, Ω, °; check how conversion handles them.
