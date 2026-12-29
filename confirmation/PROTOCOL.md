# Confirmatory test: protocol (written 2026-12-27, before any fold was run)

Taken from Section 8-9 of Pilot_Experiment_Report_Seattle_2015.docx:
- Primary: Brier score, shrinkage Gaussian (`lowrank_gauss`) minus recalibrated direct classifier (`direct_cal`), wet onsets, 60 minutes.
- Secondary: 30 minutes; all wet windows.
- Evaluation: six two-month test folds over 2015, pooled; day-block bootstrap 95% CI.
- Success: the 95% CI of the pooled primary difference lies below zero.

Details the report left open, fixed here:
- Calibration block = the two months before the test block (cyclic; fold 1 uses Nov-Dec). Training = the other eight months. Fold 6 (Nov-Dec) is therefore the pilot split.
- 24 h embargo, extended out of rain, at every change of role, including training blocks that follow a test or calibration block.
- Reference profile, threshold, forecaster, error models and classifier are refitted in each fold with pilot settings. No tuning.
- 10,000 bootstrap resamples, seed 42; resampling unit is the calendar day of the forecast origin.
- Fold 6 generated the hypothesis, so the pooled result WITHOUT fold 6 is always reported next to the primary result.
- Reported whatever the outcome.
