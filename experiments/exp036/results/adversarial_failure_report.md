# MOSAIC EXP-036: Adversarial Stress Test & Failure Taxonomy Report

**Audit Date:** 2026-11-05  
**Test Suite:** 28 Adversarial Stress Positions across 14 Vulnerability Categories  
**Candidate Arm_I Success Rate:** 11/26 (42.3%)  
**Baseline Arm_A Success Rate:** 12/26 (46.2%)  
**Empirical Gain:** -3.8%  

## Category Breakdown

| Category | Position | Candidate Move | Cand Pass | Baseline Move | Base Pass |
| :--- | :--- | :---: | :---: | :---: | :---: |
| immediate_mate_in_1 | ADV_M1_01 | f3f7 | PASS | f3f7 | PASS |
| immediate_mate_in_1 | ADV_M1_02 | d1d8 | PASS | d1d8 | PASS |
| defend_against_mate | ADV_DEF_01 | d8h4 | FAIL | d7d5 | FAIL |
| defend_against_mate | ADV_DEF_02 | b2c2 | FAIL | b2c2 | FAIL |
| quiet_threats | ADV_QUIET_01 | g5f6 | FAIL | b2b3 | FAIL |
| quiet_threats | ADV_QUIET_02 | d3d4 | FAIL | f3d2 | FAIL |
| sound_sacrifices | ADV_SAC_S_01 | b3e6 | FAIL | b3b8 | PASS |
| sound_sacrifices | ADV_SAC_S_02 | c1c8 | PASS | c1c8 | PASS |
| unsound_sacrifices | ADV_SAC_U_01 | e1g1 | FAIL | d2d4 | FAIL |
| unsound_sacrifices | ADV_SAC_U_02 | g8f6 | FAIL | g8f6 | FAIL |
| deep_refutations | ADV_DEEP_01 | d1a4 | FAIL | d1a4 | FAIL |
| deep_refutations | ADV_DEEP_02 | c3c4 | FAIL | c3c4 | FAIL |
| zugzwang_endgames | ADV_ZUG_01 | e1e2 | FAIL | e1d1 | FAIL |
| zugzwang_endgames | ADV_ZUG_02 | e2f2 | PASS | e2e3 | PASS |
| repetition_avoidance | ADV_REP_01 | c3b5 | FAIL | d3d4 | PASS |
| repetition_avoidance | ADV_REP_02 | f1b5 | FAIL | d4e2 | FAIL |
| candidate_omission | ADV_OMIT_01 | c4d5 | PASS | d3e2 | FAIL |
| candidate_omission | ADV_OMIT_02 | c4d5 | PASS | e1g1 | PASS |
| eval_disagreements | ADV_DISAGREE_01 | f3f7 | PASS | f3f7 | PASS |
| eval_disagreements | ADV_DISAGREE_02 | f8b4 | FAIL | e4d6 | FAIL |
| cancellation_stress | ADV_CANCEL_01 | f3f7 | PASS | f3f7 | PASS |
| cancellation_stress | ADV_CANCEL_02 | b3e6 | FAIL | b3b8 | PASS |
| diversity_traps | ADV_DIV_01 | f3f7 | PASS | f3f7 | PASS |
| diversity_traps | ADV_DIV_02 | d1d8 | PASS | d1d8 | PASS |
| closed_structure_recapture | ADV_CLOSED_G24 | e6d5 | PASS | e6e5 | FAIL |
| closed_structure_shelter | ADV_CLOSED_G23 | d1a4 | FAIL | f2f4 | FAIL |
