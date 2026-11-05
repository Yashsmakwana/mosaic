# MOSAIC EXP-035: Adversarial Stress Test & Failure Taxonomy Report

**Audit Date:** 2026-10-19  
**Test Suite:** 24 Adversarial Stress Positions across 12 Vulnerability Categories  
**Candidate Arm_I Success Rate:** 12/24 (50.0%)  
**Baseline Arm_A Success Rate:** 8/24 (33.3%)  
**Empirical Gain:** +16.7%  

## Category Breakdown

| Category | Position | Candidate Move | Cand Pass | Baseline Move | Base Pass |
| :--- | :--- | :---: | :---: | :---: | :---: |
| immediate_mate_in_1 | ADV_M1_01 | f3f7 | PASS | f3f7 | PASS |
| immediate_mate_in_1 | ADV_M1_02 | d1d8 | PASS | d1d8 | PASS |
| defend_against_mate | ADV_DEF_01 | d8h4 | FAIL | d8h4 | FAIL |
| defend_against_mate | ADV_DEF_02 | f7f5 | FAIL | b2b8 | FAIL |
| quiet_threats | ADV_QUIET_01 | b2b3 | FAIL | b2b3 | FAIL |
| quiet_threats | ADV_QUIET_02 | b2b3 | FAIL | c4a6 | FAIL |
| sound_sacrifices | ADV_SAC_S_01 | b3b8 | PASS | b3b7 | FAIL |
| sound_sacrifices | ADV_SAC_S_02 | c1c8 | PASS | c1c8 | PASS |
| unsound_sacrifices | ADV_SAC_U_01 | f3e5 | FAIL | f3e5 | FAIL |
| unsound_sacrifices | ADV_SAC_U_02 | c7c5 | FAIL | c7c5 | FAIL |
| deep_refutations | ADV_DEEP_01 | c4c5 | FAIL | d1a4 | FAIL |
| deep_refutations | ADV_DEEP_02 | d3d4 | FAIL | d3d4 | FAIL |
| zugzwang_endgames | ADV_ZUG_01 | e1d1 | FAIL | e1d1 | FAIL |
| zugzwang_endgames | ADV_ZUG_02 | e2e3 | PASS | e2d3 | PASS |
| repetition_avoidance | ADV_REP_01 | f3e5 | FAIL | f3e5 | FAIL |
| repetition_avoidance | ADV_REP_02 | d4e2 | FAIL | d4e2 | FAIL |
| candidate_omission | ADV_OMIT_01 | c4d5 | PASS | c3d5 | FAIL |
| candidate_omission | ADV_OMIT_02 | e1g1 | PASS | h2h4 | FAIL |
| eval_disagreements | ADV_DISAGREE_01 | f3f7 | PASS | f3f7 | PASS |
| eval_disagreements | ADV_DISAGREE_02 | f8b4 | FAIL | f8b4 | FAIL |
| cancellation_stress | ADV_CANCEL_01 | f3f7 | PASS | f3f7 | PASS |
| cancellation_stress | ADV_CANCEL_02 | b3b8 | PASS | c2c4 | FAIL |
| diversity_traps | ADV_DIV_01 | f3f7 | PASS | f3f7 | PASS |
| diversity_traps | ADV_DIV_02 | d1d8 | PASS | d1d8 | PASS |
