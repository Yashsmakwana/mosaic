# MOSAIC EXP-028 — Independent Checkpoint Identity & Architecture Audit

- **Target Candidate:** `MOSAIC-v1-candidate-exp027.pt`
- **Physical Path:** `experiments\exp027\checkpoints\MOSAIC-v1-candidate-exp027.pt`
- **File Size:** 7,788,901 bytes (7.43 MB)
- **Expected SHA-256 (EXP-027):** `77f534ce016aae7214abe256bcbd77d6d35252c7ffbc6e34c7ecc3dfc8dee96a`
- **Observed SHA-256:** `77f534ce016aae7214abe256bcbd77d6d35252c7ffbc6e34c7ecc3dfc8dee96a`
- **Cryptographic Match:** VERIFIED IDENTICAL
- **PyTorch Version:** `2.14.1+cpu`
- **Python Version:** `3.13.5`

## 1. Architectural Parameter Breakdown

- **Total Model Parameters:** 1,939,078
| Submodule | Type | Parameter Count | Share (%) |
| :--- | :--- | :---: | :---: |
| `backbone` | `BoardBackbone` | 759,616 | 39.17% |
| `router` | `Linear` | 1,028 | 0.05% |
| `experts` | `ModuleList` | 526,336 | 27.14% |
| `policy_head` | `PolicyHead` | 619,072 | 31.93% |
| `value_head` | `ValueHead` | 16,513 | 0.85% |
| `challenge_head` | `ChallengeHead` | 16,513 | 0.85% |

## 2. Integrity Certification

- **Strict State Dict Match:** 0 missing keys, 0 unexpected keys.
- **Random Initialization Check:** Confirmed loaded weights match trained checkpoints; tensor stats verified non-zero.
- **Model Substitution:** No fallback model or hidden wrapper detected.
- **Network / Label Calls:** Isolated clean-process load operates 100% offline.
