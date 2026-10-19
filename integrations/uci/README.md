# MOSAIC v1.0.0 — Universal Chess Interface (UCI) Integration

This directory provides the official Universal Chess Interface (UCI) protocol adapter for the certified **MOSAIC v1.0.0** chess intelligence.

It enables interactive human-versus-agent play, computer-versus-computer matches, and automated testing inside standard open-source desktop chess GUIs (specifically **BanksiaGUI**, as well as Arena, Cutechess, and Scid vs PC).

---

## 📁 Directory Structure

```
D:\Projects\mosaic\integrations\uci\
├── mosaic_uci.py               # Standalone UCI protocol adapter
├── mosaic_uci.bat              # Windows launcher script for GUI registration
├── mosaic_uci.log              # Diagnostic and exception log (stderr isolated)
├── requirements-integration.txt# Minimal runtime dependencies
├── human_playtest_guide.md     # Step-by-step guide for personal play in BanksiaGUI
├── runtime_report.md           # Latency, memory, and performance profile
├── known_limitations.md        # Technical and protocol boundaries
├── integration_test_results.json # Verified automated test suite results
├── playtest_game_001.pgn       # Certified 40-ply interactive playtest match
├── CHECKSUMS.sha256            # Cryptographic checksums of integration artifacts
└── tests/
    ├── test_protocol.py        # UCI protocol conformance suite (8 tests)
    ├── test_chess_correctness.py # Chess rules & legality suite (10 tests)
    ├── test_regression.py      # Equivalence & determinism suite (2 tests)
    ├── run_all_integration_tests.py # Master runner and benchmark profiler
    ├── simulate_human_game.py  # Interactive game simulation and PGN verification
    └── verify_loaders.py       # Engine source loader verification
```

---

## ⚡ Quickstart

### 1. Test via Command Line
Run the interactive UCI adapter directly in PowerShell or Command Prompt:

```powershell
D:\Projects\mosaic\.venv\Scripts\python D:\Projects\mosaic\integrations\uci\mosaic_uci.py
```
Or simply use the batch script:
```powershell
D:\Projects\mosaic\integrations\uci\mosaic_uci.bat
```

Type standard UCI commands:
```
uci
isready
position startpos
go
quit
```

### 2. Register in BanksiaGUI
BanksiaGUI is installed at:
`D:\Programs\BanksiaGUI\BanksiaGui-0.58-win64\BanksiaGUI.exe`

To register MOSAIC Prime (Recommended):
1. Open **BanksiaGUI**.
2. Go to **File → Settings → Engines** (or press `Ctrl+E`).
3. Click the **“➕”** (Add Engine) button.
4. In the **"Engine file"** browse field, select:
   `D:\Projects\mosaic\integrations\uci\mosaic_prime_uci.bat`
5. Click **OK**. BanksiaGUI will perform the `uci` handshake and register **MOSAIC Prime v1.0.0**.

*(Note: To register the legacy frozen v1.0.0 0-ply baseline, select `mosaic_uci.bat` instead.)*

See `human_playtest_guide.md` for a complete walkthrough of setting up your first match, selecting sides, time controls, and saving PGNs.

---

## 🛡️ Guarantees & Non-Negotiables

1. **Byte-for-Byte Checkpoint Preservation:**
   Uses the certified TorchScript model (`mosaic_v1_model.pt`, SHA-256: `ad4e52fb94...`) or official release (`MOSAIC-v1.0.0.pt`, SHA-256: `77f534ce...`). No retraining, quantization, or weights modification.
2. **Zero External Fallbacks:**
   MOSAIC does not invoke Stockfish, Lc0, or any external engine for move generation or fallback.
3. **Strict Protocol Cleanliness:**
   `stdout` is strictly reserved for UCI protocol tokens. All diagnostics, performance metrics, and exceptions are piped to `stderr` and `mosaic_uci.log`.
4. **100% Legal Move Selection:**
   Every emitted move is validated against `board.legal_moves`. Terminal states emit `bestmove (none)`.
