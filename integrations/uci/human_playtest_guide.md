# MOSAIC v1.0.0 — Human Playtest Guide (BanksiaGUI)

This guide walks you step-by-step through setting up and playing your first interactive chess game against the frozen **MOSAIC v1.0.0** candidate using **BanksiaGUI** on Windows.

---

## 📋 Verified Prerequisites

- **BanksiaGUI Executable:** `D:\Programs\BanksiaGUI\BanksiaGui-0.58-win64\BanksiaGUI.exe`
- **MOSAIC Engine Launcher:** `D:\Projects\mosaic\integrations\uci\mosaic_uci.bat`
- **Python Runtime:** `D:\Projects\mosaic\.venv\Scripts\python.exe`
- **Model Checkpoint:** `D:\Projects\mosaic\dist\protected_staging\mosaic_v1_model.pt`

---

## Step 1: Launch BanksiaGUI

1. Open File Explorer and navigate to:
   `D:\Programs\BanksiaGUI\BanksiaGui-0.58-win64\`
2. Double-click `BanksiaGUI.exe`.
3. The main chessboard window will open.

---

## Step 2: Register MOSAIC as a UCI Engine

You can add MOSAIC via Drag-and-Drop or through the Settings menu:

### Option A: Drag and Drop (Fastest)
1. In File Explorer, open `D:\Projects\mosaic\integrations\uci\`.
2. Drag `mosaic_uci.bat` directly into the BanksiaGUI board window.
3. BanksiaGUI will automatically query the engine via UCI handshake (`uci` / `isready`) and register **MOSAIC v1.0.0**.

### Option B: Manual Menu Configuration
1. In BanksiaGUI, click **File → Settings** in the top menu (or press `Ctrl+E`).
2. Click the **Engines** tab.
3. Click the **“➕”** (Add Engine) button at the top right.
4. Click **Browse…** next to **Engine file**.
5. Navigate to `D:\Projects\mosaic\integrations\uci\` and select `mosaic_uci.bat`.
6. BanksiaGUI will auto-fill:
   - **Name:** `MOSAIC v1.0.0`
   - **Protocol:** `UCI`
   - **Author:** `MOSAIC Research Team`
7. Click **OK** to save.

---

## Step 3: Start a Human vs. MOSAIC Game

1. In the top toolbar, click **Game → New game** (or press `Ctrl+N`).
2. In the New Game dialog:
   - **White:** Select **Human** (if you want to play as White) OR select **MOSAIC v1.0.0** (if you want MOSAIC to play as White).
   - **Black:** Select **MOSAIC v1.0.0** (or **Human**).
3. **Time Control:**
   - Under Time Control, you can select any standard time control (e.g. `5 minutes + 3 seconds`, `10 minutes`, or `Untimed / Classical`).
   - *Note:* Because MOSAIC evaluates positions on CPU in ~25–35 ms, it moves almost instantaneously regardless of time control.
4. Click **OK** (or **Start**) to begin the match.

---

## Step 4: Playing the Game

- When it is your turn, make moves on the board by clicking and dragging pieces.
- When it is MOSAIC's turn, you will see its evaluation in the engine info panel:
  - Depth: `1` (reflecting MOSAIC's 0-ply policy-value architecture)
  - Time: ~`30 ms`
  - PV: the selected move
- MOSAIC will automatically execute its move on the board.

---

## Step 5: Save and Export the PGN

1. When the game finishes (or at any point during play):
2. Click **File → Save game as…** (or **Game → Export PGN**).
3. Choose a destination file, for example:
   `D:\Projects\mosaic\integrations\uci\human_game_001.pgn`
4. Click **Save**.
5. You can reopen this PGN at any time using **File → Open PGN** to replay and analyze the moves.

---

## Step 6: Troubleshooting & Locating Logs

If the engine fails to respond or shows an error in the GUI:
1. Inspect the dedicated UCI log file:
   `D:\Projects\mosaic\integrations\uci\mosaic_uci.log`
2. All exceptions, board FENs, and move evaluation traces are timestamped here.
3. Common issues:
   - *Engine doesn't respond:* Verify that `.venv` exists at `D:\Projects\mosaic\.venv`. The batch file `mosaic_uci.bat` automatically points to `.venv\Scripts\python.exe`.
   - *Illegal move message:* The UCI adapter contains an automatic fallback to ensure only moves present in `board.legal_moves` are transmitted to the GUI.

---

## Step 7: Submitting Games for Subsequent MOSAIC Analysis

To include your human playtest games in MOSAIC research analysis (e.g., behavioral divergence tracking or failure attribution):
1. Place completed PGN files in `D:\Projects\mosaic\integrations\uci\`.
2. Do not modify the original game record headers.
3. Upcoming MOSAIC Prime research experiments (EXP-030 and EXP-031) can ingest these PGNs directly for human-alignment benchmarking.
