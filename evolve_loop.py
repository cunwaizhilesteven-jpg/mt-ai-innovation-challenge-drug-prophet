"""
DRUG PROPHET — Fully Autonomous Evolution Loop
===============================================
Single entry point. Runs forever without human input.

Layers:
  Layer 1 (always): Mechanical evolution — ratios, polynomials from top features
  Layer 2 (with key): Claude API — creative new strategies
  Layer 3 (always): Optuna — hyperparameter tuning on best strategies

Setup:
  1. pip install -r requirements.txt
  2. (optional) Set ANTHROPIC_API_KEY env var OR create .api_key file
  3. python evolve_loop.py
  4. Walk away. Check runs/mae_trend.png when you're back.

The loop:
  1. Evaluate all strategies (orchestrator)
  2. Mechanical evolution: create 1 new strategy from top features
  3. Every 5 rounds: Optuna tune current best strategy
  4. Every 10 rounds (with key): Claude API creates creative strategy
  5. Repeat until stopped or convergence
"""
import sys
import json
import subprocess
import time
import os
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).parent
RUNS_DIR = ROOT / 'runs'
STRATEGIES_DIR = ROOT / 'strategies'

# Configuration
MAX_HOURS = 8               # Run for this many hours
OPTUNA_EVERY = 5            # Re-tune hyperparams every N rounds
CLAUDE_EVERY = 10           # Call Claude API every N rounds (if key available)
OPTUNA_TRIALS = 30          # Trials per Optuna run
STALL_LIMIT = 999           # Never stop on stall (run until time limit)


def check_api_key():
    """Check if Claude API key is available."""
    if 'ANTHROPIC_API_KEY' in os.environ:
        return True
    if 'CLAUDE_API_KEY' in os.environ:
        return True
    key_file = ROOT / '.api_key'
    if key_file.exists():
        return True
    return False


def run_cmd(cmd, timeout=600):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True,
                            timeout=timeout, cwd=str(ROOT))
    except Exception as e:
        return None


def get_current_best():
    lb_path = RUNS_DIR / 'leaderboard.json'
    if not lb_path.exists():
        return None, 999
    try:
        lb = json.loads(lb_path.read_text())
        return lb.get('best_strategy_overall', 'unknown'), lb.get('best_mae_overall', 999)
    except Exception:
        return None, 999


def count_strategies():
    return len([p for p in STRATEGIES_DIR.glob('*.py')
                if not p.stem.startswith('_') and not p.stem.startswith('.')])


def print_header(text):
    ts = datetime.now().strftime('%H:%M:%S')
    print(f"\n{'='*55}")
    print(f"  [{ts}] {text}")
    print(f"{'='*55}")


def main():
    has_api = check_api_key()
    deadline = datetime.now() + __import__('datetime').timedelta(hours=MAX_HOURS)

    print("=" * 55)
    print("  DRUG PROPHET — Autonomous Evolution Loop")
    print(f"  Duration: {MAX_HOURS}h | Optuna every: {OPTUNA_EVERY}")
    print(f"  Claude API: {'ENABLED' if has_api else 'DISABLED (mechanical only)'}")
    print(f"  Started: {datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f"  Deadline: {deadline:%H:%M:%S}")
    print(f"  Strategies: {count_strategies()}")
    print("=" * 55)

    _, best_mae = get_current_best()
    best_mae = float(best_mae)
    stall_count = 0
    initial_mae = best_mae if best_mae < 900 else None

    r = 0
    while datetime.now() < deadline:
        r += 1
        remaining = (deadline - datetime.now()).total_seconds() / 3600
        round_start = time.time()

        # ── Step 1: Evaluate all strategies ──
        print_header(f"Round {r} ({remaining:.1f}h left) — Evaluate")
        result = run_cmd("python orchestrator.py", timeout=600)
        if result:
            for line in result.stdout.split('\n'):
                if 'Best:' in line:
                    print(f"  {line.strip()}")

        # ── Check improvement ──
        _, current_mae = get_current_best()
        if current_mae < best_mae:
            delta = best_mae - current_mae
            print(f"  >> IMPROVED! {best_mae:.4f} → {current_mae:.4f} (Δ={delta:.4f})")
            best_mae = current_mae
            stall_count = 0
        else:
            stall_count += 1
            print(f"  No change for {stall_count} rounds. Best: {best_mae:.4f}")

        # ── Step 2: Mechanical evolution ──
        if stall_count < 10:  # Don't create more if heavily stalled
            print_header(f"Round {r} — Mechanical Evolution")
            run_cmd("python auto_evolve.py", timeout=120)

        # ── Step 3: Optuna tuning (every N rounds) ──
        if r % OPTUNA_EVERY == 0:
            best_name, _ = get_current_best()
            if best_name:
                print_header(f"Round {r} — Optuna ({OPTUNA_TRIALS} trials on {best_name})")
                run_cmd(f"python models/optuna_tuner.py --strategy {best_name} --trials {OPTUNA_TRIALS}",
                       timeout=600)

        # ── Step 4: Claude API (every N rounds, if key available) ──
        if has_api and r % CLAUDE_EVERY == 0:
            print_header(f"Round {r} — Claude Creative Evolution")
            run_cmd("python auto_evolve_claude.py", timeout=120)

        # ── Step 5: Stall check ──
        if stall_count >= STALL_LIMIT:
            print(f"\n  *** STALLED: {stall_count} rounds without improvement ***")
            if has_api:
                print("  Forcing Claude creative round...")
                run_cmd("python auto_evolve_claude.py", timeout=120)
                stall_count = 10  # Reset partially
            else:
                print(f"  Best MAE achieved: {best_mae:.4f}")
                print(f"  To break through the plateau, set ANTHROPIC_API_KEY and restart.")

        # ── Status ──
        elapsed = time.time() - round_start
        print(f"\n  [Round {r} done in {elapsed:.0f}s | {count_strategies()} strategies | "
              f"Best MAE: {best_mae:.4f}]")

    elapsed = (datetime.now() - (deadline - __import__('datetime').timedelta(hours=MAX_HOURS))).total_seconds() / 3600
    print("\n" + "=" * 55)
    print("  EVOLUTION COMPLETE")
    print(f"  Ran: {elapsed:.1f}h | Rounds: {r}")
    if initial_mae:
        print(f"  Start MAE: {initial_mae:.4f}")
    print(f"  Final MAE: {best_mae:.4f}")
    print(f"  Strategies: {count_strategies()}")
    print(f"  Finished: {datetime.now():%Y-%m-%d %H:%M:%S}")
    print("  Check: runs/mae_trend.png")
    print("=" * 55)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nStopped by user.")
        _, best = get_current_best()
        print(f"Final best MAE: {best:.4f}")
