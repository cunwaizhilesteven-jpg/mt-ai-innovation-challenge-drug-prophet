"""Monitor script — run in a separate terminal to watch evolution progress.

Usage:
    python monitor.py

Shows live status. Open runs/best_mae.txt for the magic number.
"""
import time, json, subprocess, sys
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).parent
RUNS_DIR = ROOT / 'runs'


def get_best():
    lb = json.loads(open(RUNS_DIR / 'leaderboard.json').read())
    return lb['best_mae_overall'], lb['best_strategy_overall'], len(lb['history'])


def update_status(msg, cycle):
    best_mae, best_name, runs = get_best()
    now = datetime.now().strftime('%H:%M:%S')
    line = f"[{now}] Cycle {cycle:>3} | MAE={best_mae:.4f} | {best_name:<35s} | {msg}"
    print(line)
    sys.stdout.flush()
    # Also write to status file
    (RUNS_DIR / 'monitor_status.txt').write_text(
        f"Time: {now}\nCycle: {cycle}\nMAE: {best_mae:.4f}\nStrategy: {best_name}\nStatus: {msg}\nRuns: {runs}\n"
    )


def main():
    print("=" * 70)
    print("  DRUG PROPHET — Evolution Monitor")
    print("  Open runs/best_mae.txt or runs/mae_trend.png to check progress")
    print("=" * 70)

    last_mae, last_name, _ = get_best()
    update_status('Started', 0)

    for cycle in range(1, 200):
        time.sleep(300)  # 5 minutes
        try:
            current_mae, current_name, total_runs = get_best()

            if current_mae < last_mae - 0.005:
                delta = last_mae - current_mae
                update_status(f'BREAKTHROUGH -{delta:.4f}!', cycle)
                last_mae = current_mae
                subprocess.run([sys.executable, 'auto_evolve_claude.py'], timeout=120)

            elif cycle % 6 == 0:  # every 30 min
                update_status('Optuna+Claude running...', cycle)
                subprocess.run([sys.executable, 'models/optuna_tuner.py',
                              '--strategy', current_name, '--trials', '30'], timeout=600)
                subprocess.run([sys.executable, 'orchestrator.py'], timeout=600)
                subprocess.run([sys.executable, 'auto_evolve_claude.py'], timeout=120)
                current_mae, _, _ = get_best()
                if current_mae < last_mae:
                    last_mae = current_mae
                update_status('Optuna+Claude done', cycle)

            else:
                update_status('Watching...', cycle)

        except KeyboardInterrupt:
            print("\nStopped.")
            break
        except Exception as e:
            update_status(f'Error: {str(e)[:30]}', cycle)


if __name__ == '__main__':
    main()
