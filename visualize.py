"""Visualization layer — auto-generated charts after each orchestrator run."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from config import RUNS_DIR

LEADERBOARD_FILE = RUNS_DIR / "leaderboard.json"


def update_trend_chart():
    """Read leaderboard.json history, plot MAE over time → runs/mae_trend.png."""
    if not LEADERBOARD_FILE.exists():
        return

    with open(LEADERBOARD_FILE) as f:
        data = json.load(f)

    history = data.get('history', [])
    if len(history) < 1:
        return

    runs = [h['run'] for h in history]
    maes = [h['best_mae'] for h in history]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(range(len(runs)), maes, 'b-o', linewidth=2, markersize=6, label='Best Strategy MAE')
    ax.set_xticks(range(len(runs)))
    ax.set_xticklabels(runs, rotation=45, ha='right', fontsize=7)
    ax.set_ylabel('CV MAE')
    ax.set_xlabel('Run')
    ax.set_title(f'MAE Evolution — Best: {min(maes):.5f}')
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(RUNS_DIR / 'mae_trend.png', dpi=120)
    plt.close(fig)


def plot_strategy_comparison(run_dir, results):
    """Bar chart comparing strategy CV MAE."""
    valid = [r for r in results if r['cv_mae'] < 900]
    if not valid:
        return

    names = [r['name'] for r in valid]
    maes = [r['cv_mae'] for r in valid]
    stds = [r['cv_std'] for r in valid]
    colors = ['#2ecc71' if m == min(maes) else '#3498db' for m in maes]

    fig, ax = plt.subplots(figsize=(max(8, len(names) * 1.2), 5))
    bars = ax.bar(range(len(names)), maes, yerr=stds, color=colors, capsize=5)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=30, ha='right', fontsize=8)
    ax.set_ylabel('CV MAE')
    ax.set_title('Strategy Comparison')

    for bar, mae in zip(bars, maes):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{mae:.4f}', ha='center', fontsize=7)

    ax.grid(True, alpha=0.3, axis='y')
    fig.tight_layout()
    fig.savefig(run_dir / 'charts' / 'strategy_comparison.png', dpi=120)
    plt.close(fig)


def plot_fold_detail(run_dir, results):
    """Box plot of per-fold MAE for each strategy."""
    valid = [r for r in results if r.get('fold_maes') and r['cv_mae'] < 900]
    if not valid:
        return

    names = [r['name'] for r in valid]
    fold_data = [r['fold_maes'] for r in valid]

    fig, ax = plt.subplots(figsize=(max(8, len(names) * 1.2), 5))
    bp = ax.boxplot(fold_data, labels=names, patch_artist=True)
    for patch, color in zip(bp['boxes'], ['#3498db'] * len(names)):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    ax.set_ylabel('MAE per Fold')
    ax.set_title('5-Fold CV Distribution')
    ax.grid(True, alpha=0.3, axis='y')
    fig.tight_layout()
    fig.savefig(run_dir / 'charts' / 'fold_detail.png', dpi=120)
    plt.close(fig)


def generate_all_charts(run_dir, results):
    update_trend_chart()
    plot_strategy_comparison(run_dir, results)
    plot_fold_detail(run_dir, results)
    print("  [Charts] mae_trend.png + strategy_comparison.png + fold_detail.png")
