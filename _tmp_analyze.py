import json
lb = json.load(open('runs/leaderboard.json'))
hist = lb['history']
print('=== Last 30 runs ===')
for h in hist[-30:]:
    print(f'{h["run"]:26s} MAE={h["best_mae"]:.4f}  strats={h["n_strategies"]:2d}  best={h["best_strategy"]}')
print()
from collections import defaultdict
strat_best = defaultdict(lambda: 999.0)
for h in hist:
    if h['best_mae'] < strat_best[h['best_strategy']]:
        strat_best[h['best_strategy']] = h['best_mae']
for s, m in sorted(strat_best.items(), key=lambda x: x[1]):
    if m < 4.5:
        print(f'{m:.4f}  {s}')
