"""True autonomous evolution — Claude API in the loop.

Reads current results → calls Claude API → creates creative strategy → evaluates.
No human in the loop. Just set ANTHROPIC_API_KEY and run.

Usage:
    python auto_evolve_claude.py           # One creative round
    python auto_evolve_claude.py --loop N  # N rounds autonomous
"""
import sys
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).parent
STRATEGIES_DIR = ROOT / 'strategies'
RUNS_DIR = ROOT / 'runs'

SYSTEM_PROMPT = """You are an industrial ML feature engineer working on a penicillin fermentation prediction competition.

## Data Context
- 45 industrial fermentation batches, each with 4 time windows (5%, 10%, 20%, 35%)
- Input: 37 process variables + 64 PCA Raman components, measured over time within each window
- Target: final stable penicillin concentration (range 10-34 g/L)
- Metric: MAE (lower is better)
- Control types: recipe, operator, apc (batch-level metadata)

## Instructions
Create a NEW feature engineering strategy. Output ONLY valid Python code in a code block.
The code must define an extract_features(df) function that:
1. Takes a DataFrame with raw time-series data
2. Returns a DataFrame with one row per sample_id, containing batch_id and engineered features
3. Must NOT exceed 80 features total
4. Must handle missing values, Inf, and NaN robustly

## Required columns to exclude (DO NOT use as features):
SKIP = ['sample_id', 'batch_id', 'control_type', 'control_type_id', 'window_pct', 'step_idx', 't_rel']
LEAKAGE = ['Offline.Penicillin.concentration.P_offline.P.g.L...1...', 'Penicillin.concentration.P.g.L.']
REFERENCE = ['Fault.reference.Fault_ref.Fault.ref.', 'X0...Recipe.driven.1...Operator.controlled.Control_ref.Control.ref.', 'X1..No.Raman.spec', 'X1.Raman.spec.recorded', 'X2.PAT.control.PAT_ref.PAT.ref.', 'Batch.reference.Batch_ref.Batch.ref.', 'Batch.ID', 'Fault.flag']
Raman columns start with 'spc_'.

## Output format
```python
# Name: descriptive_name
# Hypothesis: one sentence explaining the approach
import pandas as pd
import numpy as np

SKIP = [...]
# ... (include the full column lists from above)

def extract_features(df):
    # Your implementation
    return features
```

IMPORTANT: Output ONLY the code block. No explanations outside it."""


def read_current_state():
    """Gather current leaderboard, top features, and recent strategies."""
    state = {}

    # Leaderboard
    lb_path = RUNS_DIR / 'leaderboard.json'
    if lb_path.exists():
        state['leaderboard'] = json.loads(lb_path.read_text())

    # Latest feature importance
    runs = sorted(RUNS_DIR.glob('2026-*'), reverse=True)
    if runs:
        latest = runs[0]
        cv_summary = latest / 'cv' / 'summary.json'
        if cv_summary.exists():
            results = json.loads(cv_summary.read_text())['results']
            best = min(results, key=lambda r: r['cv_mae'])
            state['best_strategy'] = best['name']
            state['best_mae'] = best['cv_mae']

            fi_path = latest / 'feature_importance' / f"{best['name']}.json"
            if fi_path.exists():
                fi = json.loads(fi_path.read_text())
                state['top_features'] = fi.get('top_20', [])[:15]
                state['silent_features'] = fi.get('silent', [])[:10]

    # Recent strategies
    existing = list(STRATEGIES_DIR.glob('*.py'))
    state['strategy_count'] = len(existing)
    state['strategies'] = [p.stem for p in sorted(existing)]

    return state


def build_prompt(state):
    """Build a detailed prompt for Claude API."""
    parts = []

    # Leaderboard
    if 'leaderboard' in state:
        lb = state['leaderboard']
        parts.append(f"Current best MAE: {lb['best_mae_overall']:.4f} ({lb['best_strategy_overall']})")

    if 'best_mae' in state:
        parts.append(f"Best strategy this run: {state['best_strategy']} (MAE={state['best_mae']:.4f})")

    # Top features
    if 'top_features' in state:
        parts.append("\nTop 15 features:")
        for name, imp in state['top_features']:
            parts.append(f"  {name}: {imp:.2f}")

    # Silent features
    if 'silent_features' in state:
        silent_names = [s[0] for s in state['silent_features'][:5]]
        parts.append(f"\nSilent features (importance=0): {silent_names}")

    # Existing strategies
    if 'strategies' in state:
        parts.append(f"\nExisting strategies ({state['strategy_count']}):")
        for s in state['strategies'][:15]:
            parts.append(f"  - {s}")

    parts.append("\nCreate a NEW strategy that is fundamentally different from existing ones.")
    parts.append("Try one of these approaches:")
    parts.append("1. Physics-based features (heat rate, metabolic quotients, mass balances)")
    parts.append("2. Per-control-type normalization or interaction features")
    parts.append("3. Window trajectory shape features (curvature, inflection points, early-late divergence)")
    parts.append("4. Raman spectral signatures (PC ratios, spectral slope, dominant PC patterns)")
    parts.append("5. Time-window-aware features (multiply key vars by window_pct, early-vs-late window)")
    parts.append("\nOutput ONLY the Python code block. No markdown, no explanations.")

    return '\n'.join(parts)


def call_claude_api(prompt):
    """Call Claude API to generate a creative strategy."""
    api_key = None
    for env_var in ['ANTHROPIC_API_KEY', 'CLAUDE_API_KEY']:
        import os
        api_key = os.environ.get(env_var)
        if api_key:
            break

    if not api_key:
        # Try to read from a key file
        key_file = ROOT / '.api_key'
        if key_file.exists():
            api_key = key_file.read_text().strip()

    if not api_key:
        print("[Claude] No API key found. Set ANTHROPIC_API_KEY env var or create .api_key file.")
        print("[Claude] Falling back to mechanical evolution.")
        return None

    try:
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)

        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=4000,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.8,
            thinking={"type": "disabled"},  # No thinking for code gen — saves cost
        )

        # Track token usage
        usage = response.usage
        print(f"  Tokens: in={usage.input_tokens} out={usage.output_tokens} "
              f"cost=${usage.input_tokens*3/1e6 + usage.output_tokens*15/1e6:.4f}")

        # Extract text from response blocks
        code_parts = []
        for block in response.content:
            if hasattr(block, 'text'):
                code_parts.append(block.text)

        code = '\n'.join(code_parts)

        if not code:
            print("[Claude] Empty response")
            return None

        # Extract code block if wrapped in markdown
        if '```python' in code:
            code = code.split('```python')[1].split('```')[0]
        elif '```' in code:
            parts = code.split('```')
            if len(parts) >= 2:
                code = parts[1]

        return code.strip()
    except Exception as e:
        print(f"[Claude] API error: {e}")
        return None


def save_strategy(code, round_num):
    """Save generated strategy to strategies/ directory."""
    # Extract a name from the first comment line
    name = f"claude_evolved_{round_num:03d}"
    for line in code.split('\n'):
        if line.strip().startswith('# Name:'):
            suggested = line.split('# Name:')[1].strip().replace(' ', '_')[:30]
            name = f"claude_{suggested}"
            break

    path = STRATEGIES_DIR / f"{name}.py"
    path.write_text(code, encoding='utf-8')
    print(f"[Claude] Saved {name}.py ({len(code)} chars)")
    return name


def run_orchestrator():
    """Run orchestrator and return best MAE."""
    result = subprocess.run(
        [sys.executable, 'orchestrator.py'],
        capture_output=True, text=True, timeout=600, cwd=str(ROOT)
    )
    for line in result.stdout.split('\n'):
        if 'Best:' in line:
            return line.strip()
    return None


def evolve_once(round_num):
    """One round of Claude-powered evolution."""
    print(f"\n{'─'*50}")
    print(f" Claude Evolution Round {round_num}")
    print(f"{'─'*50}")

    # 1. Read state
    state = read_current_state()
    if 'best_mae' in state:
        print(f"  Current best: {state['best_mae']:.4f} ({state['best_strategy']})")

    # 2. Build prompt
    prompt = build_prompt(state)
    print(f"  Prompt: {len(prompt)} chars")

    # 3. Call Claude API
    print("  Calling Claude API...")
    code = call_claude_api(prompt)

    if code is None:
        print("  API call failed. Skipping round.")
        return None

    # 4. Validate code (basic check)
    if 'extract_features' not in code or 'def ' not in code:
        print("  Invalid code returned. Skipping.")
        return None

    # 5. Save
    name = save_strategy(code, round_num)

    # 6. Evaluate
    print("  Running orchestrator...")
    best_line = run_orchestrator()
    if best_line:
        print(f"  {best_line}")

    return name


def main():
    args = sys.argv[1:]
    loop_mode = '--loop' in args

    if loop_mode:
        try:
            idx = args.index('--loop')
            n_rounds = int(args[idx + 1]) if idx + 1 < len(args) else 10
        except (ValueError, IndexError):
            n_rounds = 10

        print("=" * 60)
        print("  Drug Prophet — Claude API Autonomous Evolution")
        print(f"  Rounds: {n_rounds}")
        print(f"  Started: {datetime.now():%H:%M:%S}")
        if 'ANTHROPIC_API_KEY' not in __import__('os').environ:
            key_file = ROOT / '.api_key'
            if key_file.exists():
                print(f"  API Key: from .api_key file")
            else:
                print("  API Key: NOT SET — will use mechanical fallback")
        print("=" * 60)

        for r in range(1, n_rounds + 1):
            evolve_once(r)
            time.sleep(2)

        print(f"\nFinished: {datetime.now():%H:%M:%S}")
    else:
        evolve_once(1)


if __name__ == '__main__':
    main()
