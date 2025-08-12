# RL for Agentic Workflow (PPO on Toy Env)

## What this does
PPO learns to pick actions (researcher / synthesizer / ask / summarize / stop) in a tiny agentic workflow. We train with an easy success rule and evaluate on a strict rule.

## How to run
```bash
python training/train_ppo.py
python plot_results.py

