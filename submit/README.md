# RL Agentic Controller (9-feature PPO)

- Quick eval: `python3 code/eval.py --ckpt models/controller_9feat_v1.pt --episodes 200`
- Details and plots in `artifacts/`.

Reproduce (default hyperparams via env vars):
```bash
PROJECT_ROOT="$PWD/run_9feat" EPISODES=320 LR=3e-4 \
ENT_START=0.35 ENT_END=0.10 UPDATE_EVERY=16 EVAL_EVERY=25 MAX_STEPS=6 \
python3 -u code/train_ppo.py

[200~
### 3) (Optional) Add a report skeleton you can fill in
```bash
cat > submit/docs/REPORT_SKELETON.md <<'MD'
# Take-Home Final Report

## 1. System Architecture
(diagram + brief explanation)

## 2. RL Formulation
- State (9 features) and action space
- Reward design
- PPO details (policy/value nets: [128,64])

## 3. Experiments
- Setup & metrics
- Learning curve (see artifacts/learning_curve.png)
- Greedy success (e.g., 485/500)

## 4. Analysis
- Why it learns “research → synthesize”
- Ablations / limitations

## 5. Integration Plan
- How to plug this controller into your agentic stack

## 6. Ethics & Safety
- Failure modes / mitigations

## 7. Future Work
- Curriculum, multi-agent, transfer, bandits

### Quick Eval
Run `submit/run_eval.sh 50` to reproduce results.
