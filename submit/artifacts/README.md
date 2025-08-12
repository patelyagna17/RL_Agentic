# Run: 9-feature PPO Controller

**Checkpoint:** `controller_best.pt`  
**Learning curve:** `learning_curve.png`  
**Results:** `results.csv` / `eval_summary.txt` / `demo_trace.txt`

To evaluate:
```bash
python3 - <<'PY'
import os, sys, torch
sys.path.append("./training")
from train_ppo import TinyEnv, PPOController, ACTIONS, DEVICE, eval_greedy
ckpt="artifacts/run_9feat/controller_best.pt"
od=TinyEnv()._obs().shape[0]
pi=PPOController(od,len(ACTIONS)).to(DEVICE)
pi.load_state_dict(torch.load(ckpt,map_location=DEVICE)); pi.eval()
print("greedy-success@50:", eval_greedy(pi, TinyEnv(max_steps=6,easy=False), n=50), "/50")
PY




(That’s: three backticks on a line by themselves, press Enter, then `MD` on a line by itself, press Enter.)

If you’d rather restart clean: hit Ctrl-C, then run this whole block to (re)create the README:

```bash
cat > artifacts/run_9feat/README.md <<'MD'
# Run: 9-feature PPO Controller

**Checkpoint:** `controller_best.pt`  
**Learning curve:** `learning_curve.png`  
**Results:** `results.csv` / `eval_summary.txt` / `demo_trace.txt`

To evaluate:
```bash
python3 - <<'PY'
import os, sys, torch
sys.path.append("./training")
from train_ppo import TinyEnv, PPOController, ACTIONS, DEVICE, eval_greedy
ckpt="artifacts/run_9feat/controller_best.pt"
od=TinyEnv()._obs().shape[0]
pi=PPOController(od,len(ACTIONS)).to(DEVICE)
pi.load_state_dict(torch.load(ckpt,map_location=DEVICE)); pi.eval()
print("greedy-success@50:", eval_greedy(pi, TinyEnv(max_steps=6,easy=False), n=50), "/50")
PY

