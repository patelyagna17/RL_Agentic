# training/train_ppo.py
import os, csv, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# -------- robust project root (local) --------
if '__file__' in globals():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))   # .../rl_agentic/training
else:
    BASE_DIR = os.getcwd()
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, os.pardir))
os.makedirs(PROJECT_ROOT, exist_ok=True)
LOGFILE    = os.path.join(PROJECT_ROOT, "results.csv")
MODEL_PATH = os.path.join(PROJECT_ROOT, "controller.pt")

# -------- reproducibility & device --------
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------- tiny env --------
ACTIONS = ["researcher", "synthesizer", "ask_clarify", "summarize", "stop"]

class TinyEnv:
    """
    Observation (7): [query_len_norm, has_num, step_frac, last_one_hot(3), hits_norm]
    Reward shaping; curriculum toggles success rule.
      - easy:   success = (hits>=1 and citations_ok>=1)
      - strict: success = (hits>=2 and citations_ok>=1)
    """
    def __init__(self, max_steps=6, easy=False):
        self.max_steps = max_steps; self.easy = easy
    def reset(self):
        has_num = random.random() < 0.5
        qlen = random.randint(10, 120) + (3 if has_num else 0)
        self.task = {"query_len": qlen, "has_num": int(has_num)}
        self.step_idx = 0; self.hits = 0; self.citations_ok = 0; self.last_agent = -1
        return self._obs()
    def _obs(self):
        qlen = self.task["query_len"]; has_num = self.task["has_num"]
        last = [0,0,0]
        if self.last_agent >= 0: last[self.last_agent] = 1
        return np.array([
            min(qlen,300)/300.0, has_num, self.step_idx/self.max_steps, *last, min(self.hits,10)/10.0
        ], dtype=np.float32)
    def step(self, action_idx:int):
        action = ACTIONS[action_idx]; reward = -0.01; done = False
        if action == "researcher":
            self.last_agent = 0
            gain = 1 + (1 if self.task["query_len"]>40 else 0) + (1 if self.task["has_num"] else 0)
            if random.random() < 0.15: gain = max(0, gain-1)
            self.hits += gain; reward += 0.3*gain
        elif action == "synthesizer":
            self.last_agent = 1
            if self.hits>0 and random.random()<0.75:
                self.citations_ok += 1; reward += 0.8
            else:
                reward += 0.1
        elif action == "ask_clarify":
            reward += 0.10
        elif action == "summarize":
            reward += 0.20
        elif action == "stop":
            done = True
            success = (self.hits>=1 and self.citations_ok>=1) if self.easy else (self.hits>=2 and self.citations_ok>=1)
            reward += 3.0 if success else -2.0
        self.step_idx += 1
        if self.step_idx >= self.max_steps: done = True
        return self._obs(), reward, done, {"hits": self.hits, "citations_ok": self.citations_ok}

# -------- PPO policy --------
class PPOController(nn.Module):
    def __init__(self, obs_dim:int, n_actions:int):
        super().__init__()
        self.pi = nn.Sequential(nn.Linear(obs_dim,64), nn.Tanh(), nn.Linear(64,64), nn.Tanh(), nn.Linear(64,n_actions))
        self.v  = nn.Sequential(nn.Linear(obs_dim,64), nn.Tanh(), nn.Linear(64,64), nn.Tanh(), nn.Linear(64,1))
    def forward(self, x):
        return self.pi(x), self.v(x).squeeze(-1)

# -------- rollout + GAE (bootstrapped) --------
def rollout(env, policy, horizon=6, gamma=0.99, lam=0.95):
    obs = env.reset()
    obs_buf, act_buf, logp_buf, rew_buf, val_buf, done_buf = [], [], [], [], [], []
    for _ in range(horizon):
        x = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            logits, v = policy(x)
            dist = torch.distributions.Categorical(logits=logits)
            a = dist.sample().item()
            lp = torch.log_softmax(logits, dim=-1)[0, a].item()
        next_obs, r, done, _ = env.step(a)
        obs_buf.append(obs); act_buf.append(a); logp_buf.append(lp)
        rew_buf.append(r); val_buf.append(v.item()); done_buf.append(done)
        obs = next_obs
        if done: break
    with torch.no_grad():
        if len(done_buf) > 0 and not done_buf[-1]:
            x_last = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
            _, v_last = policy(x_last); last_val = v_last.item()
        else:
            last_val = 0.0
    vals  = np.array(val_buf + [last_val], dtype=np.float32)   # T+1
    rews  = np.array(rew_buf, dtype=np.float32)                 # T
    dones = np.array(done_buf, dtype=np.float32)                # T
    adv = np.zeros_like(rews); lastgaelam = 0.0
    for t in reversed(range(len(rews))):
        nonterm = 1.0 - dones[t]
        delta = rews[t] + 0.99 * vals[t+1] * nonterm - vals[t]
        lastgaelam = delta + 0.99 * 0.95 * nonterm * lastgaelam
        adv[t] = lastgaelam
    ret = adv + vals[:-1]
    return {
        "obs":  torch.tensor(np.array(obs_buf), dtype=torch.float32),
        "act":  torch.tensor(np.array(act_buf), dtype=torch.int64),
        "logp": torch.tensor(np.array(logp_buf), dtype=torch.float32),
        "adv":  torch.tensor(adv,             dtype=torch.float32),
        "ret":  torch.tensor(ret,             dtype=torch.float32),
    }

def ppo_update(policy, opt, batch, clip=0.2, vf_coef=0.5, ent_coef=0.05, epochs=4, mb=64):
    n = batch["obs"].shape[0]
    if n == 0: return
    with torch.no_grad():
        a = batch["adv"]; batch["adv"] = (a - a.mean())/(a.std()+1e-8)
    idx = torch.arange(n)
    for _ in range(epochs):
        perm = idx[torch.randperm(n)]
        for s in range(0, n, mb):
            m = perm[s:s+mb]
            obs = batch["obs"][m]; act = batch["act"][m]
            old_lp = batch["logp"][m]; adv = batch["adv"][m]; ret = batch["ret"][m]
            logits, v = policy(obs)
            dist = torch.distributions.Categorical(logits=logits)
            lp = dist.log_prob(act)
            ratio = torch.exp(lp - old_lp)
            pg1 = ratio * adv
            pg2 = torch.clamp(ratio, 1-clip, 1+clip) * adv
            pi_loss = -torch.min(pg1, pg2).mean()
            v_loss = F.mse_loss(v, ret)
            ent = dist.entropy().mean()
            loss = pi_loss + vf_coef*v_loss - ent_coef*ent
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()

# -------- baselines & eval --------
def rule_based_success(env, n=500):
    ok = 0
    for _ in range(n):
        env.reset()
        for a in [ACTIONS.index("researcher"), ACTIONS.index("researcher"),
                  ACTIONS.index("synthesizer"), ACTIONS.index("stop")]:
            _, _, done, info = env.step(a)
            if done:
                ok += int(info["hits"]>=2 and info["citations_ok"]>=1)
                break
    return ok / n

def eval_greedy(policy, env, n=50):
    success = 0
    for _ in range(n):
        obs = env.reset()
        for _ in range(env.max_steps):
            with torch.no_grad():
                x = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
                logits, _ = policy(x)
                a = torch.argmax(logits, dim=-1).item()
            obs, _, done, info = env.step(a)
            if done:
                success += int(info["hits"]>=2 and info["citations_ok"]>=1)
                break
    return success

# -------- main --------
def main():
    episodes = int(os.environ.get("EPISODES", "200"))
    print("Starting minimal PPO training…")
    print("  Device:", DEVICE)
    print("  Project root:", PROJECT_ROOT)
    print("  Will save CSV to:", LOGFILE)
    print("  Will save model to:", MODEL_PATH)

    if not os.path.isfile(LOGFILE):
        with open(LOGFILE, "w", newline="") as f:
            csv.writer(f).writerow(["episode", "greedy_success_50"])

    train_env = TinyEnv(max_steps=6, easy=True)
    eval_env  = TinyEnv(max_steps=6, easy=False)
    print("Rule-based baseline (strict):", round(rule_based_success(eval_env), 3))

    policy = PPOController(obs_dim=7, n_actions=len(ACTIONS))
    opt = torch.optim.Adam(policy.parameters(), lr=3e-4)

    buffer = {"obs": [], "act": [], "logp": [], "adv": [], "ret": []}
    def append(b):   [buffer[k].append(b[k]) for k in buffer]
    def stack():     return {k: torch.cat(v, dim=0) for k,v in buffer.items()}
    def clear():     return {k: [] for k in buffer}

    for ep in range(episodes):
        b = rollout(train_env, policy, horizon=6); append(b)
        if (ep+1)%32==0:
            ppo_update(policy, opt, stack()); buffer = clear()
        if (ep+1)%50==0:
            s = eval_greedy(policy, eval_env, n=50)
            print(f"[ep {ep+1}] greedy-success@50 (strict) = {s}/50")
            with open(LOGFILE, "a", newline="") as f:
                csv.writer(f).writerow([ep+1, s])

    torch.save(policy.state_dict(), MODEL_PATH)
    print(f"Done. Saved model -> {MODEL_PATH}")
    print(f"Done. Saved logs  -> {LOGFILE}")

if __name__ == "__main__":
    main()
