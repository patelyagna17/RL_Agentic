# training/train_ppo.py
import os, csv, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

def _default_project_root():
    try:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        return os.path.abspath(os.path.join(base_dir, os.pardir))
    except NameError:
        return os.getcwd()

PROJECT_ROOT = os.environ.get("PROJECT_ROOT") or _default_project_root()
os.makedirs(PROJECT_ROOT, exist_ok=True)
LOGFILE    = os.path.join(PROJECT_ROOT, "results.csv")
MODEL_PATH = os.path.join(PROJECT_ROOT, "controller.pt")

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LR        = float(os.environ.get("LR", "3e-4"))
ENT_COEF  = float(os.environ.get("ENT_COEF", "0.05"))
EPISODES  = int(os.environ.get("EPISODES", "200"))

ACTIONS = ["researcher", "synthesizer", "ask_clarify", "summarize", "stop"]

class TinyEnv:
    def __init__(self, max_steps=6, easy=False):
        self.max_steps = max_steps
        self.easy = easy
        self.reset()

    def reset(self):
        has_num = random.random() < 0.5
        qlen = random.randint(10, 120) + (3 if has_num else 0)
        self.task = {"query_len": qlen, "has_num": int(has_num)}
        self.step_idx = 0
        self.hits = 0
        self.citations_ok = 0
        self.last_agent = -1
        return self._obs()

    def _obs(self):
        qlen = self.task["query_len"]; has_num = self.task["has_num"]
        last = [0, 0, 0]
        if 0 <= self.last_agent <= 2:
            last[self.last_agent] = 1

        # research adequacy signal (extra feature)
        required_hits = 1 if self.easy else 2
        research_ratio = min(1.0, self.hits / max(1, required_hits * 2))

        return np.array([
            min(qlen, 300) / 300.0,           # 1 length (scaled)
            has_num,                          # 2 numeric flag
            self.step_idx / self.max_steps,   # 3 normalized step
            *last,                            # 4-6 last-agent one-hot
            min(self.hits, 15) / 15.0,        # 7 progress
            1.0 if self.citations_ok > 0 else 0.0,  # 8 has-citation flag
            research_ratio                    # 9 research adequacy
        ], dtype=np.float32)

    @staticmethod
    def to_env_action(action_idx: int):
        return ACTIONS[action_idx]

    def _success(self):
        req_hits = 1 if self.easy else 2
        return (self.hits >= req_hits) and (self.citations_ok >= 1)

    def step(self, action_idx: int):
        action = self.to_env_action(action_idx)
        reward = 0.0
        done = False

        prev_last = self.last_agent
        success_before = self._success()   # snapshot BEFORE this step

        if action == "researcher":
            self.last_agent = 0
            base = 1 + (1 if self.task["query_len"] > 40 else 0) + (1 if self.task["has_num"] else 0)
            if prev_last == 0:
                base = max(1, base - 1)
                reward -= 0.10
            if random.random() < 0.15:
                base = max(0, base - 1)
            self.hits += base
            reward += 0.15 * base

        elif action == "synthesizer":
            self.last_agent = 1
            if self.hits == 0:
                reward -= 0.20
            else:
                new_cite = 0
                if self.citations_ok == 0 and random.random() < 0.75:
                    self.citations_ok += 1
                    new_cite = 1
                if new_cite and (self.hits >= (1 if self.easy else 2)):
                    reward += 1.80
                elif new_cite:
                    reward += 0.40
                else:
                    reward += 0.05

        elif action == "ask_clarify":
            self.last_agent = 2
            reward += 0.05

        elif action == "summarize":
            reward += 0.10

        elif action == "stop":
            done = True
            reward += 4.0 if self._success() else -2.0

        if self.last_agent == prev_last and action != "stop":
            reward -= 0.05
        if success_before and action != "stop":
            reward -= 1.0
        reward -= 0.02

        self.step_idx += 1
        if self.step_idx >= self.max_steps:
            done = True

        return self._obs(), reward, done, {"hits": self.hits, "citations_ok": self.citations_ok}

class PPOController(nn.Module):
    def __init__(self, obs_dim:int, n_actions:int):
        super().__init__()
        self.pi = nn.Sequential(nn.Linear(obs_dim,64), nn.Tanh(), nn.Linear(64,64), nn.Tanh(), nn.Linear(64,n_actions))
        self.v  = nn.Sequential(nn.Linear(obs_dim,64), nn.Tanh(), nn.Linear(64,64), nn.Tanh(), nn.Linear(64,1))
    def forward(self, x):
        return self.pi(x), self.v(x).squeeze(-1)

def rollout(env, policy, horizon=6, gamma=0.99, lam=0.95):
    obs = env.reset()
    obs_buf, act_buf, logp_buf, rew_buf, val_buf, done_buf = [], [], [], [], [], []
    for _ in range(horizon):
        x = torch.tensor(obs, dtype=torch.float32, device=DEVICE).unsqueeze(0)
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
            x_last = torch.tensor(obs, dtype=torch.float32, device=DEVICE).unsqueeze(0)
            _, v_last = policy(x_last); last_val = v_last.item()
        else:
            last_val = 0.0
    vals  = np.array(val_buf + [last_val], dtype=np.float32)
    rews  = np.array(rew_buf, dtype=np.float32)
    dones = np.array(done_buf, dtype=np.float32)
    adv = np.zeros_like(rews); lastgaelam = 0.0
    for t in reversed(range(len(rews))):
        nonterm = 1.0 - dones[t]
        delta = rews[t] + gamma * vals[t+1] * nonterm - vals[t]
        lastgaelam = delta + gamma * lam * nonterm * lastgaelam
        adv[t] = lastgaelam
    ret = adv + vals[:-1]
    return {
        "obs":  torch.tensor(np.array(obs_buf), dtype=torch.float32, device=DEVICE),
        "act":  torch.tensor(np.array(act_buf), dtype=torch.int64,   device=DEVICE),
        "logp": torch.tensor(np.array(logp_buf), dtype=torch.float32,device=DEVICE),
        "adv":  torch.tensor(adv,             dtype=torch.float32, device=DEVICE),
        "ret":  torch.tensor(ret,             dtype=torch.float32, device=DEVICE),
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
                x = torch.tensor(obs, dtype=torch.float32, device=DEVICE).unsqueeze(0)
                logits, _ = policy(x)
                a = torch.argmax(logits, dim=-1).item()
            obs, _, done, info = env.step(a)
            if done:
                success += int(info["hits"]>=2 and info["citations_ok"]>=1)
                break
    return success

def main():
    print("Starting minimal PPO training…")
    print("  Device:", DEVICE)
    print("  Project root:", PROJECT_ROOT)
    print("  Will save CSV to:", LOGFILE)
    print("  Will save model to:", MODEL_PATH)
    print("  LR:", LR, " ENT_COEF:", ENT_COEF, " EPISODES:", EPISODES)

    if not os.path.isfile(LOGFILE):
        with open(LOGFILE, "w", newline="") as f:
            csv.writer(f).writerow(["episode", "greedy_success_50"])

    train_env = TinyEnv(max_steps=6, easy=True)
    eval_env  = TinyEnv(max_steps=6, easy=False)
    print("Rule-based baseline (strict):", round(rule_based_success(eval_env), 3))

    obs_dim = train_env._obs().shape[0]
    print("obs_dim:", obs_dim)
    policy = PPOController(obs_dim=obs_dim, n_actions=len(ACTIONS)).to(DEVICE)
    opt = torch.optim.Adam(policy.parameters(), lr=LR)

    best = -1
    BEST_PATH = os.path.join(PROJECT_ROOT, "controller_best.pt")
    ENT_START = float(os.environ.get("ENT_START", "0.12"))
    ENT_END   = float(os.environ.get("ENT_END", "0.02"))
    def ent_coef_for(ep_idx):
        t = min(1.0, ep_idx / max(1, EPISODES))
        return ENT_START + t * (ENT_END - ENT_START)

    buffer = {"obs": [], "act": [], "logp": [], "adv": [], "ret": []}
    def append(b):   [buffer[k].append(b[k]) for k in buffer]
    def stack():     return {k: torch.cat(v, dim=0) for k,v in buffer.items()}
    def clear():     return {k: [] for k in buffer}

    flip_ep = max(1, EPISODES // 3)

    for ep in range(EPISODES):
        if ep == flip_ep:
            train_env.easy = False

        b = rollout(train_env, policy, horizon=6); append(b)

        if (ep + 1) % 32 == 0:
            ppo_update(policy, opt, stack(), ent_coef=ent_coef_for(ep+1))
            buffer = clear()

        if (ep + 1) % 50 == 0:
            s = eval_greedy(policy, eval_env, n=50)
            print(f"[ep {ep+1}] greedy-success@50 (strict) = {s}/50")
            with open(LOGFILE, "a", newline="") as f:
                csv.writer(f).writerow([ep + 1, s])
            if s > best:
                best = s
                torch.save(policy.state_dict(), BEST_PATH)
                print(f"  👑 New best {s}/50 -> {BEST_PATH}")

    torch.save(policy.state_dict(), MODEL_PATH)
    print(f"Done. Saved model -> {MODEL_PATH}")
    print(f"Done. Saved best  -> {BEST_PATH}")
    print(f"Done. Saved logs  -> {LOGFILE}")

if __name__ == "__main__":
    main()
