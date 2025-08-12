import random, numpy as np, torch, torch.nn as nn, torch.optim as optim
from torch.distributions import Categorical

ACTIONS = ["search", "summarize", "reflect"]

class TinyEnv:
    def __init__(self, max_steps=5, seed=0, difficulty="easy"):
        random.seed(seed); np.random.seed(seed)
        self.max_steps=max_steps; self.difficulty=difficulty
        self.reset()
    def reset(self):
        self.step_n=0; self.progress=0.0; self.used=set()
        self.task=random.choice(["ai","climate","health"])
        return self._obs()
    def step(self, a_idx:int):
        act=ACTIONS[a_idx]; self.step_n+=1
        base={"search":0.45,"summarize":0.35,"reflect":0.25}[act]
        if act in self.used: base=min(base,0.10)
        if act=="summarize" and "search" in self.used: base+=0.20
        if act=="reflect"  and "summarize" in self.used: base+=0.15
        scale={"easy":1.0,"med":0.8,"hard":0.6}.get(self.difficulty,1.0)
        delta=base*scale; self.progress=min(1.0,self.progress+delta); self.used.add(act)
        done=self.progress>=1.0 or self.step_n>=self.max_steps
        reward=(1.0 if self.progress>=1.0 else 0.0)-0.02
        if act in self.used and self.step_n>1 and base<=0.10: reward-=0.2
        return self._obs(), reward, done, {"progress":self.progress,"action":act,"delta":delta}
    def _obs(self):
        q={"ai":[1,0,0],"climate":[0,1,0],"health":[0,0,1]}[self.task]
        used=[1 if t in self.used else 0 for t in ACTIONS]
        step_scaled=[self.step_n/5.0]; research_ratio=[float("search" in self.used)/max(1,self.step_n)]; bias=[1.0]
        return np.array(q+used+step_scaled+research_ratio+bias,dtype=np.float32)

class ActorCritic(nn.Module):
    def __init__(self, obs, act):
        super().__init__()
        self.body=nn.Sequential(nn.Linear(obs,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh())
        self.pi=nn.Linear(64,act); self.v=nn.Linear(64,1)
    def forward(self,x):
        h=self.body(x); return Categorical(logits=self.pi(h)), self.v(h).squeeze(-1)

def train_ppo(episodes=200, seed=0, lr=1e-4, gamma=0.99, clip=0.2, c_v=0.5, c_e=0.01, kl_stop=0.02):
    torch.manual_seed(seed); env=TinyEnv(seed=seed,difficulty="easy")
    obs_dim=len(env.reset()); act_dim=len(ACTIONS)
    net=ActorCritic(obs_dim,act_dim); opt=optim.Adam(net.parameters(), lr=lr)
    for ep in range(episodes):
        obs_b, act_b, logp_b, ret_b, adv_b = [],[],[],[],[]
        o=torch.tensor(env.reset(),dtype=torch.float32); done=False; rews=[]; vals=[]
        while not done:
            pi,v=net(o); a=pi.sample()
            o2,r,done,_=env.step(a.item())
            obs_b.append(o); act_b.append(a); logp_b.append(pi.log_prob(a).detach()); rews.append(torch.tensor(r)); vals.append(v)
            o=torch.tensor(o2,dtype=torch.float32)
        R=0.0; rets=[]
        for r in reversed(rews): R=r+gamma*R; rets.append(R)
        rets=list(reversed(rets)); advs=[rets[t]-vals[t].detach() for t in range(len(rets))]
        obs=torch.stack(obs_b); acts=torch.stack(act_b); old_logp=torch.stack(logp_b)
        ret=torch.stack(rets); adv=torch.stack(advs); adv=(adv-adv.mean())/(adv.std()+1e-8)
        for _ in range(4):
            pi,v=net(obs); logp=pi.log_prob(acts); ratio=(logp-old_logp).exp()
            s1=ratio*adv; s2=torch.clamp(ratio,1-clip,1+clip)*adv
            loss= -torch.min(s1,s2).mean() + c_v*((ret-v)**2).mean() - c_e*pi.entropy().mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),0.5); opt.step()
            with torch.no_grad():
                new_logp=net(obs)[0].log_prob(acts); kl=(old_logp-new_logp).mean().abs().item()
                if kl>kl_stop: break
        if ep in (80,140): env.difficulty="med" if ep==80 else "hard"
    return net

def greedy_rollout(net, difficulty="easy", max_steps=5, seed=1):
    env=TinyEnv(max_steps=max_steps,seed=seed,difficulty=difficulty)
    o=torch.tensor(env.reset(),dtype=torch.float32); total=0.0; steps=[]
    for t in range(max_steps):
        with torch.no_grad(): pi,_=net(o); a=torch.argmax(pi.probs).item()
        o2,r,done,info=env.step(a); total+=r
        steps.append((t+1, ACTIONS[a], info["delta"], info["progress"], r))
        o=torch.tensor(o2,dtype=torch.float32)
        if done: break
    return total, steps, (info["progress"]>=1.0)

if __name__=="__main__":
    print("Training PPO (quick)…"); net=train_ppo()
    print("\n=== Rollout 1: EASY (expect success) ===")
    ret,steps,ok=greedy_rollout(net,"easy",5,seed=1)
    for t,a,d,p,r in steps: print(f"Step {t}: {a:9s}  Δ={d:.2f}  prog={p:.2f}  r={r:+.2f}")
    print(f"Result: {'SUCCESS' if ok else 'FAIL'}  Return={ret:.2f}")
    print("\n=== Rollout 2: HARD (likely failure) ===")
    ret,steps,ok=greedy_rollout(net,"hard",4,seed=2)
    for t,a,d,p,r in steps: print(f"Step {t}: {a:9s}  Δ={d:.2f}  prog={p:.2f}  r={r:+.2f}")
    print(f"Result: {'SUCCESS' if ok else 'FAIL'}  Return={ret:.2f}")
