import os,sys,torch,argparse
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "code"))
from train_ppo import TinyEnv,PPOController,ACTIONS,DEVICE,eval_greedy
p=argparse.ArgumentParser(); p.add_argument("--ckpt",required=True); p.add_argument("--episodes",type=int,default=200)
a=p.parse_args()
od=TinyEnv()._obs().shape[0]
pi=PPOController(od,len(ACTIONS)).to(DEVICE)
pi.load_state_dict(torch.load(a.ckpt,map_location=DEVICE)); pi.eval()
env=TinyEnv(max_steps=6,easy=False)
s=eval_greedy(pi,env,n=a.episodes)
print(f"greedy-success@{a.episodes}: {s}/{a.episodes}")
