import os, sys, torch

# Make sure we can import from training/
ROOT = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.join(ROOT, "training")
if TRAIN_DIR not in sys.path:
    sys.path.append(TRAIN_DIR)

from train_ppo import TinyEnv, PPOController, ACTIONS, DEVICE, MODEL_PATH

def run_demo(episodes=3):
    print("Using DEVICE:", DEVICE)
    print("MODEL_PATH:", MODEL_PATH, "| exists:", os.path.exists(MODEL_PATH))
    if not os.path.exists(MODEL_PATH):
        print("❌ Model file not found. Train first:  python training/train_ppo.py")
        return

    # Load policy
    policy = PPOController(7, len(ACTIONS)).to(DEVICE)
    policy.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    policy.eval()

    # Strict environment (harder success rule)
    env = TinyEnv(max_steps=6, easy=False)

    for ep in range(episodes):
        obs = env.reset()
        print(f"\nEpisode {ep+1}")
        for t in range(env.max_steps):
            x = torch.tensor(obs, dtype=torch.float32, device=DEVICE).unsqueeze(0)
            with torch.no_grad():
                logits, _ = policy(x)
                a = torch.argmax(logits, dim=-1).item()
            obs, r, done, info = env.step(a)
            print(f" t={t+1} action={ACTIONS[a]:12s}  reward={r:+.2f}  hits={info['hits']}  cites={info['citations_ok']}")
            if done:
                print(" done:", "✅ success" if (info['hits']>=2 and info['citations_ok']>=1) else "❌ fail")
                break

if __name__ == "__main__":
    run_demo(episodes=3)
