import pandas as pd, matplotlib.pyplot as plt
df = pd.read_csv("results.csv")
df["success_rate"] = df["greedy_success_50"]/50.0
plt.figure()
plt.plot(df["episode"], df["success_rate"], marker='o')
plt.xlabel("Episode"); plt.ylabel("Greedy Success (strict)")
plt.title("PPO Learning Curve"); plt.grid(True)
plt.savefig("learning_curve.png", dpi=200, bbox_inches="tight")
print("Saved -> learning_curve.png")
plt.show()
