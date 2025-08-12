#!/usr/bin/env python3
# Build FINAL report from logs/runs/*/metrics.csv
import os, glob
from datetime import datetime
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

RUNS_DIR = "logs/runs"
OUT_DIR  = "report"
FIG_DIR  = os.path.join(OUT_DIR, "figs")
os.makedirs(FIG_DIR, exist_ok=True)

# -------- Load metrics --------
paths = glob.glob(os.path.join(RUNS_DIR, "*/metrics.csv"))
if not paths:
    raise SystemExit("No metrics.csv found under logs/runs/*")

exps = []
for p in sorted(paths):
    exp = os.path.basename(os.path.dirname(p))
    try:
        df = pd.read_csv(p)
        if not {"episode","success"}.issubset(df.columns):
            print(f"Skip {p}: missing required columns")
            continue
        df = df.sort_values("episode")
        exps.append((exp, df))
    except Exception as e:
        print("Error reading", p, e)

if not exps:
    raise SystemExit("No usable metrics.csv files.")

# -------- Success curves plot --------
plt.figure(figsize=(8,5))
for exp, df in exps:
    plt.plot(df["episode"], df["success"]*100.0, label=exp)
plt.xlabel("Episode"); plt.ylabel("Success (%)")
plt.title("Greedy Success over Training")
plt.legend(loc="best", fontsize=8)
plt.tight_layout()
success_plot = os.path.join(FIG_DIR, "success_curves.png")
plt.savefig(success_plot, dpi=200, bbox_inches="tight")
plt.close()

# -------- Ablation summary --------
rows = []
for exp, df in exps:
    final = float(df["success"].iloc[-1])*100.0
    rows.append({"experiment": exp, "final_success_%": round(final,1)})
abl = pd.DataFrame(rows).sort_values("final_success_%", ascending=False)
abl_csv = os.path.join(FIG_DIR, "ablation_summary.csv")
abl.to_csv(abl_csv, index=False)

# -------- Architecture figure (PPO→DQN) --------
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrow
arch_path = os.path.join(FIG_DIR, "architecture_ppo_dqn.png")
fig, ax = plt.subplots(figsize=(9,5))
ax.axis("off")
def box(x,y,w,h,label):
    ax.add_patch(Rectangle((x,y),w,h,fill=False,lw=1.6))
    ax.text(x+w/2,y+h/2,label,ha="center",va="center",fontsize=10)
box(0.05,0.40,0.23,0.25,"TinyEnv\n(state, reward)")
box(0.40,0.50,0.26,0.25,"PPOController\n(πθ, Vθ)\nGAE, clip, entropy, KL guard")
box(0.40,0.18,0.26,0.20,"DQN Head\n(Qφ for tool params)\nε-greedy + target")
box(0.75,0.62,0.20,0.18,"Training Loop\n(samples → updates)")
box(0.75,0.30,0.20,0.18,"Evaluator (greedy)\n(argmax)")
def arrow(x1,y1,x2,y2,text=None,tpos=0.5):
    ax.add_patch(FancyArrow(x1,y1,x2-x1,y2-y1,width=0.002,head_width=0.02,length_includes_head=True))
    if text:
        ax.text(x1+tpos*(x2-x1), y1+tpos*(y2-y1)+0.02, text, ha="center", va="bottom", fontsize=9)
arrow(0.28,0.525,0.40,0.625,"state, reward")
arrow(0.66,0.625,0.28,0.525,"tool (discrete)")
arrow(0.53,0.50,0.53,0.38,"condition: chosen tool")
arrow(0.53,0.28,0.28,0.48,"action = tool + params")
arrow(0.53,0.75,0.85,0.70,"samples"); arrow(0.85,0.70,0.53,0.75,"update θ")
arrow(0.53,0.38,0.85,0.70,"samples"); arrow(0.85,0.70,0.53,0.38,"update φ")
arrow(0.53,0.50,0.85,0.39,"greedy π")
fig.tight_layout(); fig.savefig(arch_path, dpi=220, bbox_inches="tight"); plt.close(fig)

# -------- Build PDF --------
try:
    from reportlab.lib.pagesizes import LETTER
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
    from reportlab.lib.units import inch
    from reportlab.lib import colors
except Exception as e:
    print("PDF step skipped (install reportlab to build PDF): pip install reportlab")
    raise SystemExit(0)

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="TitleH", parent=styles["Title"], alignment=TA_CENTER, fontName="Helvetica-Bold"))
styles.add(ParagraphStyle(name="HeadingH", parent=styles["Heading2"], spaceBefore=12, spaceAfter=6, fontName="Helvetica-Bold"))
styles.add(ParagraphStyle(name="BodyH", parent=styles["BodyText"], alignment=TA_JUSTIFY, leading=14, fontName="Helvetica"))
code_style = styles["Code"]; code_style.fontName="Courier"; code_style.fontSize=9

final_pdf = os.path.join(OUT_DIR, "ppo_tinyenv_report_FINAL.pdf")
doc = SimpleDocTemplate(final_pdf, pagesize=LETTER,
                        leftMargin=0.85*inch, rightMargin=0.85*inch,
                        topMargin=0.85*inch, bottomMargin=0.85*inch)
Story=[]
Story.append(Paragraph("RL-Optimized Research Assistant: PPO + DQN", styles["TitleH"]))
Story.append(Paragraph(f"Generated: {datetime.now().strftime('%B %d, %Y')}", styles["BodyText"]))
Story.append(Spacer(1,8))
Story.append(Paragraph("System Architecture", styles["HeadingH"]))
Story.append(Image(arch_path, width=6.6*inch, height=3.9*inch))
Story.append(Spacer(1,6))
Story.append(Paragraph("Results", styles["HeadingH"]))
Story.append(Paragraph("Greedy Success over Training", styles["BodyText"]))
Story.append(Image(success_plot, width=6.2*inch, height=3.6*inch))

# --- Insert KPI table and time_to_95 figure ---
kpi_csv = os.path.join(FIG_DIR, "kpi_summary.csv")
if os.path.exists(kpi_csv):
    kpi_df = pd.read_csv(kpi_csv)
    head = ["Experiment","Final Success %","95% CI Low","95% CI High","Time to 95% (ep)","AUC_norm"]
    rows = [head] + kpi_df.values.tolist()
    tbl2 = Table(rows, hAlign="CENTER", colWidths=[2.2*inch,1.1*inch,1.0*inch,1.0*inch,1.3*inch,1.0*inch])
    tbl2.setStyle(TableStyle([
        ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),
        ("FONTSIZE",(0,0),(-1,0),11),
        ("TEXTCOLOR",(0,0),(-1,0),colors.white),
        ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#4B72B0")),
        ("ALIGN",(0,0),(-1,-1),"CENTER"),
        ("GRID",(0,0),(-1,-1),0.5,colors.grey),
        ("FONTNAME",(0,1),(-1,-1),"Helvetica"),
        ("FONTSIZE",(0,1),(-1,-1),9.5),
    ]))
    Story.append(Spacer(1,6))
    Story.append(Paragraph("Key KPIs", styles["HeadingH"]))
    Story.append(tbl2)
    t95 = os.path.join(FIG_DIR, "time_to_95.png")
    if os.path.exists(t95):
        Story.append(Spacer(1,6))
        Story.append(Image(t95, width=6.2*inch, height=3.6*inch))


# Ablation table
head = ["Experiment","Final Success %"]
rows = [head] + abl.values.tolist()
tbl = Table(rows, hAlign="CENTER", colWidths=[3.2*inch, 2.0*inch])
tbl.setStyle(TableStyle([
    ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),
    ("FONTSIZE",(0,0),(-1,0),11),
    ("TEXTCOLOR",(0,0),(-1,0),colors.white),
    ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#4B72B0")),
    ("ALIGN",(0,0),(-1,-1),"CENTER"),
    ("GRID",(0,0),(-1,-1),0.5,colors.grey),
    ("FONTNAME",(0,1),(-1,-1),"Helvetica"),
    ("FONTSIZE",(0,1),(-1,-1),10),
]))
Story.append(Spacer(1,6))
Story.append(Paragraph("Ablations (auto summary)", styles["BodyText"]))
Story.append(tbl)
doc.build(Story)
print("Wrote:", final_pdf)
