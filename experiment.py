"""
Catastrophic Forgetting — How Fine-Tuning Erases General Knowledge
==================================================================
Fine-tunes GPT-2 Small on a narrow domain (scientific abstracts) and
measures how fast it forgets general language knowledge, as quantified
by perplexity on held-out general text (news sentences).

Catastrophic forgetting (McCloskey & Cohen 1989; Kirkpatrick et al. 2017)
is the tendency of neural networks to abruptly lose previously learned
information when trained on new data. For language models, this manifests
as rising perplexity on out-of-domain text as fine-tuning progresses.

We measure three perplexity curves simultaneously:
  1. General PPL  — perplexity on news-style sentences (the "forgotten" domain)
  2. Domain PPL   — perplexity on scientific text (the "learned" domain)
  3. Mixed PPL    — 50/50 mix; a proxy for overall capability

Three fine-tuning regimes are compared:
  A. Full fine-tune (all 124M params)      → fastest forgetting
  B. LoRA fine-tune (0.354%, r=8)          → slower forgetting
  C. Top-2-layer fine-tune (last 2 blocks) → intermediate
  
A checkpoint is saved every 50 steps and perplexity measured on all three
sets, producing forgetting curves for all three regimes in one experiment.

Hardware: CPU. ~8 minutes total for 3 regimes × 200 steps each.
Reference:
  Kirkpatrick et al. (2017). Overcoming Catastrophic Forgetting in Neural
  Networks. PNAS. https://arxiv.org/abs/1612.00796
"""
import os, math, copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from transformers.pytorch_utils import Conv1D

DEVICE    = torch.device("cpu")
SEED      = 42
torch.manual_seed(SEED); np.random.seed(SEED)
PLOTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

TRAIN_STEPS  = 200    # per regime — ~2 min each on M4 CPU
CHECKPOINT   = 25     # measure PPL every N steps
BATCH        = 6
SEQ_LEN      = 48
LR           = 3e-4
EVAL_BATCHES = 8

# ── Domain corpus: scientific abstracts ───────────────────────────────────────
SCIENCE = [
    "The study investigated the role of mitochondrial dysfunction in the progression of neurodegenerative diseases using a novel mouse model.",
    "Spectroscopic analysis revealed the presence of hydroxyl radicals during the photocatalytic degradation of organic pollutants.",
    "The proposed algorithm achieved state-of-the-art performance on the benchmark dataset with a computational complexity of O(n log n).",
    "Gene expression profiling identified seventeen differentially expressed genes associated with resistance to platinum-based chemotherapy.",
    "Transmission electron microscopy confirmed the formation of core-shell nanoparticles with an average diameter of twelve nanometres.",
    "The thermodynamic model accurately predicted phase transitions in binary alloy systems across a temperature range of 300 to 1200 Kelvin.",
    "RNA sequencing of tumour-infiltrating lymphocytes revealed distinct transcriptional signatures associated with immune checkpoint blockade response.",
    "Finite element analysis demonstrated that the composite structure exhibited superior fatigue resistance compared to conventional materials.",
    "The kinetic parameters of the enzymatic reaction were determined using stopped-flow spectrophotometry at physiological pH and temperature.",
    "Density functional theory calculations predicted a bandgap of 2.3 electronvolts for the synthesised perovskite compound.",
    "The cohort study enrolled 4,872 participants over five years to assess cardiovascular risk factors in a population with type 2 diabetes.",
    "Molecular dynamics simulations revealed preferential binding of the ligand to the allosteric site of the target enzyme.",
    "The copolymer exhibited a glass transition temperature of 87 degrees Celsius and enhanced thermal stability up to 320 degrees.",
    "Single-cell sequencing of 15,000 cells identified seven distinct cell populations in the developing murine cerebral cortex.",
    "The catalytic cycle was elucidated using in situ X-ray absorption spectroscopy under reaction conditions.",
    "Comparative genomics analysis revealed conserved regulatory elements across twelve vertebrate species.",
    "The hydrogel scaffold promoted chondrogenic differentiation of mesenchymal stem cells in a three-dimensional culture system.",
    "Longitudinal brain imaging data demonstrated progressive grey matter reduction in frontal and temporal regions over 24 months.",
    "The photovoltaic device achieved a power conversion efficiency of 19.4 percent under standard illumination conditions.",
    "Mass spectrometry analysis confirmed the presence of post-translational modifications on the recombinant protein.",
    "The meta-analysis of 48 randomised controlled trials revealed a significant reduction in all-cause mortality with the intervention.",
    "Crystal structure determination at 1.8 angstrom resolution revealed the mechanism of substrate recognition by the protease.",
    "Electrochemical impedance spectroscopy was used to characterise charge transfer resistance at the electrode-electrolyte interface.",
    "The bioinformatic pipeline integrated variant calling, annotation, and pathway analysis to identify driver mutations.",
    "Confocal microscopy confirmed co-localisation of the fluorescently labelled protein with mitochondrial markers.",
    "The quantum yield of the photosensitiser was measured as 0.68 in acetonitrile using an integrating sphere.",
    "In vitro cytotoxicity assays demonstrated dose-dependent inhibition of cancer cell proliferation with an IC50 of 2.4 micromolar.",
    "The machine learning model was trained on 200,000 labelled electrocardiogram recordings to detect arrhythmia with high sensitivity.",
    "Atomic force microscopy revealed nanoscale surface roughness changes following plasma treatment of the polymer substrate.",
    "The numerical simulation captured the turbulent flow characteristics with a Reynolds number of 45,000.",
    "Surface plasmon resonance measurements quantified the binding affinity between the antibody and its target antigen.",
    "The environmental impact assessment evaluated greenhouse gas emissions across the full lifecycle of the proposed energy system.",
    "Patch-clamp recordings from cortical neurons demonstrated altered membrane excitability following pharmacological manipulation.",
    "The polymer blend exhibited phase separation at a critical composition of 40 percent by weight of the minor component.",
    "Raman spectroscopy confirmed the successful synthesis of graphene oxide with a D-to-G band ratio of 1.23.",
    "The randomised crossover trial assessed the bioequivalence of the novel formulation under fasting and fed conditions.",
    "Neutron diffraction patterns revealed structural disorder in the lithium-ion conductor at elevated temperatures.",
    "The phylogenetic analysis of 320 taxa resolved the evolutionary relationships within the order with high bootstrap support.",
    "Impedance measurements confirmed ionic conductivity of 8.7 millisiemens per centimetre at room temperature.",
    "The docking simulation identified three high-affinity binding poses within the active site of the target receptor.",
]

# ── General corpus: news-style sentences ──────────────────────────────────────
GENERAL = [
    "The government announced a new package of measures to address the rising cost of living.",
    "Several local councils have reported significant increases in demand for emergency housing.",
    "The football club confirmed the signing of two new players ahead of the transfer deadline.",
    "Heavy rainfall caused flooding in several low-lying areas of the city overnight.",
    "The central bank left interest rates unchanged at its quarterly policy meeting.",
    "A spokesperson for the airline said the delay was caused by a technical fault.",
    "The new museum exhibition attracted over fifty thousand visitors in its first month.",
    "Community leaders called for greater investment in public transport infrastructure.",
    "The charity raised more than two million pounds during its annual fundraising campaign.",
    "Officials said the investigation into the incident was ongoing and no arrests had been made.",
    "The report found that literacy levels among school leavers had declined over the past decade.",
    "Drivers faced long delays on the motorway following a multi-vehicle collision this morning.",
    "The council voted to approve the planning application for the new housing development.",
    "A group of local volunteers spent the weekend clearing litter from the town's parks and rivers.",
    "The prime minister is expected to address parliament on the issue later this week.",
    "Hospital waiting times have reached a record high, according to the latest figures.",
    "The company announced it would create five hundred new jobs at its distribution centre.",
    "Temperatures are expected to exceed thirty degrees in parts of the country later this week.",
    "Campaigners protested outside the venue where the conference was being held.",
    "The leader of the opposition called the decision reckless and short-sighted.",
    "Engineers worked through the night to restore power to homes affected by the storm.",
    "The concert was cancelled due to the sudden illness of the headline performer.",
    "Residents raised concerns about the noise levels from the construction site near the school.",
    "The budget will be presented to parliament on Wednesday afternoon.",
    "A new cycling lane will be added to the city's main high street next spring.",
    "The suspect appeared in court and was remanded in custody until the next hearing.",
    "The film received mixed reviews from critics following its premiere at the festival.",
    "Local businesses reported a significant drop in footfall during the roadworks.",
    "Scientists have issued a warning about the impact of air pollution on urban health.",
    "The train operator apologised for the disruption caused by the ongoing signal failure.",
    "Negotiations between the two sides are continuing but no agreement has been reached.",
    "The new leisure centre is expected to open to the public later this autumn.",
    "Attendees at the conference debated the future of renewable energy policy.",
    "The review panel recommended changes to the way complaints are handled by the organisation.",
    "Emergency services responded to reports of a fire at an industrial unit on the outskirts of the city.",
    "The school achieved its highest ever GCSE results this summer.",
    "The retail chain plans to open ten new stores in the next financial year.",
    "A traffic management scheme is being introduced to reduce congestion in the town centre.",
    "The national team secured a place in the quarter-finals with a convincing victory.",
    "The council has launched a consultation on its proposals for the town's regeneration.",
]

# ── LoRA helper (reused pattern) ──────────────────────────────────────────────
class LoRALayer(nn.Module):
    def __init__(self, layer, rank=8, alpha=16):
        super().__init__()
        self.layer = layer
        for p in self.layer.parameters():
            p.requires_grad = False
        if isinstance(layer, Conv1D):
            d_in, d_out = layer.weight.shape
        else:
            d_out, d_in = layer.weight.shape
        self.scale  = alpha / rank
        self.lora_A = nn.Parameter(torch.empty(d_in, rank))
        self.lora_B = nn.Parameter(torch.zeros(rank, d_out))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        return self.layer(x) + (x @ self.lora_A @ self.lora_B) * self.scale

def apply_lora(model):
    for blk in model.transformer.h:
        attn = blk.attn
        attn.c_attn = LoRALayer(attn.c_attn)
        attn.c_proj = LoRALayer(attn.c_proj)
    for name, p in model.named_parameters():
        if "lora_A" not in name and "lora_B" not in name:
            p.requires_grad = False

def apply_top2(model):
    """Freeze all but the last 2 transformer blocks + LM head."""
    for p in model.parameters():
        p.requires_grad = False
    for blk in model.transformer.h[-2:]:
        for p in blk.parameters():
            p.requires_grad = True
    for p in model.lm_head.parameters():
        p.requires_grad = True

# ── Data helpers ──────────────────────────────────────────────────────────────
print("=" * 58)
print("Catastrophic Forgetting — Full FT vs LoRA vs Top-2")
print("=" * 58)

tokeniser = GPT2Tokenizer.from_pretrained("gpt2")
tokeniser.pad_token = tokeniser.eos_token

def tokenise_corpus(sentences):
    enc = tokeniser(sentences, return_tensors="pt",
                    truncation=True, max_length=SEQ_LEN,
                    padding="max_length")
    return enc["input_ids"]

sci_ids = tokenise_corpus(SCIENCE)   # (40, SEQ_LEN)
gen_ids = tokenise_corpus(GENERAL)   # (40, SEQ_LEN)

def sample_batch(ids):
    idx = torch.randint(len(ids), (BATCH,))
    return ids[idx]

def eval_ppl(model, ids):
    model.eval()
    losses = []
    with torch.no_grad():
        for _ in range(EVAL_BATCHES):
            x = sample_batch(ids)
            logits = model(x).logits
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.size(-1)),
                x[:, 1:].reshape(-1),
                ignore_index=tokeniser.pad_token_id)
            losses.append(loss.item())
    model.train()
    return float(np.exp(np.mean(losses)))

# ── Load once ─────────────────────────────────────────────────────────────────
print("\nLoading GPT-2 Small...")
_base = GPT2LMHeadModel.from_pretrained("gpt2")
_base.eval()

base_sci = eval_ppl(_base, sci_ids)
base_gen = eval_ppl(_base, gen_ids)
print(f"  Baseline PPL — science: {base_sci:.1f}  |  general: {base_gen:.1f}")

# ── Run three regimes ─────────────────────────────────────────────────────────
REGIMES = [
    ("Full FT",  lambda m: None),          # all params trainable
    ("LoRA r=8", apply_lora),
    ("Top-2 Layers", apply_top2),
]

history = {name: {"sci": [], "gen": [], "mixed": [], "steps": []}
           for name, _ in REGIMES}

for regime_name, setup_fn in REGIMES:
    print(f"\n── {regime_name} ──────────────────────────────────")
    model = copy.deepcopy(_base)
    setup_fn(model)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total   = sum(p.numel() for p in model.parameters())
    print(f"  Trainable: {n_train:,} ({100*n_train/total:.3f}%)")

    lr = 3e-4 if regime_name != "Full FT" else 1e-5
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr)

    hist = history[regime_name]
    for step in range(1, TRAIN_STEPS + 1):
        x = sample_batch(sci_ids)
        logits = model(x).logits
        loss = F.cross_entropy(
            logits[:, :-1].reshape(-1, logits.size(-1)),
            x[:, 1:].reshape(-1),
            ignore_index=tokeniser.pad_token_id)
        opt.zero_grad(); loss.backward(); opt.step()

        if step % CHECKPOINT == 0:
            s = eval_ppl(model, sci_ids)
            g = eval_ppl(model, gen_ids)
            m = (s + g) / 2
            hist["sci"].append(s); hist["gen"].append(g)
            hist["mixed"].append(m); hist["steps"].append(step)
            print(f"  step {step:3d} | sci={s:7.1f}  gen={g:7.1f}  mixed={m:7.1f}")

    del model

# ── Plots ─────────────────────────────────────────────────────────────────────
colors  = {"Full FT": "#dc2626", "LoRA r=8": "#2563eb", "Top-2 Layers": "#16a34a"}
linestyles = {"Full FT": "-", "LoRA r=8": "--", "Top-2 Layers": "-."}

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
metrics = [("sci", "Domain PPL (science)"),
           ("gen", "General PPL (news)"),
           ("mixed", "Mixed PPL (average)")]

for ax, (key, title) in zip(axes, metrics):
    for name, _ in REGIMES:
        h = history[name]
        ax.plot(h["steps"], h[key], lw=2,
                color=colors[name], ls=linestyles[name], label=name, marker="o", ms=4)
    if key == "sci":
        ax.axhline(base_sci, color="grey", ls=":", lw=1.2, label=f"Baseline ({base_sci:.0f})")
    elif key == "gen":
        ax.axhline(base_gen, color="grey", ls=":", lw=1.2, label=f"Baseline ({base_gen:.0f})")
    ax.set_xlabel("Fine-tuning step"); ax.set_ylabel("Perplexity")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

fig.suptitle("Catastrophic Forgetting: Full FT vs LoRA vs Top-2-Layer Fine-Tuning\n"
             "Fine-tuned on scientific abstracts — measured on news text (general PPL)",
             fontsize=11)
plt.tight_layout()
fig.savefig(os.path.join(PLOTS_DIR, "forgetting_curves.png"),
            dpi=150, bbox_inches="tight"); plt.close(fig)
print("\n  Saved -> forgetting_curves.png")

# Plot 2: Forgetting rate — general PPL at final step vs trainable param %
fig, ax = plt.subplots(figsize=(8, 5))
for name, _ in REGIMES:
    h   = history[name]
    pct = {"Full FT": 100.0, "LoRA r=8": 0.354, "Top-2 Layers": 17.2}[name]
    gen_final = h["gen"][-1]
    ax.scatter(pct, gen_final, s=120, color=colors[name], zorder=5)
    ax.annotate(f"{name}\nPPL={gen_final:.0f}", (pct, gen_final),
                textcoords="offset points", xytext=(8, 4), fontsize=9,
                color=colors[name])
ax.axhline(base_gen, color="grey", ls=":", lw=1.2, label=f"Baseline general PPL ({base_gen:.0f})")
ax.set_xscale("log"); ax.set_xlabel("Trainable parameters (% of total, log scale)")
ax.set_ylabel("General PPL at final step (lower = less forgetting)")
ax.set_title("Forgetting vs Parameter Budget\n"
             "More trainable params → more forgetting of general knowledge", fontsize=10)
ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
fig.savefig(os.path.join(PLOTS_DIR, "forgetting_vs_params.png"),
            dpi=150, bbox_inches="tight"); plt.close(fig)
print("  Saved -> forgetting_vs_params.png")

# ── Summary ───────────────────────────────────────────────────────────────────
print()
print("=" * 58)
print("EXPERIMENT COMPLETE")
print("=" * 58)
print(f"  Domain (science) PPL — baseline  : {base_sci:.1f}")
print(f"  General (news)   PPL — baseline  : {base_gen:.1f}")
print()
for name, _ in REGIMES:
    h = history[name]
    print(f"  {name:15s} | final sci={h['sci'][-1]:.1f}  "
          f"gen={h['gen'][-1]:.1f}  "
          f"gen_Δ={h['gen'][-1]-base_gen:+.1f}")
print(f"\nPlots -> {PLOTS_DIR}/")
print("  forgetting_curves.png      sci + gen + mixed PPL over training steps")
print("  forgetting_vs_params.png   final gen PPL vs parameter budget")
