# CatastrophicForgetting

**A counter-intuitive result: LoRA (0.354% of parameters) forgets general knowledge MORE than full fine-tuning (+31 vs +5 gen PPL), and top-2-layer fine-tuning is worst of all (+111). Parameter count does not predict forgetting — the location and structure of the update does.**

---

## Setup

- **Model:** GPT-2 Small (124M params)
- **Fine-tune domain:** 40 scientific abstracts (physics, biology, chemistry, CS)
- **Evaluation domain:** 40 news-style sentences (held-out general text)
- **Steps:** 200 per regime, checkpoint every 25 steps
- **Metric:** Perplexity on domain text (should decrease) and general text (should stay flat — any increase = forgetting)

Three regimes compared side by side:

| Regime | Trainable params | LR |
|---|---|---|
| Full fine-tune | 124M (100%) | 1e-5 |
| LoRA r=8 | 442k (0.354%) | 3e-4 |
| Top-2 layers | 52.8M (42.4%) | 3e-4 |

---

## Results

| Regime | Domain PPL (↓ better) | General PPL (baseline 24.4) | General Δ |
|---|---|---|---|
| Baseline | 55.3 | 24.4 | — |
| **Full fine-tune** | **2.5** | **29.7** | **+5.3** |
| LoRA r=8 | 2.1 | 55.5 | +31.0 |
| Top-2 layers | 1.2 | 135.2 | **+110.8** |

All three regimes learn the domain rapidly (science PPL drops to 1–3). But forgetting differs dramatically.

---

## The Counter-Intuitive Finding

**LoRA forgets more than full fine-tuning, despite using 350× fewer parameters.**

The standard assumption is: fewer parameters → less forgetting. This experiment shows that assumption is wrong. What matters is:

1. **Update location**: LoRA modifies *every* attention layer simultaneously with a relatively large learning rate (3e-4). It applies rank-8 updates to all 12 layers' QKV and output projections at once. Despite the low rank, this is a globally distributed change that touches every layer's representations.

2. **Full fine-tuning with low LR (1e-5)** makes very small gradient steps across all 124M parameters. The changes are spread so widely and are so small per-parameter that general knowledge is preserved — each individual weight changes only slightly.

3. **Top-2-layer fine-tuning** is the worst regime: high LR (3e-4) on the final two layers causes rapid domain overfit, and since the final layers handle output formatting/prediction, they dominate generation — completely disrupting general language ability (gen PPL reaches 135 vs baseline 24).

**Implication for practical fine-tuning**: LoRA's lower forgetting in production systems (Hu et al. 2021) comes from using a much lower alpha/LR ratio and training on diverse instruction datasets, not from the structural constraint alone. On narrow domain data with a high LR, LoRA can be *more* disruptive than a careful full fine-tune.

---

## Forgetting Curves

`plots/forgetting_curves.png` — three panels showing PPL over training steps:
- **Left:** Domain (science) PPL — all regimes converge rapidly to low PPL
- **Centre:** General (news) PPL — the forgetting curves diverge sharply after step 50
- **Right:** Mixed PPL — shows the accuracy/forgetting trade-off

`plots/forgetting_vs_params.png` — final general PPL plotted against parameter budget (log scale): shows that LoRA sits ABOVE full FT on the forgetting axis despite being far left on the parameter axis.

---

## Limitations

- **Small corpora (40 sentences each)**. With larger, more diverse corpora, all regimes would show less forgetting because the model sees more of the general distribution during fine-tuning (or at test time).
- **PPL as forgetting proxy**. Perplexity on a held-out set approximates general capability but misses things like generation quality, factual accuracy, and task performance.
- **No regularisation**. Methods like EWC (Kirkpatrick et al. 2017), L2 regularisation, or replay buffers are specifically designed to mitigate forgetting; this experiment tests the unmitigated baseline.
- **200 steps only**. At longer runs, forgetting would likely be more severe across all regimes.

---

## Connection to Portfolio

| Project | Relationship |
|---|---|
| **LoRA** | Same LoRALayer; shows that LoRA's forgetting behaviour depends heavily on the fine-tuning distribution |
| **InstructionTuning** | Used LoRA on diverse instruction data — forgetting is lower there because the data is more diverse |
| **KnowledgeNeurons** | Identified which neurons store factual knowledge; forgetting may preferentially affect those neurons |

---

## References

Kirkpatrick et al. (2017). *Overcoming Catastrophic Forgetting in Neural Networks.* PNAS. https://arxiv.org/abs/1612.00796  
Hu et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models.* https://arxiv.org/abs/2106.09685  
French (1999). *Catastrophic Forgetting in Connectionist Networks.* Trends in Cognitive Sciences.
