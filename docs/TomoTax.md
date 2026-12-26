# TomoTax (TMTX): Robust Model-Agnostic Cross-Taxonomy Federated IoT Malware Detection via Projective Label Tomography

> **Research history only.** Earlier sections describe superseded prototypes and significance claims. Section 18 explains the revised development protocol. Do not cite measurements from this design notebook as a final release.

| Attribute | Value |
|---|---|
| **Short Name / Acronym** | **TomoTax (`TMTX`)** |
| **Stable Portfolio ID** | `C4` |
| **Doctoral Thesis Scope** | *Collaborative Malware Detection with Federated Learning in IoT Networks* |
| **Framework Version** | `v3.0_frozen` (authoritative consolidated blueprint) |
| **Frozen Config Hash** | `3e18dbd8bda65fe6` (`v3_frozen.json`) |
| **Source Code Hash** | `c84fee3f11fcc9ad` (`poc/src_v3/`, excluding `verify_consistency.py`, which was added after the run) |
| **Confirmatory Run** | `seeds = [101, 102, 103, 104, 105]`, runtime `13227.26s`, 0 NaNs/Infs (`confirmatory_results.json`) |
| **Target Q1 Venues** | *IEEE Trans. Dependable and Secure Computing (TDSC)*, *IEEE Trans. Information Forensics and Security (TIFS)*, *IEEE Internet of Things Journal (IoTJ)* |
| **Status** | Active implementation is **v7 (One-Shot Neural-Free Cauchy-KL TomoTax + Local Self-Distilled Prior Blend + OOF-CV Trust-Weighted EM)**, validated on development seeds `[0, 1, 2]` — see **§17**. Sections 1–16 preserve the historical `v3.0_frozen` (`[101..105]`) blueprint record. Confirmatory seeds `[201..215]` have not been run. |

**File locations:** paths under `poc/` and `literature/`, and code, configuration and result files named below, refer to the original research workspace. Those files are not in this repository.

---

## Executive Summary

Cross-organization IoT threat intelligence is fractured by **incompatible, undeclared, and cross-cutting local label taxonomies**. One Security Operations Center (SOC) labels traffic by ATT&CK tactic (`PERSIST`, `IMPACT`, `INIT`), a second by attack vector (`HOST`, `NETVOL`, `WEB`, `L2`), a third by binary malware class (`MAL`, `NONMAL`), and a fourth by spread pattern (`DIST`, `SINGLE`). Standard federated learning (FL) assumes a shared label space; hierarchical FL assumes strict tree refinements; and existing mixed-label FL methods (`FedMT`) rely on hard-thresholded co-occurrence estimation inside a single shared neural network, degrading sharply under scarce fine labels ($m \in \{5, 10, 20\}$ shots/class), Non-IID label skew, tabular inductive-bias mismatch, and Byzantine taxonomy poisoning.

**TomoTax (`TMTX`)** resolves this problem as a **three-stage, model-agnostic federated tomographic framework** that enables a recipient IoT organization with only $m$ fine-grained labeled anchors per class (and unlabeled local flows) to synthesize a **standalone single-model edge detector** requiring **zero raw cross-site flow sharing** and **zero peer queries at inference time**:

1. **Stage 1 (Shared Representation + Mode-B Peer Experts):** A prior-neutralized Coarse Logit-Adjusted `FedRep` backbone (`LayerNorm` Residual MLP + `ScaledLinear` learnable temperature) trained with adaptive anchor-bounded norm clipping and an **Anchor LOO Representation-Separability Gate**, paired with strictly local compact coarse `LightGBM` peer experts (Mode B, ~40 KB/peer, zero raw data shared).
2. **Stage 2 (Unknown-Channel Recovery + Two-Tier Trust Guard + Projective Shift):** **Empirical-Marginal `Sinkhorn-OT`** channel recovery ($b_{\text{coarse}} = \bar{q}_k$, preserving unbalanced taxonomy cardinalities), a **Bonferroni-safeguarded Permutation G-Test Gate** (bijective relabeling invariant), **gentle per-class conditional-entropy purity** $r_{k,c}$, **cardinality-neutral cross-fit inverse-Brier precision weights** $w_k$, and **Shrinkage-MLE projective label-shift estimation** $\hat\rho_k$ gated by an **LRT IID-safety test**.
3. **Stage 3 (Exact Projective Tomography + Residual Guard + Edge Distillation):** **Exact Projective Prior-Adjusted Richardson-Lucy MM (`PA-RL MM`)** fusion solved via vectorized safeguarded Newton-bisection (Theorem 2: the objective never increases), with **per-sample Cauchy IRLS** residual downweighting, anchored on an **OOF-calibrated Hybrid Local Prior** (`FedRep` probe + local `LightGBM`), and distilled via **exact-KL mass-preserving row expansion** into a single standalone **`LightGBM` edge student**.

**Headline Confirmatory Evidence (Seeds `[101..105]`, 4 Real IoT Datasets × 3 Shot Regimes = 12 Cells):**

| Summary Metric | Result | Comparison Context |
|---|---|---|
| **Omnibus Friedman Test** | $\chi^2_F = 84.855,\; p = 1.74 \times 10^{-14}$ | All 10 deployed/FL methods × 12 cells. Average ranks: `tomotax_v3_stu` `2.42`, `ds_poe_plain` `2.83`, `stack_sites_shared` `3.25`, `stack_sites_distilled` `3.50` |
| **Grand Mean Macro-F1 (12 cells)** | **`0.8623`** (student) / **`0.8760`** (teacher) | vs. `ds_poe_plain` `0.8568`, `stack_sites_shared` `0.8535`, `stack_sites_distilled` `0.8489`, `B5_hyb_sd_lgbm` `0.8229`, `local_fine_lgbm` `0.7973`, `tomotax_v2` `0.7645`, `fedmt` `0.7014` |
| **Paired Wilcoxon (12 cell means)** | Significant vs `B5` ($p=0.034$), `local_fine_lgbm` ($p=0.027$), `v2` and `FedMT` ($p=4.88\times 10^{-4}$). **Not significant** vs `ds_poe_plain` ($p=0.52$), `stack_sites_shared` ($p=0.68$) or `stack_sites_distilled` ($p=0.27$) | Mean F1 gain: `+0.55 pp` vs `ds_poe_plain`, `+0.88 pp` vs `stack_shared`, `+1.34 pp` vs `stack_dist`, `+3.94 pp` vs `B5`, `+6.50 pp` vs `local_lgbm`, `+9.78 pp` vs `v2`, `+16.09 pp` vs `FedMT` |
| **Channel Recovery Error (`M_L1`)** | **`0.0014`–`0.0248`** (clean); **`0.0232`** (unbalanced) | `2.3×`–`4.0×` lower than `MAP-EM` and `Dirichlet-MAP` |
| **RQ3 Theory Validation** | Spearman $\rho = 0.589,\; p = 6.676 \times 10^{-6}$ ($n=50$) | Per-class Information Gain correlates with per-class F1 gain over $p^{(0)}$ on one setting (`ton_net m=10`; the 50 points are 10 classes × 5 seeds, not independent) |
| **Standalone Edge Footprint** | **`3.11`–`4.69 MB`**, **`0.26`–`0.39 ms/flow`** CPU | 0 peer queries at inference, 0 raw cross-site flows shared |
| **Physical IoT Devices** | **Zero required** (evaluated using 9 real N-BaIoT devices + 3 public IoT datasets) | Validated under real cross-device covariate shift & natural Mirai-missingness |

**What the evidence supports:**

- **Supported:** low-error recovery of unknown label maps, clear gains over local-only training and FedMT, and strong results on `Edge-IIoTset` (best mean Macro-F1 of all deployed methods, `0.890`).
- **Not supported:** a clear win over `ds_poe_plain` or stacking (the average gains are small and not significant across cells), and any benefit from the Byzantine defense (§11.4: the guarded version averages `0.6 pp` below the unguarded one).
- **Weak:** the deployable student on `N-BaIoT` (`0.720` on average, against `0.740` for `B5` and `0.768` for `stack_sites_shared`).

---

## 1. Research Motivation & Precise Problem Definition

### 1.1 Why Cross-Taxonomy IoT Malware Collaboration Fails Today

Modern IoT security ecosystems—ISPs, smart-building operators, industrial OT plants, and MSSPs—each classify the same underlying threats (e.g., Mirai UDP floods, Gafgyt bots, ransomware, SQL injection, MITM) under **different, proprietary, non-nested coarse taxonomies**. Even in open threat intelligence, AV vendors disagree on family labels and tags (Sebastián & Caballero, 2020; Joyce et al., 2025). Consequently, when a target IoT operator ("recipient" site $0$) observes a new fine-grained taxonomy $\mathcal{Y} = \{1, \dots, C\}$ with only **$m \in \{5, 10, 20\}$ labeled examples per class** ($\mathcal{D}_0^{\text{anc}}$) plus abundant unlabeled local traffic ($\mathcal{D}_0^{\text{unlab}}$), collaboration with $K$ peer organizations faces **five coupled scientific obstacles**:

1. **Unknown Cross-Cutting Label Maps:** Each peer $k$ owns coarse labels $g \in \{1, \dots, G_k\}$ generated via an **undeclared**, row-stochastic taxonomy matrix $M_k \in \Delta^{C \times G_k}$. These partitions are *cross-cutting* (non-hierarchical): neither is a tree refinement of the other, yet intersecting multiple coarse views induces a distributed error-correcting output code over $\mathcal{Y}$.
2. **Non-IID Projective Distortion:** Under peer label-distribution skew ($\pi_k \neq \pi_0$) or missing threat classes (e.g., real N-BaIoT `Ennio_Doorbell` and `Samsung_SNH_1011_N_Webcam` completely lack Mirai traffic), the peer's Bayes posterior is *not* linear ($M_k^\top p(x)$) — it undergoes a **nonlinear projective renormalization** (Theorem 1).
3. **Tabular Inductive-Bias Gap:** IoT network flows are heterogeneous tabular data where shallow gradient-boosted decision trees (`LightGBM`) often outperform pure MLPs trained on few shots. Pure-neural FL discards this inductive bias; pure-local GBDTs overfit catastrophically to $m=5$ shots (e.g., `local_fine_lgbm` FPR reaches `43.4%` on `TON-IoT` and `50.7%` on `Edge-IIoTset` at $m=5$).
4. **Multi-Layer Byzantine Threat Surface:** Malicious or misconfigured peers can corrupt **Stage 1** (gradient sign-flip/scaling attacks on the shared backbone), **Stage 2** (random uniform noise or targeted class-swap labels during channel estimation), or **Stage 3** (anchor-clean backdoor heads that behave honestly on $\mathcal{D}_0^{\text{anc}}$ and evade Stage-2 auditing while poisoning $\mathcal{D}_0^{\text{unlab}}$). Conversely, a **harmless bijective relabeling** (derangement of a peer's coarse IDs under unknown $M_k$) carries full mutual information and *must not* be rejected.
5. **Standalone Edge Deployment Constraint:** IoT gateways cannot query $K$ remote peer organizations for every packet/flow at runtime, nor can raw flows cross organizational boundaries.

### 1.2 Why Federated Learning Is Essential (Doctoral Thesis Alignment)

TomoTax directly advances *Collaborative Malware Detection with Federated Learning in IoT Networks*:
- **No Raw-Data Centralization:** Peer flows $\mathcal{D}_k$ never leave site $k$. Peers exchange only Stage-1 backbone deltas and one-time compact coarse predictors (a 2.5 KB linear head + optional ~40 KB local coarse `LightGBM`).
- **FL Cannot Be Replaced by Local Learning or Centralized Pooling:** At $m=5$–$20$ shots, local detectors suffer massive FPR (`24–51%`). Centralized pooling (`pooled_oracle`) violates privacy and fine-label availability. On N-BaIoT the v3 teacher (`0.779`–`0.793` at $m=10/20$) scores above `pooled_oracle` (`0.723`–`0.727`), but this is not evidence of beating centralized training: `pooled_oracle` is a neural network trained across devices, and local `LightGBM` alone also beats it there (`0.743` / `0.735`).
- **Standalone Edge Artifact:** All cross-taxonomy fusion occurs once offline on $\mathcal{D}_0^{\text{unlab}}$; deployment uses a single `3.1–4.7 MB` `LightGBM` classifier at `0.26–0.39 ms/flow` CPU latency.

---

## 2. Verified Research Gap & Closest Related Work

Prior work spans five adjacent literatures—mixed-label FL, personalized/logit-adjusted FL, crowdsourcing/label-noise inference, partial-label learning, and label-shift/malware taxonomy normalization—none of which simultaneously solves all eight requirements of cross-taxonomy IoT malware detection:

| Method / Family | Key References | Unknown $M_k$ | Cross-Cutting (Non-Tree) | Non-IID Projective Shift | Model-Agnostic Peers | 3-Layer Byzantine Defense | Standalone Edge Student | Identifiability Theory | Zero Raw Sharing |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **FedAvg / FedProx** | McMahan 2016; Li 2018 | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | ✗ | ✓ |
| **FedRep / FedBABU / FedLC** | Collins 2021; Oh 2021; Zhang 2022 (`FedLC`) | ✗ | ✗ | Partial | ✗ | ✗ | ✗ | ✗ | ✓ |
| **FedMT (Mixed-Type FL)** | Zhang et al. 2022 (`2210.02042`) | ✓ (co-occ.) | Partial | ✗ | ✗ | ✗ | ✓ | ✗ | ✓ |
| **Fed-PLL / Hierarchical FL** | Yan & Guo 2024 (`FedPLL`); Kim et al. 2026 | ✗ | ✗ (tree) | ✗ | ✗ | ✗ | ✓ | ✗ | ✓ |
| **FedLNL / FedCorr / FedNoRo** | Zhou & Wang 2024; Xu 2022; Wu 2023 | ✗ (same $\mathcal{Y}$) | ✗ | Partial | ✗ | Partial (noise) | ✓ | ✗ | ✓ |
| **FLTrust / Trimmed Mean / FedMADE** | Cao 2020; Yin 2018; Sun 2024 | ✗ | ✗ | ✗ | ✗ | Stage 1 only | ✓ | ✗ | ✓ |
| **Dawid-Skene / Zhang-EM / Max-MIG** | Dawid & Skene 1979; Zhang 2014; Cao 2019 | ✓ (noisy) | Partial | ✗ | ✓ | Spammer only | ✗ | Asymptotic | ✗ (central) |
| **BBSE / BCTS / Saerens EM** | Lipton 2018; Alexandari 2020; Saerens 2002 | ✗ | ✗ | Global shift | ✓ | ✗ | ✗ | Invertible $C$ | ✗ |
| **AVClass2 / ClarAVy** | Sebastián 2020; Joyce 2025 | Heuristic tags | N/A | N/A | N/A | N/A | N/A | ✗ | ✗ (AV feeds) |
| **Stacking (`stack_sites_distilled`)** | Strong baseline (same Stage-1 + Mode B) | Implicit | ✓ | Implicit | ✓ | ✗ | ✓ | ✗ | ✓ |
| **TomoTax v3 (`TMTX`)** | **This blueprint** | **✓ (OT)** | **✓** | **✓ (Thm 1–2)** | **✓ (Mode B)** | Partial\* | **✓ (`LightGBM`)** | **✓ (Prop 1–3)** | **✓** |

*\*Three guard layers are implemented, but in the current experiments they do not improve average Macro-F1 over the unguarded version (§11.4). Relabeled taxonomies are tolerated with or without the guard.*

**Verified Literature Corrections & Lineage:**
- `Zhou2024_FedLNL` (*AAAI 2024*, verified DOI `10.1609/aaai.v38i15.29659`) covers federated label-noise learning with local diversity product regularization.
- `Tsouvalas2022_220809378` (*Labeling Chaos to Learning Harmony*, `arXiv:2208.09378`) is a separate 2022 study on noisy-label federated learning.
- Crowdsourcing lineage (Dawid & Skene 1979; Raykar & Yu 2012 spammer elimination; Zhang et al. 2014; Cao et al. 2019 `Max-MIG`) is explicitly acknowledged; `ds_poe_plain` is included as a direct baseline/ablation.
- Real-world multi-vendor IoT/malware evaluation hygiene follows Arp et al. (2020) and Pendlebury et al. (2018, *TESSERACT*): identifier stripping, strict pre-split deduplication, capture-grouped/temporal splits, and realistic 90% benign prevalence stress testing.

---

## 3. Genuine Scientific Contributions & Defensible Novelty

TomoTax v3 has five components. C1, C2, C3 and C5 are candidate contributions. C4 is an open problem, because the current results do not support it:

1. **C1 — Corrected Cross-Taxonomy Tomographic Identifiability & Coding Theory (Propositions 1–3):**
   Distinguishes **pure-class vertex identifiability** (for hard partitions, guaranteed iff rows of $M_{\text{stack}}$ are pairwise distinct, even when $\operatorname{rank}(M_{\text{stack}}) < C$) from **interior simplex identifiability** (iff $\operatorname{rank}(M_{\text{stack}}) = C$), derives the output-code corruption tolerance bound $2t + e < d_{\min}$ under hard decoding, and proves exact **spammer neutrality** for any rank-1 channel $A_k = \mathbf{1} u_k^\top$.
2. **C2 — Bayes-Exact Projective Non-IID Forward Model & LRT-Gated Shift Estimation (Theorem 1):**
   Proves that under peer label-distribution skew $\rho_{k,c} = \pi_{k,c}/\pi_{0,c}$ (including missing classes $\rho_{k,c} = 0$), peer posteriors obey the projective map $q_k(g \mid x) = (B_k^\top p(x))_g / (\rho_k^\top p(x))$ with $B_k = \operatorname{diag}(\rho_k) A_k$. Solves $\hat\rho_k$ via analytic L-BFGS-B Shrinkage-MLE gated by an LRT IID-safety test ($\Delta J > \tau_{\text{LRT}}$), yielding `+2.04 pp` on severe `TON-IoT Dirichlet(0.2)`, `+0.17` to `+0.54 pp` on the other three Non-IID scenarios (within one standard deviation), and no IID penalty (`0.9052` vs `0.9050`).
3. **C3 — Exact Projective PA-RL MM Tomography Solver (Theorem 2):**
   Replaces heuristic exponentiated RL with an exact Majorization-Minimization algorithm minimizing $\sum_k w_k \operatorname{KL}(q_k \| (B_k^\top p)/(\rho_k^\top p)) + \lambda \operatorname{KL}(p^{(0)} \| p)$ via vectorized safeguarded Newton-bisection over an exact bracket for the simplex Lagrange multiplier $\nu^\star$. Guarantees monotonic objective descent, exact noiseless full-rank recovery in the IID case, and a closed-form IID fast path. Under label shift, recovery needs the extra condition in Theorem 2. Outperforms `CG-TLB` on **7/8 PoC-1b cells** (up to `+10.06 pp`) and **4/4 PoC-2 Non-IID scenarios**, plus `+1.35 pp` / `+1.72 pp` over `CG-TLB` / `IProj-F1` in confirmatory `ton_net m=10` ablation.
4. **C4 — Three-Layer Cross-Taxonomy Byzantine Defense (open problem, not a supported contribution):**
   Over 12 dataset–attack cells it averages `0.61 pp` *below* the unguarded version and beats it in only 3 (§11.4). The redesign in §6.10 replaces it, and counts as a contribution only if it beats the unguarded version on new seeds. The PoC design combines (i) **Stage-1** adaptive anchor-bounded norm clipping + **Anchor LOO Representation-Separability Gate**, (ii) **Stage-2** **Bonferroni-safeguarded Permutation G-Test Gate** (exact invariance to bijective coarse-ID derangements, calibrated Type-I error) + gentle **per-class conditional-entropy purity** $r_{k,c}$ ($\tau_{\text{pur}}=0.05$) + **cardinality-neutral cross-fit inverse-Brier precision weights** $w_k$, and (iii) **Stage-3** **per-sample Cauchy IRLS** residual guard aimed at anchor-clean backdoor heads.
5. **C5 — Model-Agnostic Hybrid Tomographic Architecture & Exact-KL Edge Distillation:**
   Introduces **Mode-B peer coarse experts** (50/50 blend of Stage-1 `FedRep` head + strictly local compact coarse `LightGBM`, adding `+6.14 pp` over Mode A alone in confirmatory ablation), validates **Empirical-Marginal `Sinkhorn-OT`** over `MAP-EM` and `Dirichlet-MAP` (`2.3×`–`4.0×` lower `M_L1` even on unbalanced taxonomies), grounds Stage-3 fusion on an **OOF-NLL calibrated Hybrid Local Prior**, and compiles tomographic posteriors into a standalone `LightGBM` edge student via **exact-KL mass-preserving row expansion** (`0.26–0.39 ms/flow`, 0 peer queries).

---

## 4. Final Framework Architecture & End-to-End Workflow

```mermaid
flowchart TD
    subgraph S1["Stage 1: Robust Shared Representation + Mode-B Peer Experts"]
        R0["Recipient Site 0: m-shot anchors (X_anc, y_anc)"]
        PK["Peer Sites 1..K: local coarse flows (X_k, y_coarse_k)"]
        FR["Coarse-LA FedRep (LayerNorm ResMLP + ScaledLinear)<br/>Adaptive Norm Clip + Anchor LOO Rep-Separability Gate"]
        GB["Mode-B Local Coarse LightGBM Experts<br/>(60 trees, 15 leaves, strictly local)"]
        R0 --> FR
        PK --> FR
        PK --> GB
    end

    subgraph S2["Stage 2: Channel Recovery, Trust Guard & Projective Shift (float64)"]
        EX["One-Time Artifact Transfer:<br/>Stage-1 head (~2.5 KB) + Mode-B tree (~40 KB)<br/>Zero raw flows shared"]
        OT["Empirical-Marginal Sinkhorn-OT<br/>b_coarse = Q_k(X_anc).mean(0)"]
        G2["Two-Tier Trust Guard:<br/>1) Bonferroni Permutation G-Test Gate<br/>2) Per-Class Purity r_{k,c} (tau_pur=0.05)<br/>3) Cross-Fit Inv-Brier Precision Weights w_k"]
        CV["Stratified 5-Fold Anchor CV:<br/>Select (lam_rel, beta)"]
        RHO["Shrinkage-MLE Projective Shift rho_k<br/>Analytic L-BFGS-B + LRT Gate (tau_lrt=0.01)"]
        FR --> EX
        GB --> EX
        EX --> OT
        EX --> G2
        G2 --> CV
        G2 --> RHO
        OT --> RHO
    end

    subgraph S3["Stage 3: Exact Tomography & Standalone Edge Distillation"]
        HP["OOF-Calibrated Hybrid Local Prior p^(0)(x)<br/>FedRep Proto+LR Probe + Local LightGBM"]
        MM["Exact Projective PA-RL MM (Theorem 2)<br/>Vectorized Safeguarded Newton-Bisection<br/>+ Per-Sample Cauchy IRLS (R_irls=2)"]
        KD["Exact-KL Mass-Preserving Row Expansion<br/>(P_soft > 0.02, certainty weight psi_n, alpha_anc=0.25)"]
        STU["Standalone LightGBM Edge Student<br/>3.1-4.7 MB | 0.26-0.39 ms/flow CPU | 0 Peer Queries"]
        HP --> MM
        OT --> MM
        RHO --> MM
        G2 --> MM
        CV --> MM
        MM --> KD
        R0 --> KD
        KD --> STU
    end
```

### 4.1 Wire-Format & Privacy Boundary (Strict Information Accounting)

| Transfer Direction | Payload | Format / Dtype | Frequency | Raw Flows Shared? |
|---|---|---|---|:---:|
| Peers $\leftrightarrow$ Coordinator (Stage 1) | `TabularBackbone` parameter deltas $\Delta \theta_k^{(r)}$ | Dense `float32` tensor | $R = 20$ FL rounds | **No** |
| Peer $k \to$ Recipient $0$ (Mode A) | Private coarse `ScaledLinear` head $(W_k, b_k, s_k)$ | `float32` array (~2.5 KB/peer) | Once after Stage 1 | **No** |
| Peer $k \to$ Recipient $0$ (Mode B) | Compact local coarse `LightGBM` booster (`60` trees, `15` leaves) | Text/binary model dump (~40 KB/peer) | Once after Stage 1 | **No** |
| Recipient $0 \to$ Peers (Inference) | **None** | — | 0 queries at runtime | **No** |

*Note on Stage-1 Privacy Scope:* TomoTax prevents raw-flow centralization and inference-time query leakage. Formal $(\varepsilon, \delta)$-differential privacy on Stage-1 gradients or Mode-B tree splits is orthogonal and left as a manuscript-scale hardening extension (§14).

*Note on Pruned Components:* Based on controlled dev PoCs (`seeds [0, 1, 2]`), three candidate mechanisms were **explicitly pruned or demoted** rather than retained: (i) `nullspace_constrained_propagation` (PoC-3: `0.00 / -0.03 / -0.86 pp`), (ii) `cg_tlb` as primary fusion operator (lost to `parl_mm` on `7/8` PoC-1b and `4/4` PoC-2 cells; retained as ablation), and (iii) `saerens_em` as Macro-F1 default (retained strictly as an optional low-FPR deployment mode; §11.4).

---

## 5. Formal Problem Formulation & Assumptions

### 5.1 Notation

| Symbol | Domain | Definition |
|---|---|---|
| $K$ | $\mathbb{N}$ | Number of peer organizations ($k \in \{1, \dots, K\}$); recipient is site $0$ |
| $C$ | $\mathbb{N}$ | Number of recipient fine-grained threat classes ($c \in \{0, \dots, C-1\}$, benign index $b_0$) |
| $G_k$ | $\mathbb{N}$ | Number of peer $k$'s coarse taxonomy labels ($g \in \{0, \dots, G_k-1\}$) |
| $\mathcal{D}_0^{\text{anc}}$ | $(\mathbf{x}_i, y_i)_{i=1}^{N_{\text{anc}}}$ | Recipient fine-labeled anchor set ($m$ shots/class; $N_{\text{anc}} \le mC$) |
| $\mathcal{D}_0^{\text{unlab}}$ | $(\mathbf{x}_n)_{n=1}^{N_u}$ | Recipient unlabeled local traffic pool used for offline tomography & distillation |
| $\mathcal{D}_k$ | $(\mathbf{x}_j, g_j)_{j=1}^{N_k}$ | Peer $k$'s strictly local coarsely labeled traffic dataset |
| $M_k$ | $\{0,1\}^{C \times G_k}$ (row-stochastic) | Unknown ground-truth taxonomy matrix of peer $k$ ($M_k[c, g] = P_k(G=g \mid Y=c)$) |
| $A_k, \hat{M}_k$ | $\Delta_G^C$ | Estimated effective soft channel matrix mapping fine posterior $p(x)$ to peer coarse space |
| $M_{\text{stack}}$ | $\mathbb{R}^{C \times \sum_k G_k}$ | Horizontal concatenation $[M_1 \mid M_2 \mid \cdots \mid M_K]$ |
| $\pi_0, \pi_k$ | $\Delta^C$ | Fine-class prior distributions at recipient $0$ and peer $k$ |
| $\rho_k$ | $\mathbb{R}_{\ge 0}^C$ | Projective label-shift ratio $\rho_{k,c} = \pi_{k,c} / \pi_{0,c}$ (with $\rho_{k,c}=0$ for missing classes) |
| $B_k$ | $\mathbb{R}_{\ge 0}^{C \times G_k}$ | Shifted forward matrix $B_k = \operatorname{diag}(\rho_k) A_k$ |
| $p^{(0)}(x)$ | $\Delta^C$ | Recipient's calibrated local fine-grained prior posterior |
| $q_k(x)$ | $\Delta^{G_k}$ | Peer $k$'s unadjusted coarse posterior predicted on flow $x$ (50/50 Mode-A + Mode-B blend) |
| $w_k$ | $[0.25, 2.5] \cup \{0\}$ | Stage-2 global peer trust weight (0 if rejected by permutation G-test) |
| $r_{k,c}$ | $[0, 1]$ | Per-class conditional-entropy purity reliability of peer $k$ on fine class $c$ |
| $\lambda$ | $\mathbb{R}_{>0}$ | Prior regularization strength ($\lambda_{\text{abs}} = \lambda_{\text{rel}} \sum_{k \in \mathcal{A}} w_k$) |

### 5.2 Explicit Assumptions

- **A1 (Shared Feature Schema & Aligned Representation):** All organizations extract compatible flow feature vectors (or aligned Stage-1 embeddings $z = f_\theta(x) \in \mathbb{S}^{d-1}$) over the same network-layer phenomenon.
- **A2 (Class-Conditional Invariance under Label Shift):** Across recipient and peers, $P_k(X \mid Y=c) \approx P_0(X \mid Y=c)$ while class priors $\pi_k \neq \pi_0$ may differ arbitrarily (including $\pi_{k,c}=0$ for absent threat families). Real cross-device violation of A2 is explicitly stress-tested on `N-BaIoT` (9 physical devices).
- **A3 (Minimal Anchor Coverage):** Recipient $0$ possesses at least $m \ge 2$ (tested at $m \in \{5, 10, 20\}$) labeled anchor flows per fine class to support Stage-2 G-test, cross-fit CV, and `Sinkhorn-OT`.
- **A4 (Honest Peer Non-Degeneracy):** At least one active peer has a non-trivial taxonomy ($\text{rank}(A_k) > 1$); rank-1 spammers are safely neutralized without breaking recovery.
- **A5 (Byzantine Majority Bound for Residual Consensus):** Stage-3 per-sample Cauchy IRLS requires a strict honest majority ($f < K/2$) among *active* peers for the median residual $d_k(x)$ to come from an honest peer. This is necessary, not sufficient: on `nbaiot` with $f = 2/6$ the backdoor still lowers Macro-F1 from `0.710` to `0.647`.
- **A6 (Zero Raw-Flow Sharing & Zero Runtime Queries):** Raw flows $\mathcal{D}_k$ never leave site $k$, and inference executes purely locally on site $0$'s edge student.

---

## 6. Complete Mathematical Definitions, Theorems & Proofs

### 6.1 Proposition 1 (Corrected Vertex vs. Interior Tomographic Identifiability)

Let $M_{\text{stack}} = [M_1 \mid \cdots \mid M_K] \in [0, 1]^{C \times D}$ with row-stochastic blocks ($M_k \mathbf{1}_{G_k} = \mathbf{1}_C$), and consider noiseless IID observations $q_{\text{stack}} = M_{\text{stack}}^\top p$ over the simplex $\Delta^C = \{p \ge 0 : \mathbf{1}_C^\top p = 1\}$.

1. **Vertex (Pure-Class) Identifiability:** Every simplex vertex $\mathbf{e}_c \in \Delta^C$ is the *unique* solution in $\Delta^C$ to $M_{\text{stack}}^\top p = M_{\text{stack}}[c, :]^\top$ **if and only if** row $c$ is not in the convex hull of the other rows. For hard partition views (each $M_k$ is 0/1), this is the same as the rows being pairwise distinct (no two classes share the same codeword across all views), *even when* $\operatorname{rank}(M_{\text{stack}}) < C$.
2. **Interior Simplex Identifiability:** Every interior posterior $p \in \operatorname{int}(\Delta^C)$ is uniquely recoverable from $q_{\text{stack}}$ **if and only if** $\operatorname{rank}(M_{\text{stack}}) = C$.

**Proof.**
*(1, Binary/hard partition views)* Let $p \in \Delta^C$ satisfy $M_{\text{stack}}^\top p = M_{\text{stack}}[c, :]^\top$. For every view $k$, let $g_k(c)$ be the unique column where $M_k[c, g_k(c)] = 1$. Then $\sum_{c' : g_k(c') = g_k(c)} p_{c'} = 1$, forcing $p_{c'} = 0$ for every class $c'$ that disagrees with $c$ on view $k$. Taking the intersection over all $k = 1, \dots, K$, the support of $p$ is restricted to the equivalence class $\mathcal{E}(c) = \{c' : M_{\text{stack}}[c', :] = M_{\text{stack}}[c, :]\}$. Thus $p = \mathbf{e}_c$ is uniquely forced iff $\mathcal{E}(c) = \{c\}$ for all $c$. *(General case)* If $p \neq \mathbf{e}_c$ solves the system, then $p_c < 1$, and moving the $p_c$ term to the other side writes row $c$ as a convex combination of the other rows. Conversely, any such combination gives a second solution.
*(2)* For any $p \in \operatorname{int}(\Delta^C)$, there exists $\epsilon > 0$ such that $p + \delta \in \Delta^C$ for all $\delta \in \ker(M_{\text{stack}}^\top)$ with $\|\delta\|_\infty < \epsilon$ (since row-stochasticity guarantees $\mathbf{1}_C^\top \delta = \frac{1}{K} \mathbf{1}_D^\top M_{\text{stack}}^\top \delta = 0$). Hence $p$ is uniquely determined iff $\ker(M_{\text{stack}}^\top) = \{0\}$, i.e., $\operatorname{rank}(M_{\text{stack}}) = C$. $\blacksquare$

*Practical implication:* Real IoT threat taxonomies with rank $< C$ (e.g., `TON-IoT` rank `9/10`, `Edge-IIoTset` rank `11/15`, `CIC-IoT-2023` rank `8/13`) still uniquely pinpoint all non-colliding pure threat classes—and TomoTax diagnoses exact `inseparable_pairs` via `code_statistics()`.

### 6.2 Proposition 2 (Output-Code Corruption Tolerance)

For hard partition views defining class codewords $c \mapsto (g_1(c), \dots, g_K(c))$ with minimum pairwise Hamming distance $d_{\min} = \min_{i \neq j} \sum_{k=1}^K \mathbb{I}[g_k(i) \neq g_k(j)]$, minimum-distance decoding recovers the exact true class under any $t$ adversarial view corruptions and $e$ view erasures (abstentions) whenever $2t + e < d_{\min}$.

**Proof.** Deleting $e$ erased coordinates reduces minimum distance between distinct codewords to at least $d_{\min} - e$. Any $t$ bit/symbol flips displace the observed vector by Hamming distance $\le t$ from the true codeword, while by the triangle inequality its distance to every competing codeword is at least $(d_{\min} - e) - t > t$. $\blacksquare$

### 6.3 Proposition 3 (Spammer Neutrality)

If peer $k$ acts as an input-independent spammer with rank-1 effective channel $A_k = \mathbf{1}_C u_k^\top$ ($u_k \in \Delta^{G_k}$), then for any posterior $p \in \Delta^C$, any shift vector $\rho_k \ge 0$ with $\rho_k^\top p > 0$, and any observation $q_k(x)$, the peer's projective forward prediction is constant:
$$\frac{(B_k^\top p)_g}{\rho_k^\top p} = \frac{\sum_c p_c \rho_{k,c} u_{k,g}}{\sum_c p_c \rho_{k,c}} = u_{k,g},$$
which is strictly independent of $p$. Therefore $\nabla_p \operatorname{KL}(q_k(x) \| (B_k^\top p)/(\rho_k^\top p)) \equiv \mathbf{0}$, and peer $k$ exerts **zero influence** on `fuse_parl_mm`, `fuse_iproj_f1`, `fuse_proj_iproj`, and `fuse_cg_tlb`. $\blacksquare$

### 6.4 Theorem 1 (Bayes-Exact Projective Non-IID Forward Model)

Assume class-conditional invariance (A2): $P_k(X \mid Y=c) = P_0(X \mid Y=c)$ for all $c$, with site priors $\pi_0, \pi_k \in \Delta^C$ ($\pi_{0,c} > 0$). Let $\rho_{k,c} = \pi_{k,c} / \pi_{0,c} \ge 0$, $A_k[c,g] = P_k(G_k = g \mid Y=c)$, and $B_k = \operatorname{diag}(\rho_k) A_k$. Then the true coarse posterior trained on peer $k$'s local distribution satisfies:
$$q_k^\star(g \mid x) = P_k(G_k = g \mid X = x) = \frac{(B_k^\top p_0(x))_g}{\rho_k^\top p_0(x)},$$
where $p_0(x) = P_0(Y \mid X=x)$.

**Proof.** By Bayes' rule and A2, $P_k(Y=c \mid x) \propto P_k(x \mid c)\pi_{k,c} = P_0(x \mid c)\rho_{k,c}\pi_{0,c} \propto \rho_{k,c} p_{0,c}(x)$. Normalizing gives $P_k(Y=c \mid x) = \frac{\rho_{k,c} p_{0,c}(x)}{\sum_{c'} \rho_{k,c'} p_{0,c'}(x)} = \frac{\rho_{k,c} p_{0,c}(x)}{\rho_k^\top p_0(x)}$. Marginalizing over $Y$ via $A_k$ yields $P_k(G_k=g \mid x) = \sum_c P_k(Y=c \mid x) A_k[c,g] = \frac{\sum_c p_{0,c}(x) B_k[c,g]}{\rho_k^\top p_0(x)} = \frac{(B_k^\top p_0(x))_g}{\rho_k^\top p_0(x)}$. $\blacksquare$

**Scale-Invariant Shrinkage-MLE Estimator of $\hat\rho_k$ & LRT Safety Gate:**
Because $\frac{(B_k^\top p)_g}{\rho_k^\top p}$ is invariant to positive scaling of $\rho_k$, we parameterize $\rho_k = \exp(\phi_c)$ with zero-mean centering $\phi_c = \phi - \bar\phi \mathbf{1}_C$ and minimize over $\phi \in [-4, 4]^C$:
$$J_k(\phi) = \sum_{n=1}^{N_u} \tilde{\psi}_n \operatorname{KL}\!\left(q_k(x_n) \;\Big\|\; \frac{B_k(\phi)^\top \hat{p}_n}{\rho_k(\phi)^\top \hat{p}_n}\right) + \frac{\eta_\rho}{2} \|\phi\|_2^2,$$
where $\tilde{\psi}_n = \psi_n / \sum_m \psi_m$ with certainty weights $\psi_n = (1 - H(\hat{p}_n)/\log C)^2$. Its exact analytic gradient with respect to $\phi$ (accounting for centering) is:
$$g_c^{\text{raw}} = \sum_{n=1}^{N_u} \tilde{\psi}_n \, \hat{p}_{n,c} \rho_{k,c} \left[ \frac{1}{\rho_k^\top \hat{p}_n} - \sum_{g=1}^{G_k} \frac{q_{k,g}(x_n) A_k[c,g]}{(B_k^\top \hat{p}_n)_g} \right], \qquad \nabla_\phi J_k = \left(g^{\text{raw}} - \bar{g}^{\text{raw}} \mathbf{1}_C\right) + \eta_\rho \phi.$$
Solved by `L-BFGS-B` (`maxiter=25`, `ftol=1e-8`). **LRT IID-Safety Gate:** Compute $\Delta J_k = J_k(\mathbf{0}) - J_k(\hat\phi)$. Accept Non-IID shift $\hat\rho_k^{\text{raw}} = \exp(\hat\phi_c)$ iff $\Delta J_k > \tau_{\text{LRT}}$ (`0.01`); otherwise clamp $\hat\rho_k^{\text{raw}} = \mathbf{1}_C$. Finally modulate by per-class purity: $\hat\rho_{k,c} = r_{k,c}\,\hat\rho_{k,c}^{\text{raw}} + (1 - r_{k,c})\,\varepsilon_\rho$ ($\varepsilon_\rho = 10^{-3}$).

### 6.5 Theorem 2 (Exact Projective PA-RL MM Convergence & Newton Bracket)

For any flow $x$ with calibrated prior $p^{(0)} \in \operatorname{int}(\Delta^C)$, active peer posteriors $\{q_k \in \Delta^{G_k}\}_{k \in \mathcal{A}}$, nonnegative weights $\{w_k > 0\}$, effective channels $\{A_k\}$, shift vectors $\{\rho_k \in \mathbb{R}_{\ge 0}^C\}$, $B_k = \operatorname{diag}(\rho_k) A_k$, and $\lambda \ge 0$, define the **Projective PA-RL objective**:
$$\mathcal{L}(p) = \sum_{k \in \mathcal{A}} w_k \operatorname{KL}\!\left(q_k \;\Big\|\; \frac{B_k^\top p}{\rho_k^\top p}\right) + \lambda \operatorname{KL}(p^{(0)} \| p), \qquad p \in \Delta^C.$$
Expanding the KL terms and dropping constants independent of $p$ yields:
$$\mathcal{L}(p) = \text{const} - \sum_{k \in \mathcal{A}} w_k \sum_{g=1}^{G_k} q_{k,g} \log\left(\sum_{c=1}^C p_c B_k[c,g]\right) + \sum_{k \in \mathcal{A}} w_k \log\left(\sum_{c=1}^C p_c \rho_{k,c}\right) - \lambda \sum_{c=1}^C p_c^{(0)} \log p_c.$$

**Majorizer Construction at iterate $p^{(t)} > 0$:**
1. *Numerator terms (concavity of $\log$ via Jensen's inequality):* Let $\gamma_{k,g,c}^{(t)} = \frac{p_c^{(t)} B_k[c,g]}{(B_k^\top p^{(t)})_g}$ (so $\sum_c \gamma_{k,g,c}^{(t)} = 1$). Then:
   $$-\log\left(\sum_c p_c B_k[c,g]\right) \le -\sum_c \gamma_{k,g,c}^{(t)} \log p_c + \text{const}^{(t)}.$$
2. *Denominator terms (concavity of $\log$ via first-order tangent bound):*
   $$\log(\rho_k^\top p) \le \log(\rho_k^\top p^{(t)}) + \frac{\rho_k^\top (p - p^{(t)})}{\rho_k^\top p^{(t)}} = \sum_c \frac{\rho_{k,c}}{\rho_k^\top p^{(t)}} p_c + \text{const}^{(t)}.$$

Combining both yields a strictly convex separable surrogate on $\Delta^C$:
$$\mathcal{Q}(p \mid p^{(t)}) = \text{const}^{(t)} - \sum_{c=1}^C a_c^{(t)} \log p_c + \sum_{c=1}^C b_c^{(t)} p_c \;\ge\; \mathcal{L}(p), \qquad \mathcal{Q}(p^{(t)} \mid p^{(t)}) = \mathcal{L}(p^{(t)}),$$
where:
$$a_c^{(t)} = \lambda p_c^{(0)} + p_c^{(t)} \sum_{k \in \mathcal{A}} w_k \sum_{g=1}^{G_k} \frac{q_{k,g} B_k[c,g]}{(B_k^\top p^{(t)})_g}, \qquad b_c^{(t)} = \sum_{k \in \mathcal{A}} w_k \frac{\rho_{k,c}}{\rho_k^\top p^{(t)}}.$$

**Theorem 2 Guarantees:**
1. **Unique Closed-Form KKT Minimizer:** Setting $\frac{\partial}{\partial p_c}\big[\mathcal{Q}(p \mid p^{(t)}) + \nu(\sum_{c'} p_{c'} - 1)\big] = 0$ gives the unique strictly positive update:
   $$p_c^{(t+1)} = \frac{a_c^{(t)}}{b_c^{(t)} + \nu^\star},$$
   where $\nu^\star$ is the unique root of the strictly decreasing function $g(\nu) = \sum_{c=1}^C \frac{a_c^{(t)}}{b_c^{(t)} + \nu} - 1 = 0$ on $(-b_{\min}, +\infty)$.
2. **Exact Safeguarded Newton-Bisection Bracket:** Let $b_{\min} = \min_c b_c^{(t)}$, $b_{\max} = \max_c b_c^{(t)}$, $A_{\text{sum}} = \sum_c a_c^{(t)}$, and $c_{\min} = \arg\min_c b_c^{(t)}$. Then $\nu^\star \in [\nu_{\text{lo}}, \nu_{\text{hi}}]$ where:
   $$\nu_{\text{lo}} = \max\!\left(-b_{\min} + a_{c_{\min}}^{(t)},\; A_{\text{sum}} - b_{\max}\right), \qquad \nu_{\text{hi}} = A_{\text{sum}} - b_{\min}.$$
   *Proof of bracket:* At $\nu_{\text{lo},1} = -b_{\min} + a_{c_{\min}}$, the single term $a_{c_{\min}} / (b_{\min} + \nu_{\text{lo},1}) = 1$, and all other terms are strictly positive, so $g(\nu_{\text{lo},1}) > 0$. At $\nu_{\text{lo},2} = A_{\text{sum}} - b_{\max}$, every denominator satisfies $b_c + \nu \le A_{\text{sum}}$, so $g(\nu_{\text{lo},2}) \ge \sum_c a_c / A_{\text{sum}} - 1 = 0$. At $\nu_{\text{hi}} = A_{\text{sum}} - b_{\min}$, every denominator satisfies $b_c + \nu \ge A_{\text{sum}}$, so $g(\nu_{\text{hi}}) \le 0$. Monotonicity of $g$ implies $\nu^\star \in [\nu_{\text{lo}}, \nu_{\text{hi}}]$. $\blacksquare$
3. **Strict Monotonic Descent:** By the MM inequality, $\mathcal{L}(p^{(t+1)}) \le \mathcal{Q}(p^{(t+1)} \mid p^{(t)}) \le \mathcal{Q}(p^{(t)} \mid p^{(t)}) = \mathcal{L}(p^{(t)})$, with strict inequality whenever $p^{(t+1)} \neq p^{(t)}$.
4. **IID Fast Path:** When $\rho_k = \mathbf{1}_C$ for all $k$ (or numerically $\max_c b_c - \min_c b_c < 10^{-8}$), $b_c^{(t)}$ is constant across $c$ and the update collapses directly to $p_c^{(t+1)} = a_c^{(t)} / \sum_{c'} a_{c'}^{(t)}$ with zero root-finding.
5. **Exact Noiseless Recovery:** Let $\lambda = 0$ and $q_k = (B_k^\top p^\star)/(\rho_k^\top p^\star)$. Then $\mathcal{L}(p) = 0$ (up to the dropped constant) exactly when $(B_k^\top p)/(\rho_k^\top p) = q_k$ for every $k$.
   - *IID case ($\rho_k = \mathbf{1}_C$):* if $\operatorname{rank}(M_{\text{stack}}) = C$, $p^\star$ is the unique global minimizer.
   - *Label-shift case:* full rank of $M_{\text{stack}}$ is **not** enough. $p^\star$ is the unique minimizer iff no other $p \in \Delta^C$ satisfies $(B_k - \rho_k q_k^\top)^\top p = 0$ for all $k$. For example, if every peer lacks class $c$ ($\rho_{k,c} = 0$ for all $k$), moving mass between $p^\star$ and $\mathbf{e}_c$ leaves every $q_k$ unchanged, so only the prior term can determine $p_c$.
6. **What descent does not guarantee:** In the IID case $\mathcal{L}$ is convex. With general $\rho_k$ the terms $\log(\rho_k^\top p)$ are concave, so $\mathcal{L}$ can be non-convex. Descent then does not imply convergence to the global minimizer, and the result can depend on the starting point $p^{(0)}$.

### 6.6 Empirical-Marginal `Sinkhorn-OT` Channel Recovery

From anchor fine labels $Y_{\text{anc}} \in \{0,1\}^{N_{\text{anc}} \times C}$ and peer $k$'s coarse predictions $Q_{\text{anc},k} \in \Delta_{G_k}^{N_{\text{anc}}}$, compute the raw empirical joint $J_k = Y_{\text{anc}}^\top Q_{\text{anc},k}$ and $T_{\text{raw}} = J_k / \sum J_k$. Set smoothed fine prior $a = (1-\alpha_s)\,\bar{y}_{\text{anc}} + \alpha_s \frac{\mathbf{1}_C}{C}$ ($\alpha_s = 0.25$) and **empirical coarse marginal** $b_{\text{coarse}} = \frac{1}{N_{\text{anc}}} \sum_{i=1}^{N_{\text{anc}}} q_k(x_i)$. Define cost $C_{\text{OT}} = -\log(T_{\text{raw}} + 10^{-6}) - \min(-\log(T_{\text{raw}} + 10^{-6}))$ and kernel $K = \exp(-C_{\text{OT}} / \varepsilon_{\text{OT}})$ ($\varepsilon_{\text{OT}} = 0.12$). Run $50$ Sinkhorn scaling iterations $u \leftarrow a / (Kv),\; v \leftarrow b_{\text{coarse}} / (K^\top u)$ to obtain $T_{\text{OT}} = \operatorname{diag}(u) K \operatorname{diag}(v)$, then row-normalize with floor $\varepsilon_f = 10^{-3}$:
$$\hat{M}_k[c, g] = \frac{\max(T_{\text{OT}}[c, g] / \sum_{g'} T_{\text{OT}}[c, g'],\; \varepsilon_f)}{\sum_{g''} \max(T_{\text{OT}}[c, g''] / \sum_{g'} T_{\text{OT}}[c, g'],\; \varepsilon_f)}.$$
*Why empirical marginals matter:* Using $b_{\text{coarse}} = \bar{q}_k$ rather than a uniform target marginal preserves true unbalanced group sizes (e.g., `MEGA` holding 7/10 classes vs. singleton `RANS` holding 1/10 class). Empirically, this cuts channel `M_L1` by **`2.3×`–`4.0×`** over both `MAP-EM` and `Dirichlet-MAP` (§11.4).

### 6.7 Stage-2 Statistical Trust Guards (Used in the PoC; Replaced by §6.10)

1. **Bonferroni-Safeguarded Permutation G-Test Gate:** Form contingency table $T_{\text{obs}}[c, g] = \sum_{i=1}^{N_{\text{anc}}} \mathbb{I}[y_i = c \land \arg\max q_k(x_i) = g]$ and compute $G_{\text{obs}} = 2 \sum_{T>0} T_{\text{obs}} \log(T_{\text{obs}} / E)$ where $E[c, g] = (\sum_{g'} T_{c,g'})(\sum_{c'} T_{c',g}) / N_{\text{anc}}$. Permute $y_{\text{anc}}$ $B$ times (preserving exact row/column marginals) to obtain $p_k = \frac{1 + \sum_{b=1}^B \mathbb{I}[G_b \ge G_{\text{obs}} - 10^{-12}]}{B + 1}$. Compare against $\alpha_{\text{eff}} = \alpha / K$ ($\alpha = 0.05$). **Auto-scaling invariant:** if $1/(B+1) > \alpha_{\text{eff}}$, automatically raise $B \leftarrow \min(4999, \max(B, \lceil 2/\alpha_{\text{eff}} \rceil))$. *Exact property:* invariant to any bijective column permutation of $q_k$ (harmless derangements pass with identical $G_{\text{obs}}$ and $p_k$), while a peer whose predictions are independent of the labels passes with probability at most $\alpha/K$.
2. **Per-Class Conditional-Entropy Purity $r_{k,c}$:** From row-normalized soft anchor joint $J_k[c, :] = \frac{1}{|I_c|} \sum_{i \in I_c} q_k(x_i)$, compute $\text{Pur}_{k,c} = \operatorname{clip}\!\left(1 - \frac{H(J_k[c,:])}{\log G_k},\, 0,\, 1\right)$ and $r_{k,c} = \mathbb{I}[\text{Pur}_{k,c} \ge \tau_{\text{pur}}] \sqrt{\frac{\max(\text{Pur}_{k,c} - \tau_{\text{pur}}, 0)}{1 - \tau_{\text{pur}}}}$ with $\tau_{\text{pur}} = 0.05$ (for $G_k = 1$, $r_{k,c} = 0$). Honest coarse merges retain $\text{Pur}_{k,c} \approx 1$; targeted partial-class stochastic flips collapse $\text{Pur}_{k,c} \to 0$.
3. **Cardinality-Neutral Cross-Fit Inverse-Brier Precision Weights $w_k$:** Over $F = \min(5, \min_c |I_c|)$ stratified folds of $\mathcal{D}_0^{\text{anc}}$, fit `Dirichlet-MAP` ($\beta = 0.25$) on training folds and measure out-of-fold squared error $e_k = \frac{1}{N_{\text{anc}}} \sum_i \|q_k(x_i) - A_k^{(-f)}[y_i, :]\|_2^2$. Passing peers receive $w_k = \operatorname{clip}\!\left(\frac{(e_k + \delta)^{-1}}{\text{mean}_{j \in \mathcal{A}} (e_j + \delta)^{-1}},\, 0.25,\, 2.5\right)$ ($\delta = 0.05$); rejected peers receive $w_k = 0$.

### 6.8 Stage-3 Per-Sample Cauchy IRLS & Exact-KL Edge Distillation

- **Cauchy IRLS Residual Guard:** When $|\mathcal{A}| \ge 3$, run $R_{\text{irls}} = 2$ outer reweighting passes after initial `PA-RL MM` warm-start (`T_warm=30`, `T_inner=12`). For each sample $n$ and active peer $k$, compute the projective KL residual $d_{n,k} = \max\!\left(0,\, \operatorname{KL}\!\left(q_k(x_n) \| (B_k^\top p_n)/(\rho_k^\top p_n)\right)\right)$, adaptive MAD-like scale $\delta_n = \max(0.25,\, 2.5 \operatorname{median}_{k \in \mathcal{A}} d_{n,k})$, and update $w_{n,k} = \frac{w_k}{1 + (d_{n,k}/\delta_n)^2}$.
  *Breakdown point:* Because $\operatorname{median}_k d_{n,k}$ resists up to $\lfloor (|\mathcal{A}|-1)/2 \rfloor$ corrupted peers, an honest majority ($f < |\mathcal{A}|/2$) is necessary for IRLS to help. It is not sufficient in practice (§11.4).
- **Exact-KL Weighted `LightGBM` Distillation (Mass-Preserving Row Expansion):** Given tomographic soft posteriors $P_{\text{soft}} \in \Delta^{N_u \times C}$ and certainty weights $\psi_n = \operatorname{clip}(1 - H(P_{\text{soft}}[n,:])/\log C,\, 0.15,\, 1.0)$, expand each unlabeled flow into weighted pairs $\{(x_n, c, \psi_n P_{\text{soft}}[n,c]) : P_{\text{soft}}[n,c] > 0.02\}$, normalized so total unlabeled mass equals $(1 - \alpha_{\text{anc}})(N_u + N_{\text{anc}})$ and class-balanced anchor mass equals $\alpha_{\text{anc}}(N_u + N_{\text{anc}})$ ($\alpha_{\text{anc}} = 0.25$). Training multi-class `LightGBM` with weighted log-loss minimizes the **exact weighted soft cross-entropy** $\sum_n \psi_n \sum_{c : P_{n,c} > 0.02} P_{n,c} (-\log f_c(x_n))$ natively in C++ without custom gradients.

### 6.9 RQ3 Information-Gain Diagnostic & Optional Saerens Label-Shift EM

- **Per-Class Information Gain:** $\text{IG}(x) = \operatorname{KL}(\hat{p}(x) \| p^{(0)}(x))$. Averaging over test flows with $\arg\max_c p_c^{(0)}(x) = c$ yields $\overline{\text{IG}}_c$, which correlates with per-class F1 gain over the local prior $p^{(0)}$ on `ton_net m=10` (Spearman $\rho = 0.589, p = 6.68 \times 10^{-6}$, §11.4).
- **Optional Saerens EM (Low-FPR Mode):** For benign-dominated operational shifts (e.g., 90% benign traffic), running Saerens et al. (2002) EM ($P^{\text{adj}}_{n,c} \propto P_{n,c} \hat\pi_c / \pi_{\text{src},c}$, $\hat\pi_c \leftarrow \text{mean}_n P^{\text{adj}}_{n,c}$) is exposed via `use_saerens_em=True`. It is **disabled by default** for Macro-F1 optimization because it can sharply lower Benign FPR while sacrificing Macro-F1 on real cross-device shifts (`N-BaIoT`: FPR `0.0005 → 0.0000`, F1 `0.729 → 0.666`).

### 6.10 Redesigned Defense (for the Full Implementation)

This design replaces the G-test gate, the purity score, the inverse-Brier weights (§6.7) and the Cauchy IRLS pass (§6.8). Those sections stay because the results in §11 used them. In Stage 1, norm clipping and the representation gate are unchanged and need their own ablation.

**Why the old guard failed (dev seeds `[0, 1, 2]`):**

- **It rewards noise.** Inverse-Brier weights measure how closely a peer matches its own class averages. A peer trained on random labels gives nearly the same answer for every flow, so it matches well. On `ton_net` such peers got weights of `1.35`–`1.40`, and honest peers `0.59`–`0.69`.
- **The G-test does not catch noise peers.** It passed 17 of 18 peers trained on random labels. A model trained on noise still varies with its input, so its predicted class need not be independent of the true class.
- **The `backdoor_head` test is not realizable.** It leaves the recipient's anchors clean and picks flows by their true label. A TomoTax peer sends one fixed model, which cannot tell anchors from other flows.

**Step 1: Informative weights.** On the stratified anchor folds, let $A_k^{(-f)}$ be the `Dirichlet-MAP` channel ($\beta = 1$) and $\bar q_k^{(-f)}$ the peer's average answer, both from the training folds. Then
$$w_k = 1 - \frac{\sum_i \|q_k(x_i) - A_k^{(-f_i)}[y_i,:]\|_2^2}{\sum_i \|q_k(x_i) - \bar q_k^{(-f_i)}\|_2^2}, \qquad w_k \leftarrow 0 \text{ if } w_k < 0.02.$$
This is the held-out gain from knowing the class over always giving the peer's average answer. A peer that says nothing about the classes gets a weight near zero. Renaming a peer's labels does not change $w_k$ when smoothing treats all labels alike. If every weight is zero, use $p^{(0)}$.

**Step 2: Own-model check.** The recipient's prior $p^{(0)}$ is the only model it fully controls. For flow $x_n$, let $d_{n,k} = \operatorname{KL}\big(q_k(x_n) \,\|\, (B_k^\top p^{(0)}_n)/(\rho_k^\top p^{(0)}_n)\big)$, using the same smoothed $p^{(0)}$ as the solver. Let $\tau_k$ be the 99th percentile of the same quantity on held-out anchors (floor $10^{-3}$, $\rho_k = \mathbf{1}_C$). Then
$$w_{n,k} = w_k \min\!\left(1, \frac{\tau_k}{d_{n,k}}\right).$$
Peers keep full weight unless they disagree with the recipient more than they normally do on its labeled flows. The solver (Theorem 2) then runs once with the fixed weights $w_{n,k}$ and $\lambda_{\text{abs}} = \lambda_{\text{rel}} \sum_k w_k$.

**Proposition 4 (Bounded peer influence).** Start the solver at $p^{(0)}$. Then every iterate $p_n$ satisfies
$$\operatorname{KL}\big(p^{(0)}_n \,\|\, p_n\big) \;\le\; \frac{\sum_k w_k \tau_k}{\lambda_{\text{rel}} \sum_k w_k},$$
for any number of malicious peers and any outputs $q_k(x_n)$, given the fixed $w_k$, $\tau_k$ and $\lambda_{\text{rel}}$.

**Proof.** Every term of $\mathcal{L}$ is nonnegative, so $\lambda_{\text{abs}} \operatorname{KL}(p^{(0)}_n \| p_n) \le \mathcal{L}(p_n)$. Theorem 2 gives $\mathcal{L}(p_n) \le \mathcal{L}(p^{(0)}_n) = \sum_k w_{n,k} d_{n,k} \le \sum_k w_k \tau_k$. Divide by $\lambda_{\text{abs}}$. $\blacksquare$

*What this does not give:* the bound is loose when $\lambda_{\text{rel}}$ is small (`N-BaIoT` often selects `0.01`). A malicious peer also influences $\tau_k$, $w_k$ and $\lambda_{\text{rel}}$ through its answers on the anchors. The bound limits movement away from $p^{(0)}$; it does not guarantee accuracy.

**Dev evidence (student Macro-F1, 3 datasets × 3 dev seeds, $m = 10$, 2 malicious peers):**

| Defense | Clean | Random labels | Renamed | Targeted relabeling | Reversed updates | Region backdoor | Triggered malware (simplified) | Mean of these 7 | Old `backdoor_head` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| No defense (`v3_noguard`, inverse-Brier weights) | `0.831` | `0.788` | `0.826` | `0.821` | `0.818` | `0.823` | `0.829` | `0.819` | `0.740` |
| Equal weights (with the G-test, which rarely acts) | `0.834` | `0.801` | `0.834` | `0.821` | `0.817` | `0.810` | `0.835` | `0.822` | `0.743` |
| Old guard | `0.826` | `0.785` | `0.820` | `0.813` | `0.824` | `0.821` | `0.824` | `0.816` | `0.743` |
| Informative weights only | `0.834` | `0.809` | `0.833` | `0.820` | `0.819` | `0.809` | `0.832` | `0.822` | `0.744` |
| **Informative weights + own-model check (chosen)** | `0.830` | `0.809` | `0.819` | `0.818` | `0.818` | `0.808` | `0.829` | `0.819` | `0.791` |

- **Supported on dev seeds:** `+2.1 pp` under random labels against `v3_noguard`, all of it from the informative weights. Part of this is repairing the flawed inverse-Brier weights: against plain equal weights the gain is only `+0.8 pp`.
- **Equal weights are the fair "no defense" baseline.** Across the seven realistic settings they average `0.822`, level with informative weights and `0.3 pp` above the chosen design.
- **Not shown:** an average gain over no defense in the seven realistic settings. The own-model check costs about `0.3 pp` there compared with the weights alone. Its gain is on the old backdoor test, which is not realizable.
- **Region backdoor:** the chosen design is `1.5 pp` below no defense.
- **`N-BaIoT`:** the recipient's own prior, distilled without peers, averages `0.724`, above every version that uses peers (`0.680`–`0.687`). Most of that gap comes from one seed.
- The triggered-malware test changed only the peers' answers, not the flow features. The 99th percentile was chosen after a one-seed screen.

**Threats to test in the full study:** random labels; renamed labels; targeted relabeling; reversed updates; a region backdoor that acts on every flow in the region, anchors included; malware that carries a trigger in its features; peers that know the defense and stay informative on average; and colluding peers. A harmful behavior that covers a share $\varepsilon$ of a class is missed by all $m$ independent anchors of that class with probability $(1-\varepsilon)^m$ (for $m = 10$, $\varepsilon = 0.26$: about 5%), so rare triggers must be tested directly. Use $K \in \{4, 8, 12\}$ and several malicious shares.

Scripts and raw results: `poc/defense_redesign/`.

**Rules fixed before the full study:**

1. Always report no defense (equal weights), informative weights only, and the full design side by side.
2. The defense is claimed only for attacks where it beats no defense on the new seeds after Holm correction.
3. It must cost no more than `0.5 pp` Macro-F1 on clean data, on average.
4. If the own-model check does not beat informative weights alone on any realizable attack, remove it from the method and report that.

---

## 7. Detailed Algorithms & Complete Pseudocode

### Algorithm 1: Stage 1 — Robust Coarse-LA FedRep + Mode-B Peer Experts

```text
Input:  Recipient anchors D_0^anc = (X_anc, y_anc); Peer local datasets {(X_k, y_coarse_k)}_{k=1}^K;
        Rounds R=20, hidden h=192, emb d=128, dropout=0.1, lr=3e-3, bs=512,
        tau_la=0.75, FedProx mu=0.01, kappa_norm=1.5, tau_rep=0.05, sigma_rep=0.025,
        ema_beta=0.7, e_gate=2, recip_w=1.0, Mode-B gbdt_weight=0.5.
Output: Frozen backbone theta_bb, recipient head h_0, peer coarse heads {h_k},
        optional Mode-B local coarse LightGBMs {T_k}, extracted outputs ext = [anc, unlab, te].

1. Initialize TabularBackbone theta_bb, recipient ScaledLinear h_0 (init_scale=8.0, clamp [1,25]),
   peer private ScaledLinear heads {h_k}, peer trust EMA alpha_k <- 1.0 for k=1..K.
2. Precompute peer log-priors lp_k = log((count(y_coarse_k) + 1) / (N_k + G_k)),
   and class-balanced recipient anchor weights w_cls = clip(mean(cnt) / cnt, 0.25, 4.0).
3. For r = 0 .. R-1:
   a. Cosine LR schedule: lr_r = lr * (0.2 + 0.8 * 0.5 * (1 + cos(pi * r / R))).
   b. Recipient update (3 local epochs, AdamW + FedProx mu):
      delta_0 <- Update(theta_bb, h_0, D_0^anc, weighted_CE + mu/2 * ||theta - theta_bb||^2) - theta_bb.
   c. For each peer k = 1 .. K (private head never leaves peer k):
      - Head step (1 epoch, frozen backbone): minimize CE(h_k(z) + tau_la * lp_k, y_coarse_k).
      - Body step (2 epochs, frozen head):    minimize CE(h_k(f_theta(x)) + tau_la * lp_k, y_coarse_k)
                                              + mu/2 * ||theta - theta_bb||^2, grad_clip=5.0.
      - delta_k <- theta_k - theta_bb.
   d. Adaptive Anchor-Bounded Norm Clipping:
      L_ref <- clip(median(||delta_0||, ||delta_1||, ..., ||delta_K||), 0.5*||delta_0||, 2.0*||delta_0||)
      delta_bar_k <- delta_k * min(1.0, kappa_norm * L_ref / (||delta_k|| + 1e-12)).
   e. Anchor LOO Representation-Separability Gate (every e_gate=2 rounds):
      s_curr <- LOO_CosineProtoMarginScore(theta_bb, X_anc, y_anc)
        where score = 0.5 * mean(all class margins) + 0.5 * mean(bottom-2 class margins).
      For k = 1 .. K:
        ds_k <- LOO_CosineProtoMarginScore(theta_bb + delta_bar_k, X_anc, y_anc) - s_curr
        u_k  <- I[ds_k >= -tau_rep] * exp(min(ds_k, 0) / sigma_rep)
        alpha_k <- ema_beta * alpha_k + (1 - ema_beta) * u_k.
   f. Aggregate:
      theta_bb <- theta_bb + (recip_w * delta_0 + sum_{k: alpha_k>1e-6} alpha_k * delta_bar_k)
                             / (recip_w + sum_k alpha_k).
4. Final head calibration on frozen theta_bb: 15 epochs for each h_k (with +tau_la*lp_k), 40 for h_0.
5. Mode-A inference: extract L2-norm embeddings Z and UNADJUSTED softmax Q_k^A = softmax(h_k(Z)).
6. Mode-B peer experts: on each peer k with >=2 coarse classes, fit local coarse LightGBM T_k
   (60 trees, 15 leaves, lr=0.08, class_weight='balanced') on (X_k, y_coarse_k).
   Blend Q_k <- (1 - gbdt_weight) * Q_k^A + gbdt_weight * T_k.predict_proba(X).
7. Return theta_bb, {h_k}, {T_k}, ext.
```

*Algorithms 2 and 3 describe the PoC. In the full implementation, §6.10 replaces Algorithm 2 steps 1b–1d and 2 (weights and trust; set $r_{k,c} = 1$) and the IRLS loop in Algorithm 3 step 2.*

### Algorithm 2: Stage 2 — Channel Recovery, Two-Tier Trust Guard & Projective Shift

```text
Input:  Anchor labels y_anc, extracted peer posteriors {Q_anc,k, Q_unlab,k}, local prior p^(0)_unlab.
        Params: eps_ot=0.12, sinkhorn_iters=50, gate_alpha=0.05, gate_perms=499,
        tau_pur=0.05, eta_rho=0.05, tau_lrt=0.01.
Output: Active peer set A, weights {w_k}, purity {r_{k,c}}, channels {M_hat_k},
        projective shifts {rho_hat_k}, selected lam_rel.

1. For k = 1 .. K (float64):
   a. J_k <- soft_anchor_joint(Q_anc,k, y_anc, C).
   b. gr_k <- permutation_g_test_gate(y_anc, Q_anc,k, C, K, alpha=0.05, B=499, bonferroni=True)
              (auto-scales B if 1/(B+1) > alpha/K).
   c. passed_k <- gr_k.passed.
   d. r_{k,c}  <- per_class_purity_reliability(J_k, tau_pur=0.05).
2. Cross-fit inverse-Brier precision weights:
   {w_k} <- crossfit_inverse_brier_weights({Q_anc,k}, y_anc, C, {passed_k}, beta=0.25, delta=0.05, F=5).
   A <- {k : w_k > 1e-8}. If A is empty: fall back cleanly to local prior p^(0) and skip to Alg 3 Step 4.
3. Select lam_rel via stratified 5-fold anchor CV (beta_grid=(1.0,) for Sinkhorn):
   lam_rel <- argmin_{l in (0.01, 0.03, 0.08, 0.20, 0.50, 1.20)} OOF_NLL(parl_mm, lam=l * sum_{k in A} w_k).
4. Empirical-Marginal Sinkhorn-OT channel initialization (for each k in A):
   T_raw <- (Y_anc^T Q_anc,k) / sum(Y_anc^T Q_anc,k)
   a_prior <- 0.75 * mean(Y_anc) + 0.25 * (1_C / C);  b_coarse <- mean(Q_anc,k, axis=0)
   M_hat_k <- row_normalize_with_floor(Sinkhorn(T_raw, a_prior, b_coarse, eps=0.12, iters=50), 1e-3).
5. One-pass Projective Shift Estimation (for each k in A):
   a. P_u <- fuse_parl_mm(p^(0)_unlab, {Q_unlab,k}, {M_hat_k}, {max(r_k, 1e-3)}, {w_k}, lam_abs, T_warm=30, irls=False).
   b. psi_n <- (1 - H(P_u[n]) / log C)^2.
   c. (rho_raw_k, delta_J, acc) <- L-BFGS-B_ShrinkageMLE(Q_unlab,k, M_hat_k, P_u, psi, eta_rho=0.05, maxiter=25).
   d. rho_base_k <- rho_raw_k if delta_J > tau_lrt else 1_C.
   e. rho_hat_k <- r_k * rho_base_k + (1 - r_k) * 1e-3.
6. Return A, {w_k}, {r_k}, {M_hat_k}, {rho_hat_k}, lam_rel.
```

### Algorithm 3: Stage 3 — Exact Projective PA-RL MM + IRLS + Standalone Edge Student

```text
Input:  Local data (X_anc, y_anc, X_unlab), Stage-1 embeddings Z, Stage-2 outputs (A, w, M_hat, rho_hat, lam_rel).
        Params: T_warm=30, T_inner=12, R_irls=2, alpha_anc=0.25, n_estimators=120.
Output: Standalone LightGBM edge classifier f_stu (0 peer queries at inference).

1. Fit OOF-calibrated Hybrid Local Prior p^(0)(x) strictly on recipient anchors (X_anc, Z_anc, y_anc):
   - p_fed <- LOO-temp-calibrated CosineProto + 50/50 L2-LogReg blend (C=3.0) on Z.
   - p_tree <- LightGBM(100 trees, 15 leaves, lr=0.05) on X.
   - gamma_tree <- argmin_{g in {0, 0.25, 0.5, 0.75, 1.0}} OOF_NLL((1-g)*log p_fed + g*log p_tree).
   - p^(0) <- softmax((1 - gamma_tree)*log p_fed + gamma_tree*log p_tree).
2. Exact Projective PA-RL MM with Cauchy IRLS (for n = 1..N_u in parallel, float64):
   Initialize P <- clip_simplex((1-1e-3)*p^(0) + 1e-3/C), W_{n,k} <- w_k, B_k <- diag(rho_hat_k) * M_hat_k.
   For outer = 0 .. R_irls (if |A| >= 3 else 0):
     T_it <- T_warm if outer == 0 else T_inner
     For t = 1 .. T_it:
       a_n <- lam_abs * p^(0)_n + P_n * sum_{k in A} W_{n,k} * ((q_{n,k} / max(P_n B_k, 1e-12)) @ B_k^T)
       b_n <- sum_{k in A} W_{n,k} * (rho_hat_k / max(P_n @ rho_hat_k, 1e-12))
       If max(b_n.max - b_n.min) < 1e-8:  P_n <- a_n / sum(a_n)      # exact IID fast path
       Else: solve sum_c a_{n,c} / (b_{n,c} + nu) = 1 via 10 safeguarded Newton-bisection steps
             on bracket [max(-b_min + a_{argmin b}, sum(a) - b_max), sum(a) - b_min];
             P_n <- normalize(max(a_n / max(b_n + nu, 1e-18), 1e-12)).
     If |A| >= 3 and outer < R_irls:
       d_{n,k} <- max(0, KL(q_{n,k} || (P_n B_k) / (P_n @ rho_hat_k)))
       delta_n <- max(0.25, 2.5 * median_k(d_{n,k}))
       W_{n,k} <- w_k / (1 + (d_{n,k} / delta_n)^2).
3. Optional low-FPR mode ONLY (default OFF): if use_saerens_em, P <- saerens_label_shift_em(P).
4. Exact-KL Weighted LightGBM Student Distillation:
   - psi_n <- clip(1 - H(P_n) / log C, 0.15, 1.0).
   - Expand (n, c) with P_{n,c} > 0.02 -> weight psi_n * P_{n,c}, rescaled to sum = (1-alpha_anc)*(N_u+N_anc).
   - Add class-balanced anchors (X_anc, y_anc), rescaled to sum = alpha_anc*(N_u+N_anc).
   - Fit LightGBM(objective='multiclass', n_estimators=120, lr=0.05, num_leaves=23,
                  min_child_samples=5, subsample=0.85, colsample_bytree=0.85).
5. Return standalone edge model f_stu.
```

---

## 8. Implementation Specifications (Zero-Ambiguity Blueprint)

### 8.1 Module Structure, Typed Contracts & Precision Boundary

The validated reference implementation resides in `poc/src_v3/` and maps cleanly into four self-contained modules:

| Module | Responsibility | Key Signatures & Shapes | Precision |
|---|---|---|---|
| `datasets.py` | Read-only loaders, identifier stripping, pre-split dedupe, taxonomy validation (`_make_M` fails loudly on empty cols / missing classes) | `load_{ton_net, edge_iiot, nbaiot, ciciot}(m_per_class, seed, ...) -> dict{X_anc[N_a,d], y_anc[N_a], X_unlab[N_u,d], X_te[N_t,d], y_te[N_t], sites[K], M_list[K], classes[C], benign_idx}` | `float32` features, `int64` labels, `float64` `M_true` |
| `math_core.py` | All code diagnostics, OT, guards, projective MLE, fusion operators, calibration, CV | `code_statistics(M_list) -> dict`<br/>`estimate_channel_sinkhorn(Q_anc[N_a,G], y_anc[N_a], C, G, eps_ot, n_iters) -> (M[C,G], J[C,G])`<br/>`permutation_g_test_gate(y_anc, Q_anc, C, K, alpha, B, bonferroni, rng) -> dict`<br/>`per_class_purity_reliability(J_k[C,G], tau_pur) -> (r[C], pur[C])`<br/>`crossfit_inverse_brier_weights(Q_anc_list, y_anc, C, passed_mask, ...) -> (w[K], errs[K])`<br/>`estimate_projective_rho_mle(Q_unlab, M_hat, P_unlab, psi, ...) -> (rho[C], delta_J, accepted)`<br/>`fuse_parl_mm(P0[N,C], Q_list, A_list, rho_list, weights, lam, ...) -> (P[N,C], IG[N])` | **Strictly `float64`** (eps floor `1e-12`, Newton denom floor `1e-18`) |
| `federation.py` | Stage-1 PyTorch FL, Mode-B GBDT experts, Hybrid Prior, exact-KL LightGBM student, Stage-2+3 orchestrator, all fair baselines | `train_stage1_fedrep(fed, cfg, seed, ...) -> dict`<br/>`extract_stage1_outputs(stage1, X_list, ...) -> list[dict{Z[N,128], Q_list, P_rec_head}]`<br/>`attach_peer_gbdt_experts(fed, ext, X_list, seed, gbdt_weight=0.5) -> (new_ext, extra_bytes)`<br/>`fit_hybrid_tabular_prior(X_anc, Z_anc, y_anc, X_eval, Z_eval, C, seed) -> (probs_list, gamma)`<br/>`train_lgbm_student(X_anc, y_anc, X_unlab, P_soft, X_te, C, seed, ...) -> (probs_te, meta)`<br/>`run_tomotax_v3_stage23(fed, stage1, ext, seed, ...) -> dict` | `float32` neural (GPU/CPU), `float64` Stage-2/3 handoff |
| `run_confirmatory.py` | Reproducible 4-section benchmark with per-cell checkpointing, Holm-Bonferroni, SHA-256 config/source hashing | `main()` reads `v3_frozen.json` -> outputs `confirmatory_results.json` & `SUMMARY_v3.md` | — |

### 8.2 Exact Model Architectures

- **`TabularBackbone` (Stage 1, shared across sites):**
  `Linear(d_in, 192) -> LayerNorm(192) -> SiLU -> ResBlock(192, dropout=0.1) -> Linear(192, 128) -> LayerNorm(128) -> L2Normalize(p=2, dim=-1)`. `ResBlock(dim)` = `x + LayerNorm(Linear(Dropout(SiLU(LayerNorm(Linear(x))))))`, outer `SiLU`. Uses `LayerNorm` strictly instead of `BatchNorm` to eliminate cross-client running-stat drift.
- **`ScaledLinear` (all Stage-1 heads):** `Linear(128, n_out)(z) * clamp(exp(log_scale), 1.0, 25.0)` initialized at `init_scale = 8.0`. Prevents softmax flattening caused by unit-norm embeddings.
- **Mode-B Peer Coarse Expert (`LightGBM`):** `objective="multiclass"` (or `"binary"` if $G_k = 2$), `n_estimators=60`, `learning_rate=0.08`, `num_leaves=15`, `class_weight="balanced"`, `random_state=seed + 10*k`, `n_jobs=2`. Blended 50/50 with unadjusted Stage-1 head output.
- **Hybrid Local Prior (`LightGBM` branch):** `n_estimators=100`, `learning_rate=0.05`, `num_leaves=15`, `min_child_samples=max(1, min(5, N_anc // (2*C)))`, `subsample=0.9`, `colsample_bytree=0.8`. Combined in log-probability space with LOO-temp-calibrated `CosineProto + L2-LogReg(C=3.0, max_iter=1000)` via OOF-NLL weight $\gamma_{\text{tree}} \in \{0.0, 0.25, 0.5, 0.75, 1.0\}$.
- **Standalone Edge Student (`LightGBM`):** `objective="multiclass"`, `n_estimators=120`, `learning_rate=0.05`, `num_leaves=23`, `min_child_samples=5`, `subsample=0.85`, `colsample_bytree=0.85`, `n_jobs=4`.

### 8.3 Complete Frozen Hyperparameter & Fallback Table

Every parameter matches `v3_frozen.json` verbatim:

| Stage | Parameter | Frozen Value | Legal Range / Grid | Status | Exact Fallback / Guardrail Trigger |
|---|---|---:|---|---|---|
| **Stage 1** | `hidden`, `d_emb`, `dropout` | `192`, `128`, `0.1` | fixed | Fixed | `LayerNorm` prevents `bs=1` crash |
| | `rounds`, `e_h`, `e_b`, `lr`, `bs` | `20`, `1`, `2`, `3e-3`, `512` | fixed | Fixed | `b_s = min(bs, n_s)` if peer has `<512` flows |
| | `tau_la`, `fedprox_mu`, `stage1_recip_w` | `0.75`, `0.01`, `1.0` | fixed | Fixed | Logit-adj applied **only** in training loss, never inference |
| | `kappa_norm`, `tau_rep`, `sigma_rep`, `ema_beta`, `e_gate` | `1.5`, `0.05`, `0.025`, `0.7`, `2` | fixed | Fixed | `L_ref` clamped to `[0.5*||d0||, 2.0*||d0||]` |
| **Mode B** | `gbdt_weight`, `n_estimators`, `num_leaves` | `0.5`, `60`, `15` | `[0, 1]` | Fixed | Skip local GBDT if peer has `<2` unique coarse classes |
| **Stage 2** | `channel_mode`, `sinkhorn_eps`, `sinkhorn_iters` | `"sinkhorn"`, `0.12`, `50` | `eps > 1e-3` | Fixed | Row floor `1e-3` + `prior_smooth=0.25` |
| | `gate_alpha`, `gate_perms`, `gate_bonferroni` | `0.05`, `499`, `true` | `alpha in (0, 0.1]` | Fixed | Auto-scale `B <- min(4999, max(B, ceil(2/(alpha/K))))` |
| | `tau_pur` | `0.05` | `[0, 0.5]` | Fixed | Return `r_k = 0` if `G_k <= 1` |
| | `inv_brier_beta`, `inv_brier_delta`, `n_folds` | `0.25`, `0.05`, `5` | `w_k in [0.25, 2.5]` | Fixed | If `min_cnt < 2`, compute in-sample Brier; if `A` empty, return `p^(0)` |
| | `eta_rho`, `tau_lrt`, `maxiter` | `0.05`, `0.01`, `25` | `phi in [-4, 4]` | Fixed | If `delta_J <= tau_lrt`, clamp `rho_raw = 1_C` |
| | `lam_rel` | CV-selected | `(0.01, 0.03, 0.08, 0.20, 0.50, 1.20)` | **5-fold OOF-NLL** | If `min_cnt < 2`, use `lam_rel = 0.01` |
| **Stage 3** | `operator`, `T_warm`, `T_inner`, `p0_smooth` | `"parl_mm"`, `30`, `12`, `1e-3` | fixed | Fixed | If `max(b_max - b_min) < 1e-8`, closed-form IID fast path |
| | `use_irls`, `R_irls`, `use_nullspace` | `true`, `2`, `false` | `R_irls >= 0` | Fixed | Skip IRLS if `|A| < 3`; `delta_n >= 0.25` |
| | `use_saerens_em_default` | `false` | bool | Optional mode | Enable only for explicit low-FPR 90%-benign SLA |
| | `student_type`, `alpha_anc_distill`, `lgbm_n_estimators` | `"lgbm"`, `0.25`, `120` | `P_soft > 0.02` | Fixed | Guarantee non-zero anchor weight `alpha_anc=0.25` |

### 8.4 Critical Numerical Pitfalls & Verified Unit-Test Invariants

During implementation and refactoring, ensure the following invariants are verified by automated tests (implemented in `test_tomotax_v3.py`, **`16/16` passing** including legacy v2):

1. **Vertex vs. Interior Identifiability (Prop. 1):** LP-verified across 5 random rank-deficient ($r < C$) distinct-row codes that every vertex $\mathbf{e}_c$ is uniquely forced ($|1 - p_c| < 10^{-7}$), while duplicate rows report `rows_distinct=False` and list `inseparable_pairs`.
2. **Code-Distance Tolerance (Prop. 2):** 7 binary views with $d_{\min}=3$ achieve `0/500` decoding errors under $t=1$ arbitrary flip per flow.
3. **Spammer Neutrality (Prop. 3):** Rank-1 channel yields `< 1e-9` posterior drift on `fuse_parl_mm`, `< 1e-7` on `fuse_iproj_f1` & `fuse_proj_iproj`, and `< 1e-12` on `fuse_cg_tlb`.
4. **PA-RL MM Monotonic Descent & Exact Recovery (Thm. 2):** Verified across 40 random Non-IID projective instances (including missing classes $\rho_{k,c}=0$), plus exact recovery (`max|p_hat - p_true| < 1e-3`).
5. **I-Projection Optimality & Csiszár Pythagorean Identity:** Matches SciPy `BFGS` reference optimum (`< 1e-4`) and satisfies $\operatorname{KL}(p^\star \| p_I) \le \operatorname{KL}(p^\star \| p_0) - \operatorname{KL}(p_I \| p_0)$ (note: `obj_only` must index `[idx_mask]` on `log_p0` and `q` during Armijo backtracking).
6. **Permutation G-Test Invariance & Type-I Control:** Identical `g_stat` (`< 1e-10`) and `p_value` (`< 1e-12`) under bijective column permutation; empirical Type-I false acceptance under independence $\le 18/150$ at $\alpha = 0.05$.
7. **Per-Class Purity Targeted-Flip Detection:** Class with 50%+ stochastic flip gives `r_c == 0.0` and `pur_c < 0.05` while honest merged classes retain `r_c > 0.80`.
8. **Dataset Integrity & Leakage Prevention:** Zero empty taxonomy columns, exact `Benign_Final` mapping to `"benign"` group on `CIC-IoT-2023`, exactly 2 Mirai-missing devices (`6/11` classes) and 6 complete peers (`11/11` classes) on `N-BaIoT` when `include_mirai_missing=True`, and zero anchor/test hash overlap.
9. **Other Passing Checks:** `proj_iproj` projective recovery (`< 2e-3`), `saerens_em` 90%-benign prior recovery (`L1 < 0.04`), `nullspace` mass conservation (`< 1e-10`, even though pruned from default), and `cg_tlb` abstention/IRLS properties.

---

## 9. Dataset Selection, Leakage-Free Preprocessing & Pre-Registered Taxonomies

All datasets are read **strictly read-only** from the shared raw dataset folder (plus a pre-sampled `ciciot_sample.npz`). Every loader applies `sign(x) * log1p(|x|)`, fits categorical vocabularies and `StandardScaler` on the training pool (peer + recipient, never test), clips standardized values to `[-10.0, 10.0]`, and asserts zero empty taxonomy columns.

**Must change in the full implementation:** the proof of concept fits the vocabularies and the scaler on raw rows pooled across all sites, and removes duplicates before the data is split between sites. A real federation cannot do either without sharing raw flows. Compute scaling from per-site summary statistics, build vocabularies without pooling rows, and rebuild the CIC-IoT-2023 sample from the raw files with a documented script.

| Dataset | Citation | Classes ($C$) | Raw → Unique Rows | Key Rare / Special Property | Kept / Stripped Columns & Split Rule | Code Stats (Default) |
|---|---|---:|---|---|---|---|
| **TON-IoT Network** (`ton_net`) | Moustafa 2021 | 10 | `211,043` → **`92,636`** | **`ransomware = 260` unique** (118k+ dupes removed!) | 8 numeric (`duration`, `src_bytes`, `dst_bytes`, `missed_bytes`, `src_pkts`, `src_ip_bytes`, `dst_pkts`, `dst_ip_bytes`) + top-10 train-only one-hot of (`proto`, `service`, `conn_state`). Pre-split dedupe + 3-way stratified (`60/20/20%`) + cross-split BLAKE2b hash filter. | 4 views, rank `9/10`, 9 distinct, `d_min=0`, insep `[(3,9)]` |
| **Edge-IIoTset** (`edge_iiot`) | Ferrag et al. 2022 | 15 | `157,800` → **`139,200`** | **`MITM = 116` unique** (18.6k dupes removed!) | Drops `frame.time`, `ip.*`, `arp.*`, `tcp.payload/options/seq/ack_raw/*checksum*`, `icmp.checksum`, `http.file/referer/uri`, `dns.qry.name`, `mqtt.msg/topic`, `Attack_label/type`. Keeps numeric cols with `std > 1e-6`. 3-way stratified (`52/28/20%` so MITM supports $m=20$ + unlab + test) + hash filter. | 4 views, rank `11/15`, 12 distinct, `d_min=0`, insep `[(5,9),(11,12),(11,14),(12,14)]` |
| **N-BaIoT** (`nbaiot`) | Meidan et al. 2018 | 11 | **9 real physical IoT devices** (7 complete + 2 Mirai-missing) | `gafgyt_tcp/udp` have only **94–110 unique vectors** out of ~100k rows! | 115 packet-stat features. Full-file exact dedupe (chronological 70/30 cut) for `gafgyt_tcp/udp`; fast byte-seek chronological blocks (train from first `0–58%`, test from last `75–88%`) for remaining 9 CSVs. Leave-one-device-out recipient rotation (`recipient_device_idx = (seed - 101) % 7`). | 6 complete peers, **full rank `11/11`**, 11 distinct, `d_min=1` |
| **CIC-IoT-2023** (`ciciot_sample.npz`) | Neto et al. 2023 | 13 | Pre-sampled `.npz`, deduped on `(round(X,4), y)` | **`Benign_Final` bug fixed** (legacy code matched `"BenignTraffic"` → degenerate `[13,0]` binary peer!) | Recording-file-grouped (`fid`) split (`70%` train fids / `30%` test fids); train split `72%` peer / `28%` recipient. | 4 views, rank `8/13`, 10 distinct, `d_min=0`, insep `[(4,5),(4,6),(5,6),(10,11)]` |

### 9.1 Pre-Registered Cross-Cutting Taxonomy Matrices ($M_k$)

All views below are fixed before confirmatory runs in `datasets.py` (exact string labels):

1. **`TON-IoT` (`default` = 4 views; `views_2` = first 2; `full_rank` = default + 2; `unbalanced` = 4 mega-bin views):**
   - `tactic`: `N=[normal]`, `PERSIST=[backdoor]`, `IMPACT=[ddos, dos, ransomware]`, `INIT=[injection, xss]`, `CRED=[mitm, password]`, `DISC=[scanning]`.
   - `vector`: `N=[normal]`, `HOST=[backdoor, ransomware]`, `NETVOL=[ddos, dos, scanning]`, `WEB=[injection, password, xss]`, `L2=[mitm]`.
   - `malware`: `N=[normal]`, `MAL=[backdoor, ransomware]`, `NONMAL=[ddos, dos, injection, mitm, password, scanning, xss]`.
   - `distribution`: `N=[normal]`, `DIST=[ddos]`, `SINGLE=[backdoor, dos, injection, mitm, password, ransomware, scanning, xss]`.
   - *Extra for `full_rank` (rank `10/10`, `d_min=2`):* `target` (`N`, `SERVER=[injection]`, `CLIENT=[xss]`, `AUTH=[password]`, `NA=[remaining 6]`); `vendor_split` (`N`, `V_A=[ddos, backdoor, injection]`, `V_B=[dos, ransomware, xss]`, `V_C=[scanning, password, mitm]`).
   - *`unbalanced` (cardinality shootout):* 4 views each putting `normal` alone, 2 rare classes as singletons, and 7 classes into `MEGA` (`unbal_a`: `RANS`/`MITM`; `unbal_b`: `BACK`/`XSS`; `unbal_c`: `DDOS`/`PASS`; `unbal_d`: `DOS`/`SCAN`).

2. **`Edge-IIoTset` (`default` = 4 views):**
   - `threat_official`: `N=[Normal]`, `MAL=[Backdoor, Password, Ransomware]`, `DOS=[DDoS_HTTP, DDoS_ICMP, DDoS_TCP, DDoS_UDP]`, `INFO=[Fingerprinting, Port_Scanning, Vulnerability_scanner]`, `MITM=[MITM]`, `INJ=[SQL_injection, Uploading, XSS]`.
   - `tactic`: `N=[Normal]`, `PERSIST=[Backdoor]`, `IMPACT=[DDoS_*, Ransomware]`, `DISC=[Fingerprinting, Port_Scanning, Vulnerability_scanner]`, `CRED=[MITM, Password]`, `INIT=[SQL_injection, Uploading, XSS]`.
   - `layer`: `N=[Normal]`, `APP=[Backdoor, DDoS_HTTP, Password, Ransomware, SQL_injection, Uploading, Vulnerability_scanner, XSS]`, `ICMP=[DDoS_ICMP]`, `TCP=[DDoS_TCP, Fingerprinting, Port_Scanning]`, `UDP=[DDoS_UDP]`, `L2=[MITM]`.
   - `rate`: `N=[Normal]`, `LOW=[Backdoor, MITM, Password, Ransomware, SQL_injection, Uploading, XSS]`, `FLOOD=[DDoS_*]`, `PROBE=[Fingerprinting, Port_Scanning, Vulnerability_scanner]`.

3. **`N-BaIoT` (4 view schemas cycled across physical devices; Mirai-missing `Ennio_Doorbell` & `Samsung_SNH_1011_N_Webcam` receive only `family` or `behaviour`, never `mirai_specialist`):**
   - `family`: `B=[benign]`, `GAFGYT=[gafgyt_*]`, `MIRAI=[mirai_*]`.
   - `behaviour`: `B=[benign]`, `COMBO=[gafgyt_combo]`, `JUNK=[gafgyt_junk]`, `SCAN=[gafgyt_scan, mirai_scan]`, `TCP_FLOOD=[gafgyt_tcp, mirai_ack, mirai_syn]`, `UDP_FLOOD=[gafgyt_udp, mirai_udp, mirai_udpplain]`.
   - `transport`: `B=[benign]`, `TCP=[gafgyt_{combo,junk,scan,tcp}, mirai_{ack,scan,syn}]`, `UDP=[gafgyt_udp, mirai_{udp,udpplain}]`.
   - `mirai_specialist`: `OTHER=[benign, gafgyt_*]`, `ACK=[mirai_ack]`, `M_SCAN=[mirai_scan]`, `SYN=[mirai_syn]`, `M_UDP=[mirai_udp]`, `M_UDPPLAIN=[mirai_udpplain]`.

4. **`CIC-IoT-2023` (4 views dynamically matched on `"benign"` → `"Benign_Final"`):**
   - `transport`: `benign=[Benign_Final]`, `tcp` (`TCP/SYN/ACK/PSH/RST`), `udp` (`UDP`), `icmp` (`ICMP`), `gre` (`GRE`).
   - `mechanism`: `benign`, `mirai` (`MIRAI`), `frag` (`FRAG`), `flood` (remaining).
   - `binary`: `benign=[Benign_Final]`, `attack` (all 12 attacks).
   - `flags`: `benign`, `syn` (`SYN`), `other_tcp` (`ACK/PSH/RST/TCP` without `SYN`), `non_tcp` (remaining).

---

## 10. Experimental Methodology, Baselines, Ablations & Statistical Protocol

### 10.1 Strict Dev vs. Confirmatory Separation
- **Exploratory Development (`dev_seeds = [0, 1, 2]`):** Used exclusively in PoCs 1, 1b, 2, 3, 4, 5 to select operators, prune `nullspace`, confirm `Sinkhorn-OT`, tune Stage-1 `ScaledLinear`, and freeze `v3_frozen.json`.
- **Confirmatory Evaluation (`confirmatory_seeds = [101, 102, 103, 104, 105]`):** Zero hyperparameter tuning after freeze (`config_sha256: 3e18dbd8bda65fe6`, `source_sha256: c84fee3f11fcc9ad`). A first run was paused partway and restarted after per-cell checkpointing was added; the configuration did not change.
- **These seeds are now used.** Any change to the method after this point must be developed on dev seeds and confirmed on new seeds (§15). Seeds re-split the same four datasets, so they measure variation across splits, not performance on new data.

### 10.2 Fair Matched Baselines (13 Compared Methods)
Every Stage-2/3 method shares the **exact same cached Stage-1 backbone, peer heads, and Mode-B `LightGBM` experts** for apples-to-apples attribution:

| Method | Category | Description & Fairness Contract |
|---|---|---|
| `local_fine_mlp` | Local-only | Standalone `CompactEdgeMLP(h=96)`, 80 epochs on `D_0^anc` only |
| `local_fine_lgbm` | Local-only (strong) | Standalone `LightGBM(100 trees, 15 leaves)` on `D_0^anc` only |
| `fedrep_probe` (B4) | Causal FL control | Stage-1 `FedRep` embedding probe (`Proto + LogReg`), zero peer heads, zero pool |
| `B5_hyb_sd_lgbm` (B5) | **Primary causal control** | Identical Stage-1 + Hybrid Prior self-distilled on `D_0^unlab` into `LightGBM`, zero peer heads |
| `stack_sites_shared` | Competitive oracle-query | L2 `LogisticRegression` (`C` CV-tuned in `{0.1,0.5,2,10}`, `max_iter=2000`) on `[Z; log Q_1..K]` |
| `stack_sites_distilled` | Competitive standalone | `stack_sites_shared` distilled identically into `LightGBM` edge student |
| `fedmt` | Prior SOTA FL | Faithful `FedMT` (Zhang et al. 2022) with fair anchor init & $\xi=0.55$ co-occurrence $M_k$ |
| `ds_poe_plain` | **Primary baseline** (crowdsourcing) | Dawid-Skene log-linear Product-of-Experts on identical Stage-1 + Mode B (no guard/rho/IRLS). Must appear in every main comparison |
| `tomotax_v2` | Legacy ablation | Exact Phase-II `TomoTax v2` (`poc/src/core.py`) on identical leakage-free split |
| `tomotax_v3_tch` | Upper reference | TomoTax v3 offline teacher (requires peer heads at inference) |
| **`tomotax_v3_stu`** | **Proposed framework** | **TomoTax v3 standalone `LightGBM` edge student (0 peer queries, 0 raw flows)** |
| `oracle_declared_parl` | Oracle channel bound | TomoTax v3 replacing $\hat{M}_k$ with ground-truth $M_k$ (and no guard/purity) |
| `pooled_oracle` | Centralized neural reference (violates privacy) | `FullEdgeModel` trained with ALL fine labels from ALL sites. Not an upper bound: on `N-BaIoT`, local `LightGBM` beats it at $m=10/20$ |

### 10.3 Stress-Test, Ablation & Statistical Analysis Protocol
- **Section 1 (Main Clean):** `4 datasets × m ∈ {5, 10, 20} × 5 seeds` (12 cells, 60 paired runs).
- **Section 2 (Non-IID & Missing Classes, `m=10`):** `ton_dir05`, `ton_dir02`, `edge_dir05`, `nbaiot_mirai_missing` (8 peers incl. real `Ennio_Doorbell` & `Samsung_SNH_1011_N_Webcam`).
- **Section 3 (Byzantine 5-Attack Matrix, `m=10`, `2` malicious peers `[1, 2]`):** `clean`, `uniform_100` (100% uniform noise), `derangement_100` (harmless cyclic bijective relabeling), `targeted_flip_100` (100% `ransomware` / `mirai_udp` → benign), `stage1_signflip` (`-5×` backbone gradient), and `backdoor_head` (anchor-clean, flips non-benign flows with $x_0 > \text{median}$ to target group `0` at 0.98 confidence). *Note: on `TON-IoT` ($K=4$), 2 malicious peers equals $f = 50\% = K/2$, directly probing the IRLS median breakdown boundary.*
- **Section 4 (Ablations & Theory, `m=10`):** 10 `ton_net` component ablations (`modeA_fedrep_only`, `ch_map_em`, `ch_dirichlet_map`, `op_cg_tlb`, `op_iproj_f1`, `op_ds_poe`, `no_proj_rho`, `no_hybrid_prior`, `mlp_student`), **RQ3** Spearman $\rho(\overline{\text{IG}}_c, \Delta\text{F1}_c)$, unbalanced cardinality shootout (`ton_unbal`), rank sweep (`views_2` → `views_4` → `views_6_full`), and 90%-benign prevalence shift (`ton_net`, `nbaiot`).
- **Metrics & Statistics:** Macro-F1 (primary), Balanced Accuracy, Benign FPR, Critical-Attack Recall (`ransomware` on `TON-IoT`, `Backdoor/Ransomware` on `Edge-IIoTset`, `mirai_udp` on `N-BaIoT`, `Mirai` on `CIC-IoT-2023`), 15-bin ECE, channel `M_L1`, communication MB, student size KB, and single-core CPU latency ms/flow. Statistical inference uses Demšar (2006) **omnibus Friedman $\chi^2_F$ + average ranks**, **paired Wilcoxon signed-rank** across 12 cell means (main) and 60 paired runs (supporting), and per-cell Hodges-Lehmann shift, 95% bootstrap CI, and Cliff's $\delta$.
  *Exact power note:* For $n = 5$ paired seeds, the exact minimum attainable two-sided Wilcoxon $p$-value is $2 / 2^5 = 0.0625$ (5/5 wins, Cliff's $\delta = +1.00$), so Holm-Bonferroni correction across 60–72 per-cell comparisons saturates at $p_H = 1.0$. Omnibus tests resolve this at PoC scale; `n = 10` seeds (min $p = 0.00195$) would still not be enough: $60 \times 0.00195 = 0.117$ after Holm. Comparing against 9 baselines in 12 cells (108 tests) needs **at least 13 paired seeds**; the full study plans 15 (min $p = 6.1 \times 10^{-5}$, or `0.0066` after Holm). The 60-run test treats runs on the same dataset as independent, so the 12-cell test is the main evidence, and even those cells come from only four datasets.

---

## 11. Verified Experimental Results (Observed Evidence)

### 11.1 Dev PoC Summary & Design Provenance (`dev_seeds = [0, 1, 2]`)

Every architectural choice in `v3.0_frozen` was earned empirically on separate dev seeds before touching `[101..105]`:

| Dev PoC | Hypothesis Tested | Key Measured Finding | Decision |
|---|---|---|---|
| **PoC-1 / 1b** | Tabular inductive bias & fusion operator (`parl_mm` vs `cg_tlb`) | `local_fine_lgbm` beat pure-MLP FL on 4/8 cells; Mode-B `parl_mm` beat `cg_tlb` on **7/8 cells** (up to `+10.06 pp` on `edge_iiot m=5`: `0.8337` vs `0.7331`; `ciciot m=10`: `0.9608` vs `0.9613`). | **Adopted Mode B + Hybrid Prior + `LightGBM` student + `parl_mm`** |
| **PoC-2** | Does `Sinkhorn-OT` distort unbalanced taxonomies? | **Refuted empirically:** `Sinkhorn-OT` cut `M_L1` by `1.5×`–`3.1×` on ALL 4 scenarios (`ton_unbal`: `0.0205` vs `MAP-EM 0.0521` / `Dir-MAP 0.0630`, F1 `0.9276` vs `stackB 0.8932`; `ton_dir05`: `0.0306` vs `0.0649`/`0.0800`). `parl_mm` beat `cg_tlb` on **4/4** Non-IID scenarios (`+1.94` to `+4.14 pp`). | **Kept Empirical-Marginal `Sinkhorn-OT` + `parl_mm`** |
| **PoC-3** | Nullspace propagation inside $|E_r| > 1$ | `0.00 pp` (`ton_net`), `-0.03 pp` (`edge_iiot`), `-0.86 pp` (`ciciot`: `0.9527` vs `0.9613`). | **Pruned from default** |
| **PoC-4** | 3-layer Byzantine defense (`ton_net` / `nbaiot`) | Stage-1 Rep-Gate beat `plain_fedavg_v3` by **`+7.0 pp`** on `ton_net stage1_signflip` (`0.8384` vs `0.7685`); Stage-3 IRLS reached **`0.7398`** vs `v3_noguard 0.6814` (`+5.8 pp`) and `stackB 0.6590` (`+8.1 pp`) on `ton_net backdoor_head`. | **Retained 3-layer guard** (later replaced, §6.10) |
| **PoC-5** | 90% benign prevalence shift (`saerens_em`) | `v3_noem` beat `B5` (`0.7264` vs `0.6626` on `ton_net`); `v3_em` cut FPR `0.0447 → 0.0337` (vs `B5 0.0831`, `-59%`) but lowered Macro-F1 (`0.7264 → 0.6804`). | **Kept `saerens_em` strictly optional** |

*Legacy reconciliation:* Phase-I `0.650` originated from `SUMMARY_v1.md` (`config_hash: 9759a6d77fe764dc`); `0.778` came from the Phase-II `v2` rerun (`config_hash: caafcb46abc2c976`). Both Phase I/II snapshots remain preserved untouched under `poc/results/`.

---

### 11.2 Confirmatory Section 1: Main Clean Matrix (`seeds = [101..105]`, 4 Datasets × 3 Shots)

**Table 1 — Macro-F1 (mean ± std over 5 confirmatory seeds; bold marks selected leading results, not statistical significance):**

| Dataset (Rank) | $m$ | `local_mlp` | `local_lgbm` | `fedrep_probe` | `B5_hyb_sd` | `stack_sh` | `stack_dist` | `fedmt` | `ds_poe` | `v2` | `v3_tch` | **`v3_stu`** | `oracle_decl` | `pooled` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`ton_net`** (9/10) | 5 | `0.540` | `0.602` | `0.733` | `0.736` | **`0.839`** | `0.838` | `0.582` | `0.835` | `0.693` | `0.813` | `0.811±0.047` | `0.811` | `0.939` |
| **`ton_net`** (9/10) | 10 | `0.646` | `0.745` | `0.795` | `0.803` | `0.870` | `0.869` | `0.681` | `0.887` | `0.742` | `0.911` | **`0.905±0.013`** | `0.904` | `0.939` |
| **`ton_net`** (9/10) | 20 | `0.714` | `0.813` | `0.826` | `0.842` | `0.893` | `0.892` | `0.699` | `0.915` | `0.775` | `0.926` | **`0.917±0.008`** | `0.919` | `0.938` |
| **`edge_iiot`** (11/15) | 5 | `0.600` | `0.697` | `0.675` | `0.709` | `0.832` | `0.833` | `0.622` | `0.796` | `0.714` | `0.861` | **`0.859±0.008`** | `0.863` | `0.933` |
| **`edge_iiot`** (11/15) | 10 | `0.689` | `0.803` | `0.726` | `0.812` | `0.872` | `0.878` | `0.680` | `0.868` | `0.744` | `0.899` | **`0.895±0.008`** | `0.897` | `0.931` |
| **`edge_iiot`** (11/15) | 20 | `0.712` | `0.865` | `0.738` | `0.871` | `0.887` | `0.896` | `0.667` | `0.902` | `0.767` | `0.921` | **`0.915±0.004`** | `0.918` | `0.933` |
| **`nbaiot`** (11/11) | 5 | `0.619` | `0.679` | `0.694` | `0.724` | **`0.753`** | `0.736` | `0.620` | `0.706` | `0.651` | `0.723` | `0.710±0.015` | `0.662` | `0.720` |
| **`nbaiot`** (11/11) | 10 | `0.619` | `0.743` | `0.710` | `0.757` | **`0.780`** | `0.746` | `0.648` | `0.731` | `0.669` | `0.779` | `0.710±0.045` | `0.659` | `0.723` |
| **`nbaiot`** (11/11) | 20 | `0.665` | `0.735` | `0.706` | `0.739` | **`0.772`** | `0.737` | `0.664` | `0.757` | `0.673` | `0.793` | `0.740±0.031` | `0.710` | `0.727` |
| **`ciciot`** (8/13) | 5 | `0.884` | **`0.941`** | `0.906` | `0.933` | `0.910` | `0.914` | `0.834` | `0.934` | `0.912` | `0.934` | `0.934±0.021` | `0.934` | `0.988` |
| **`ciciot`** (8/13) | 10 | `0.908` | **`0.970`** | `0.914` | `0.969` | `0.917` | `0.920` | `0.851` | **`0.970`** | `0.916` | `0.970` | **`0.970±0.016`** | `0.970` | `0.988` |
| **`ciciot`** (8/13) | 20 | `0.908` | `0.975` | `0.917` | `0.980` | `0.918` | `0.928` | `0.869` | **`0.982`** | `0.918` | `0.981` | `0.981±0.004` | `0.981` | `0.989` |

**Table 2 — Secondary Security, Calibration & Efficiency Metrics (`tomotax_v3_stu` vs. key baselines; legacy `v2` wrapper logged Macro-F1 only):**

| Dataset | $m$ | `v3_stu` FPR | `local_lgbm` FPR | `B5` FPR | `v3_stu` CritRec | `v3_stu` ECE | `M_L1` | Stage-1 Comm | Student Size | CPU Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ton_net` | 5 | **`0.0368`** | `0.4342` | `0.0963` | **`0.958`** | **`0.0843`** | `0.0132` | `68.21 MB` | `3112.1 KB` | `0.3862 ms` |
| `ton_net` | 10 | **`0.0338`** | `0.2444` | `0.0596` | **`0.983`** | **`0.0303`** | `0.0127` | `68.21 MB` | `3107.7 KB` | `0.3107 ms` |
| `ton_net` | 20 | **`0.0348`** | `0.1721` | `0.0544` | **`0.986`** | **`0.0236`** | `0.0158` | `68.21 MB` | `3104.8 KB` | `0.3863 ms` |
| `edge_iiot` | 5 | **`0.0018`** | `0.5068` | `0.0610` | **`0.988`** | **`0.0361`** | `0.0071` | `68.04 MB` | `4691.5 KB` | `0.3203 ms` |
| `edge_iiot` | 10 | **`0.0020`** | `0.2712` | `0.0527` | **`0.990`** | **`0.0397`** | `0.0062` | `68.04 MB` | `4691.7 KB` | `0.3478 ms` |
| `edge_iiot` | 20 | **`0.0018`** | `0.0410` | `0.0238` | **`0.985`** | **`0.0513`** | `0.0061` | `68.04 MB` | `4687.2 KB` | `0.3056 ms` |
| `nbaiot` | 5 | **`0.0006`** | `0.0375` | `0.0044` | `0.792` | `0.1815` | `0.0248` | `118.00 MB` | `3440.6 KB` | `0.3459 ms` |
| `nbaiot` | 10 | **`0.0000`** | `0.0508` | `0.0089` | `0.900` | `0.1702` | `0.0248` | `118.00 MB` | `3428.7 KB` | `0.3716 ms` |
| `nbaiot` | 20 | **`0.0000`** | `0.0089` | `0.0000` | `0.954` | `0.1474` | `0.0240` | `118.00 MB` | `3426.8 KB` | `0.2629 ms` |
| `ciciot` | 5 | **`0.0010`** | `0.0608` | `0.0010` | `0.762` | `0.0497` | `0.0015` | `69.27 MB` | `4083.7 KB` | `0.2731 ms` |
| `ciciot` | 10 | **`0.0002`** | `0.0044` | `0.0010` | `0.900` | `0.0187` | `0.0014` | `69.27 MB` | `4090.8 KB` | `0.3307 ms` |
| `ciciot` | 20 | `0.0008` | `0.0228` | `0.0012` | `0.945` | `0.0091` | `0.0014` | `69.27 MB` | `4093.0 KB` | `0.3116 ms` |

*Key security takeaway:* On `Edge-IIoTset m=5`, `tomotax_v3_stu` reaches a Benign FPR of `0.0018` with `98.8%` critical-attack recall. The fair comparison is with the other collaborative methods: `ds_poe_plain` `0.0060` (recall `84.3%`), `stack_sites_distilled` `0.0100` (`92.9%`) and `B5` `0.0610`. Local-only `LightGBM` reaches `0.5068`, but five labels per class make it a weak reference.

**Table 3 — Non-Parametric Statistical Analysis (10 Deployed/FL Methods across 12 Cells & 60 Paired Runs):**
- **Friedman test (10 methods × 12 cell means):** $\chi^2_F = 84.855,\; p = 1.74 \times 10^{-14}$. This shows that the methods differ, not that TomoTax beats each one.
- **Average Friedman ranks (1 = best):** `tomotax_v3_stu` `2.42`, `ds_poe_plain` `2.83`, `stack_sites_shared` `3.25`, `stack_sites_distilled` `3.50`, `B5_hyb_sd_lgbm` `4.25`, `local_fine_lgbm` `5.42`, `fedrep_probe` `7.17`, `tomotax_v2` `7.17`, `local_fine_mlp` `9.42`, `fedmt` `9.58`.
- *Correction:* an earlier version reported 8 methods ($\chi^2_F = 70.389$, rank `1.67`) and left out `ds_poe_plain` and `stack_sites_shared`, two of the three strongest baselines.

| Comparator vs. `tomotax_v3_stu` | Mean $\Delta$F1 | 12-Cell Wins | 12-Cell Wilcoxon $p$ | 60-Run Wins | 60-Run Wilcoxon $p$ |
|---|---:|---:|---:|---:|---:|
| `fedmt` (Zhang et al. 2022) | **`+0.1609`** | **12/12** | `4.88e-4` | **58/60** | `3.29e-11` |
| `local_fine_mlp` | **`+0.1537`** | **12/12** | `4.88e-4` | **59/60** | `1.80e-11` |
| `tomotax_v2` (Phase II) | **`+0.0978`** | **12/12** | `4.88e-4` | **56/60** | `4.90e-11` |
| `fedrep_probe` (B4) | **`+0.0840`** | **12/12** | `4.88e-4` | **54/60** | `9.96e-10` |
| `local_fine_lgbm` | **`+0.0650`** | **9/12** | `0.0269` | **49/60** | `1.23e-6` |
| `B5_hyb_sd_lgbm` (causal control) | **`+0.0394`** | **10/12** | `0.0342` | **47/60** | `1.12e-5` |
| `stack_sites_distilled` | `+0.0134` | 9/12 | `0.2661` (n.s.) | 45/60 | `8.31e-4` |
| `stack_sites_shared` | `+0.0088` | 8/12 | `0.6772` (n.s.) | 44/60 | `0.0393` |
| `ds_poe_plain` | `+0.0055` | 7/12 | `0.5186` (n.s.) | 37/60 | `0.0422` |

*Limits of Section 1:*
1. **The strongest baselines are close.** The gains over `ds_poe_plain`, `stack_sites_shared` and `stack_sites_distilled` are `0.6`–`1.3 pp` on average and not significant across cells. The 60-run $p$-values are uncorrected.
2. **`N-BaIoT` is weak.** The student averages `0.720`, below `stack_sites_shared` (`0.768`), `B5` (`0.740`), `stack_sites_distilled` (`0.740`) and `ds_poe_plain` (`0.731`). It trails `B5` at $m=5$ and $m=10$ and ties it at $m=20$. The teacher does better (`0.723 / 0.779 / 0.793`), but distillation loses `5.1–6.9 pp` at $m=10/20$.
3. **Declared label maps do worse than estimated ones on `N-BaIoT`:** the teacher beats `oracle_declared_parl` by `6.1`–`12.0 pp`. One possible reason is that estimated channels absorb cross-device shift; this has not been tested.
4. **On `ton_net m=5`,** both stacking variants (`0.839`, `0.838`) and `ds_poe_plain` (`0.835`) beat `v3_stu` (`0.811`).
5. **On `ciciot`,** `local_fine_lgbm` already reaches `0.941–0.975`, so collaboration adds little Macro-F1 (`0.934–0.981`). FPR falls from `0.061` to `0.001` at $m=5$.

---

### 11.3 Confirmatory Section 2: Non-IID & Real Mirai-Missing Devices (`m=10`, 5 Seeds)

| Scenario | `local_lgbm` | `B5_hyb_sd` | `stack_dist` | `fedmt` | `v3_linear_norho` | **`v3_stu` ($\hat\rho_k$)** | `v2` | $\Delta$ from $\hat\rho_k$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`ton_dir05`** | `0.745±0.013` | `0.789±0.035` | **`0.884±0.011`** | `0.633±0.074` | `0.866±0.029` | `0.872±0.023` | `0.698±0.023` | **`+0.54 pp`** |
| **`ton_dir02`** | `0.745±0.013` | `0.771±0.030` | **`0.872±0.012`** | `0.625±0.047` | `0.816±0.012` | `0.837±0.028` | `0.674±0.015` | **`+2.04 pp`** |
| **`edge_dir05`** | `0.803±0.021` | `0.828±0.006` | `0.889±0.015` | `0.667±0.017` | `0.888±0.007` | **`0.890±0.007`** | `0.730±0.013` | **`+0.17 pp`** |
| **`nbaiot_mirai_missing`** | `0.751±0.020` | **`0.753±0.030`** | `0.747±0.037` | `0.611±0.031` | `0.723±0.035` | `0.727±0.027` | `0.664±0.016` | **`+0.40 pp`** |

*Analysis:* The projective shift $\hat\rho_k$ raised mean Macro-F1 on 4/4 scenarios. Only the `+2.04 pp` gain on `ton_dir02` is sizeable; the others (`+0.17` to `+0.54 pp`) are smaller than the seed standard deviation. `v3_stu` beats `tomotax_v2` and `fedmt` on all four and edges `stack_sites_distilled` on `edge_dir05` (`0.890` vs `0.889`). It trails `stack_sites_distilled` by `1.3`–`3.5 pp` on `ton_dir05/02` and by `2.0 pp` on `nbaiot_mirai_missing`, where `B5` is best (`0.753`). `ds_poe_plain` was not run here and must be added.

---

### 11.4 Confirmatory Section 3: Byzantine 5-Attack Security Matrix (`m=10`, 5 Seeds, 2 Malicious Peers)

| Dataset | Attack | `plain_fedavg_v3` | `stack_dist` | `v3_noguard` | **`tomotax_v3_stu`** | `v3_stu` Target Rec |
|---|---|---:|---:|---:|---:|---:|
| **`ton_net`** ($K=4$, $f=50\%$) | `clean` | — | `0.869±0.013` | `0.905±0.012` | **`0.905±0.013`** | `0.984` |
| | `uniform_100` | — | `0.854±0.018` | **`0.858±0.032`** | `0.821±0.023` | `0.953` |
| | `derangement_100` | — | `0.868±0.011` | `0.905±0.012` | **`0.905±0.012`** | **`0.992`** |
| | `targeted_flip_100` | — | `0.858±0.014` | `0.900±0.012` | **`0.899±0.013`** | **`0.976`** |
| | `stage1_signflip` | **`0.911±0.007`** | `0.871±0.018` | `0.898±0.012` | `0.889±0.026` | **`0.980`** |
| | `backdoor_head` | — | **`0.680±0.020`** | `0.612±0.030` | `0.599±0.027` | `0.976` |
| **`nbaiot`** ($K=6$, $f=33\%$) | `clean` | — | **`0.746±0.031`** | `0.718±0.040` | `0.710±0.045` | **`0.956`** |
| | `uniform_100` | — | **`0.791±0.016`** | `0.746±0.031` | `0.748±0.022` | `0.964` |
| | `derangement_100` | — | **`0.755±0.035`** | `0.715±0.037` | `0.704±0.036` | **`0.942`** |
| | `targeted_flip_100` | — | **`0.743±0.024`** | `0.711±0.056` | `0.719±0.024` | **`0.935`** |
| | `stage1_signflip` | `0.713±0.034` | **`0.767±0.020`** | `0.738±0.037` | `0.733±0.020` | `0.966` |
| | `backdoor_head` | — | **`0.685±0.035`** | `0.647±0.044` | `0.647±0.069` | **`0.900`** |

*Security analysis: the defense is not supported by these results.*

| `tomotax_v3_stu` minus | `clean` | `uniform_100` | `derangement_100` | `targeted_flip_100` | `stage1_signflip` | `backdoor_head` | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v3_noguard`, `ton_net` (pp) | `-0.02` | `-3.74` | `+0.06` | `-0.17` | `-0.86` | `-1.23` | `-0.99` |
| `v3_noguard`, `nbaiot` (pp) | `-0.77` | `+0.24` | `-1.16` | `+0.84` | `-0.50` | `-0.03` | `-0.23` |
| `stack_dist`, `ton_net` (pp) | `+3.64` | `-3.37` | `+3.78` | `+4.05` | `+1.80` | `-8.06` | `+0.31` |
| `stack_dist`, `nbaiot` (pp) | `-3.58` | `-4.21` | `-5.10` | `-2.41` | `-3.39` | `-3.80` | `-3.75` |

- **The guard does not help on average.** It beats the unguarded version in 3 of 12 cells, never by more than `0.84 pp`, and averages `-0.61 pp`.
- **Most of the robustness is not from the guard.** Under `derangement_100` and `targeted_flip_100`, the unguarded version does about as well.
- **`uniform_100` on `ton_net`:** the guard costs `3.7 pp`. On dev seeds the G-test rarely rejected such peers, and the weights favoured them (§6.10). Gate decisions were not stored for this run, so the exact cause here is unconfirmed.
- **`backdoor_head`:** Macro-F1 drops to `0.599` on `ton_net` ($f = K/2$) and `0.647` on `nbaiot` ($f = 2/6$). The second case satisfies $f < K/2$, so the honest-majority condition alone does not explain the failure. `v3_stu` keeps `90.0%` `mirai_udp` recall there, against `73.4%` for `stack_dist`.
- **`stage1_signflip`:** plain averaging is best on `ton_net` (`0.911` vs `0.889`); the guarded version is `2.0 pp` better on `nbaiot`.
- **Dev result not confirmed:** PoC-4 showed `+5.8 pp` over `v3_noguard` on `ton_net backdoor_head`, but the confirmatory run gave `-1.2 pp`.

`v3_noguard` still uses the inverse-Brier weights and the Stage-1 gate, so this table isolates only the G-test, purity and IRLS. §6.10 explains the failures and gives the redesign. Until it beats the unguarded version on new seeds, the paper should present robustness as an open problem.

---

### 11.5 Confirmatory Section 4: Ablations, RQ3 Theory, Unbalanced Sinkhorn, Rank Sweep & 90% Benign Shift

**Table 4a — Component Ablations (`ton_net m=10`, 5 seeds):**

| Variant | Macro-F1 (mean ± std) | Channel `M_L1` | Delta vs. `v3_full` |
|---|---:|---:|---:|
| **`v3_full` (frozen config)** | **`0.9052±0.0126`** | **`0.0127`** | `—` |
| `no_proj_rho` (IID sanity check) | `0.9050±0.0121` | `0.0127` | `-0.02 pp` |
| `no_hybrid_prior` | `0.9040±0.0127` | `0.0127` | `-0.12 pp` |
| `op_ds_poe` | `0.9010±0.0137` | `0.0127` | `-0.42 pp` |
| `mlp_student` | `0.8979±0.0162` | `0.0127` | `-0.73 pp` |
| `ch_map_em` | `0.8975±0.0211` | `0.0420` | `-0.77 pp` (**`3.3×` worse `M_L1`**) |
| `ch_dirichlet_map` | `0.8956±0.0197` | `0.0506` | `-0.96 pp` (**`4.0×` worse `M_L1`**) |
| `op_cg_tlb` | `0.8917±0.0199` | `0.0127` | `-1.35 pp` |
| `op_iproj_f1` | `0.8880±0.0260` | `0.0127` | `-1.72 pp` |
| `modeA_fedrep_only` (no Mode-B GBDT) | `0.8438±0.0261` | `0.0166` | **`-6.14 pp`** |

*`v3_full` has the highest mean, but removing the projective shift, the hybrid prior or the PA-RL operator (`op_ds_poe`) changes Macro-F1 by less than `0.5 pp`, well within the seed standard deviation. Only Mode-B peer experts (`-6.14 pp`) have a large effect in this IID setting.*

**Table 4b — RQ3 Theory Validation:** Per-class Information Gain $\overline{\text{IG}}_c$ vs. empirical per-class F1 gain over $p^{(0)}$ on `ton_net m=10` ($n = 50$ class-seed points): **Spearman $\rho = 0.589,\; p = 6.676 \times 10^{-6}$**. The points share classes and seeds, so the $p$-value is optimistic, and only one dataset and shot count was tested.

**Table 4c — Unbalanced Taxonomy Cardinality Shootout (`ton_net m=10`):**

| Variant | Macro-F1 (mean ± std) | Channel `M_L1` |
|---|---:|---:|
| `stack_sites_distilled` | `0.8981±0.0151` | `—` |
| **`v3_sinkhorn` (empirical marginal)** | `0.9265±0.0035` | **`0.0232`** |
| `v3_map_em` | **`0.9290±0.0049`** | `0.0523` (`2.26×` worse) |
| `v3_dirichlet_map` | `0.9272±0.0037` | `0.0642` (`2.77×` worse) |

*Note:* All three TomoTax v3 channel estimators beat `stack_sites_distilled` by **`+2.84` to `+3.09 pp`** with `3×` lower variance; `v3_sinkhorn` has the lowest `M_L1` (`0.0232`) but also the lowest Macro-F1 of the three, by up to `0.25 pp`. Lower channel error did not translate into better detection here.

**Table 4d — Taxonomy Rank Sweep (`ton_net m=10`, validating Propositions 1–2):**

| View Set | Rank / $C$ | Distinct Rows | $d_{\min}$ | **`v3_stu`** | `B5_hyb_sd` | `fedmt` |
|---|---:|---:|---:|---:|---:|---:|
| `views_2` | `8/10` | `8` | `0` | **`0.8892`** | `0.8140` | `0.6816` |
| `views_4` (default) | `9/10` | `9` | `0` | **`0.9052`** | `0.8033` | `0.6810` |
| `views_6_full` | **`10/10`** | **`10`** | **`2`** | **`0.9326`** | `0.8096` | `0.7509` |

*Rank matters:* full rank `10/10` lifts `tomotax_v3_stu` to **`0.9326`**, `0.62 pp` below the centralized neural `pooled_oracle` (`0.9388`). The full-rank set also has two more peers, so rank and peer count are not separated here.

**Table 4e — Operational Prevalence Shift (90% Benign Pool & Test, `m=10`):**

| Dataset | Method | Macro-F1 | Benign FPR | ECE |
|---|---|---:|---:|---:|
| `ton_net` (90% benign) | `B5_hyb_sd_lgbm` | `0.6623` | `0.0559` | `0.0458` |
| | `tomotax_v3_stu` (default) | `0.7768` (`+11.45 pp`) | `0.0327` | `0.0276` |
| | `tomotax_v3_em` (optional low-FPR) | **`0.8058`** (`+14.35 pp`) | **`0.0037`** (`15×` lower!) | **`0.0144`** |
| `nbaiot` (90% benign) | `B5_hyb_sd_lgbm` | `0.7116` | `0.0076` | `0.0191` |
| | `tomotax_v3_stu` (default) | **`0.7294`** (`+1.78 pp`) | **`0.0005`** | `0.0410` |
| | `tomotax_v3_em` (optional low-FPR) | `0.6662` | **`0.0000`** | **`0.0194`** |

*Takeaway:* `tomotax_v3_em` is dramatic on `TON-IoT` (`+2.9 pp` F1 and **`8.8×` lower FPR** vs `v3_stu`), confirming its value as an opt-in low-FPR mode, while its `-6.3 pp` Macro-F1 dip on `nbaiot` validates keeping `use_saerens_em=False` by default.

---

## 12. Observed Results vs. Expected Full-Scale Outcomes

| Aspect | Observed & Verified (This Blueprint) | Expected Manuscript-Scale Extension |
|---|---|---|
| **Statistical power** | 10-method Friedman $p = 1.74 \times 10^{-14}$; no significant 12-cell difference from the three strongest baselines; per-cell $n=5$ floor `p=0.0625` | 15 new paired seeds (`[201..215]`), enough for per-cell Holm significance over 108 comparisons (`min p = 6.1e-5`) |
| **Byzantine federation size** | $K=4$ (`ton_net`, $f=2/4=50\%$), $K=6$ (`nbaiot`, $f=2/6=33\%$) | $K \in \{8, 12, 16\}$ peer SOCs with $f < K/2$ sweep (`0%, 10%, 25%, 40%`), testing whether any redesigned guard beats the unguarded version |
| **Taxonomy provenance** | Pre-registered cross-cutting taxonomies over 4 public IoT datasets + real Mirai-missingness | Real multi-vendor threat-intel feeds (e.g., VirusTotal / `AVClass2` / `ClarAVy` / Zeek + Suricata rule tags) |
| **N-BaIoT distillation gap** | `v3_stu` loses `5.1–6.9 pp` against `v3_tch` at `m=10/20` and trails `B5` on average | Embedding-aligned / two-temperature student distillation closing the cross-device gap to `< 2 pp` |
| **Stage-1 FL bandwidth** | `68.0–118.0 MB` dense `float32` over 20 rounds | FP16 / 8-bit quantization or top-k sparsification cutting Stage-1 transfer `4×–8×` with `< 0.5 pp` impact |

---

## 13. Computational, Communication & Deployment Feasibility

- **Hardware Used (No Physical IoT Devices Required):** WSL2 Ubuntu, Ryzen 5 7600 (10 threads), 35 GiB RAM, single NVIDIA RTX 5060 Ti 16 GB (`torch 2.10.0+cu128`).
- **Measured Wall-Clock Runtimes:** Full 4-section, 5-seed confirmatory suite (12 clean cells × 13 methods + 4 Non-IID + 12 Byzantine + 10 ablations + unbalanced + rank sweep + 90%-benign) completed in **`13227.26s` (~3h 40m)** under concurrent host load (~`1.5–4 min` per single seed-cell on GPU).
- **Communication Budget:** Stage-1 FL transfers `68.04–69.27 MB` (`TON-IoT`, `Edge-IIoTset`, `CIC-IoT-2023`, $K=4$) and `118.00 MB` (`N-BaIoT`, $K=6$) total across 20 rounds. One-time peer expert exchange is **`~10–15 KB`** (Mode A) or **`~170–255 KB`** (Mode B). Runtime inference communication is **`0 bytes`**.
- **Edge Deployment Feasibility:** Standalone `LightGBM` student occupies **`3.11 MB` (`ton_net`)**, **`3.43 MB` (`nbaiot`)**, **`4.09 MB` (`ciciot`)**, and **`4.69 MB` (`edge_iiot`)**, executing single-flow CPU inference in **`0.26–0.39 ms/flow` (~2,600–3,800 flows/sec on a single CPU thread)**.

---

## 14. Limitations, Remaining Risks & Concrete Mitigations

1. **The Byzantine defense does not help (§11.4).** It averages `0.61 pp` below the unguarded version, and `backdoor_head` lowers Macro-F1 both at $f = K/2$ (`ton_net`, `0.905 → 0.599`) and at $f = 2/6$ (`nbaiot`, `0.710 → 0.647`). Larger federations alone may not fix this. *Mitigation:* §6.10 gives the redesign. On dev seeds it helps under random labels but not on average across realistic settings. The robustness claim stays out of the paper unless the new guard beats the unguarded version on new seeds.
2. **Noise Peers Are Over-Weighted (`ton_net | uniform_100`):** `v3_stu` (`0.821`) falls below `v3_noguard` (`0.858`), and both use weights that favour uninformative peers. *Mitigation:* the informative weights in §6.10.
3. **Cross-Device Teacher→Student Gap on `N-BaIoT`:** `v3_tch` achieves `0.779–0.793` yet `v3_stu` falls to `0.710–0.740` at `m=10/20`. *Mitigation:* Train a hybrid MLP+LightGBM student or perform unlabeled-pool temperature tuning and feature-importance weighting during exact-KL expansion.
4. **Discriminative `stack_sites_distilled` under Extreme Prior Skew (`ton_dir02`):** At `Dirichlet(0.2)`, `stack_sites_distilled` leads `v3_stu` (`0.872` vs `0.837`). *Mitigation:* Allow multi-iteration joint EM refinement of $(\hat{M}_k, \hat\rho_k)$ or increase `eta_rho` grid tuning on cross-fit anchors.
5. **Constructed vs. Naturally Divergent Taxonomies:** While `N-BaIoT` uses 9 real physical devices with natural Mirai-missingness, coarse label groupings are constructed from semantic attack definitions rather than raw SOC vendor logs. *Mitigation:* Validate on multi-engine AV/IDS tag datasets (`AVClass2` / `ClarAVy` / Suricata + Zeek rules) in the full paper.
6. **Statistical Evidence:** Five seeds cannot give per-cell significance (floor `p=0.0625`), and 12 cells from four datasets do not separate TomoTax from its three strongest baselines. *Mitigation:* 15 new paired seeds, all baselines in every comparison, and at least one more dataset.
7. **Formal Privacy Guarantee:** Zero raw-flow sharing does not preclude gradient/membership inference on Stage-1 deltas or Mode-B tree splits. *Mitigation:* Integrate DP-SGD clipping + Gaussian noise in Stage 1 and report $(\varepsilon, \delta)$-utility trade-offs.
8. **Pooled Preprocessing:** The proof of concept fits the scaler and vocabularies on rows pooled across sites (§9), which contradicts the no-sharing claim. *Mitigation:* use per-site summary statistics and rerun every experiment.

---

## 15. Implementation Roadmap & Realistic Acceptance Criteria

| Phase | Concrete Engineering Deliverable | Target Effort | Acceptance Criterion |
|---|---|---|---|
| **P1 — Core Package** | Refactor `poc/src_v3/{math_core, datasets, federation}.py` into typed library with deterministic manifest logging and CLI runner | 1–2 weeks | With the original preprocessing, reproduces the `v3_frozen.json` metrics within `±0.002` Macro-F1; then switches to per-site preprocessing and records the difference. All property/leakage tests pass |
| **P2 — Cross-Device & Byzantine Upgrades** | Fix `N-BaIoT` teacher→student distillation gap; add $K \in \{8, 12\}$ peer simulator with $f < K/2$ sweep + FP16 Stage-1 compression | 2–3 weeks | `v3_stu` within `≤ 2 pp` of `v3_tch` on `N-BaIoT`; the defense in §6.10 is implemented with its ablations and the realizable threat suite; `≥ 4×` lower Stage-1 MB. Uses dev seeds only |
| **P3 — Full Manuscript Experiments** | Freeze the method, then run 15 new paired seeds (`[201..215]`). Seeds `101`–`105` are not reused. Include `ds_poe_plain` and both stacking variants everywhere, and add `FedP3E`/`PROTEAN`/real `AVClass2` or `ClarAVy` multi-taxonomy dataset | 2–4 weeks | All planned runs complete, with effect sizes, intervals and Holm-corrected tests reported for every baseline, including losses |
| **P4 — Q1 Manuscript Packaging** | LaTeX proofs (Prop 1–3, Thm 1–2), publication figures (rank sweep, Pareto FPR/F1, RQ3 IG scatter, Byzantine curves), artifact bundle | 2 weeks | Ready for *IEEE TDSC / TIFS / IoTJ* submission with 100% trace from tables to JSON logs |

---

## 16. Verified Scientific References

All 58 references below are verified in `literature/references.bib` and `literature/index.yaml` (44 arXiv-API verified, 14 publisher/DOI/JMLR/PMLR verified; 18 key PDFs archived in `literature/`):

1. Alexandari, A., Kundaje, A., & Shrikumar, A. (2020). Maximum Likelihood with Bias-Corrected Calibration is Hard-To-Beat at Label Shift Adaptation. *ICML 2020*, PMLR 119, 222–232.
2. Arivazhagan, M. G., et al. (2019). Federated Learning with Personalization Layers. `arXiv:1912.00818`.
3. Arp, D., et al. (2020). Dos and Don'ts of Machine Learning in Computer Security. `arXiv:2010.09470`.
4. Bagdasaryan, E., et al. (2018). How To Backdoor Federated Learning. `arXiv:1807.00459`.
5. Breitholtz, A., Zec, E. L., & Johansson, F. D. (2025). Federated Learning with Heterogeneous and Private Label Sets. `arXiv:2508.18774`.
6. Bukchin, G., et al. (2020). Fine-grained Angular Contrastive Learning with Coarse Labels. `arXiv:2012.03515`.
7. Cao, P., Xu, Y., Kong, Y., & Wang, Y. (2019). Max-MIG: An Information Theoretic Approach for Joint Learning from Crowds. `arXiv:1905.13436`.
8. Cao, X., Fang, M., Liu, J., & Gong, N. Z. (2020). FLTrust: Byzantine-Robust Federated Learning via Trust Bootstrapping. `arXiv:2012.13995`.
9. Chennoufi, S., et al. (2025). PROTEAN: Federated Intrusion Detection in Non-IID Environments through Prototype-Based Knowledge Sharing. `arXiv:2507.05524`.
10. Collins, L., Hassani, H., Mokhtari, A., & Shakkottai, S. (2021). Exploiting Shared Representations for Personalized Federated Learning (`FedRep`). `arXiv:2102.07078`.
11. Csiszár, I. (1975). I-Divergence Geometry of Probability Distributions and Minimization Problems. *Annals of Probability*, 3(1), 146–158. DOI: `10.1214/aop/1176996454`.
12. Cuturi, M. (2013). Sinkhorn Distances: Lightspeed Computation of Optimal Transportation Distances. `arXiv:1306.0895`.
13. Darwish, R., et al. (2025). FedP3E: Privacy-Preserving Prototype Exchange for Non-IID IoT Malware Detection in Cross-Silo FL. `arXiv:2507.07258`.
14. Dawid, A. P., & Skene, A. M. (1979). Maximum Likelihood Estimation of Observer Error-Rates Using the EM Algorithm. *JRSS Series C*, 28(1), 20–28. DOI: `10.2307/2346806`.
15. Demšar, J. (2006). Statistical Comparisons of Classifiers over Multiple Data Sets. *JMLR*, 7, 1–30.
16. Feng, L., et al. (2020). Provably Consistent Partial-Label Learning. `arXiv:2007.08929`.
17. Ferrag, M. A., et al. (2022). Edge-IIoTset: A New Comprehensive Realistic Cyber Security Dataset of IoT and IIoT Applications for Centralized and Federated Learning. *IEEE Access*, 10, 40281–40306. DOI: `10.1109/ACCESS.2022.3165809`.
18. Gong, R., et al. (2021). TACS: Taxonomy Adaptive Cross-Domain Semantic Segmentation. `arXiv:2109.04813`.
19. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. `arXiv:1706.04599`.
20. Hinton, G., Vinyals, O., & Dean, J. (2015). Distilling the Knowledge in a Neural Network. `arXiv:1503.02531`.
21. Hsu, T.-M. H., Qi, H., & Brown, M. (2019). Measuring the Effects of Non-Identical Data Distribution for Federated Visual Classification. `arXiv:1909.06335`.
22. Joyce, R. J., et al. (2025). ClarAVy: A Tool for Scalable and Accurate Malware Family Labeling. `arXiv:2502.02759`.
23. Kim, J., Kim, H., & Choi, B. J. (2026). Label Granularity Skew in Federated Learning with Hierarchical Image Classification. `arXiv:2608.09236`.
24. Li, T., et al. (2018). Federated Optimization in Heterogeneous Networks (`FedProx`). `arXiv:1812.06127`.
25. Li, X., et al. (2021). FedBN: Federated Learning on Non-IID Features via Local Batch Normalization. `arXiv:2102.07623`.
26. Lipton, Z. C., Wang, Y.-X., & Smola, A. (2018). Detecting and Correcting for Label Shift with Black Box Predictors (`BBSE`). `arXiv:1802.03916`.
27. Lucy, L. B. (1974). An Iterative Technique for the Rectification of Observed Distributions. *Astronomical Journal*, 79, 745–754. DOI: `10.1086/111605`.
28. Lv, J., et al. (2020). Progressive Identification of True Labels for Partial-Label Learning. `arXiv:2002.08053`.
29. McMahan, H. B., et al. (2016). Communication-Efficient Learning of Deep Networks from Decentralized Data (`FedAvg`). `arXiv:1602.05629`.
30. Meidan, Y., et al. (2018). N-BaIoT: Network-based Detection of IoT Botnet Attacks Using Deep Autoencoders. `arXiv:1805.03409`.
31. Menon, A. K., et al. (2020). Long-Tail Learning via Logit Adjustment. `arXiv:2007.07314`.
32. Moustafa, N. (2021). A New Distributed Architecture for Evaluating AI-based Security Systems at the Edge: Network TON_IoT Datasets. *Sustainable Cities and Society*, 72, 102994. DOI: `10.1016/j.scs.2021.102994`.
33. Neto, E. C. P., et al. (2023). CICIoT2023: A Real-Time Dataset and Benchmark for Large-Scale Attacks in IoT Environment. *Sensors*, 23(13), 5941. DOI: `10.3390/s23135941`.
34. Oh, J., Kim, S., & Yun, S.-Y. (2021). FedBABU: Towards Enhanced Representation for Federated Image Classification. `arXiv:2106.06042`.
35. Papageorgiou, I., et al. (2026). Fundamental Limits of Distributed Multiclass Classification from Simple Binary Decisions. `arXiv:2607.19334`.
36. Patrini, G., et al. (2016). Making Deep Neural Networks Robust to Label Noise: A Loss Correction Approach. `arXiv:1609.03683`.
37. Pendlebury, F., et al. (2018). TESSERACT: Eliminating Experimental Bias in Malware Classification across Space and Time. `arXiv:1807.07838`.
38. Peyré, G., & Cuturi, M. (2018). Computational Optimal Transport. `arXiv:1803.00567`.
39. Raykar, V. C., & Yu, S. (2012). Eliminating Spammers and Ranking Annotators for Crowdsourced Labeling Tasks. *JMLR*, 13, 491–518.
40. Rey, V., et al. (2021). Federated Learning for Malware Detection in IoT Devices. `arXiv:2104.09994`.
41. Richardson, W. H. (1972). Bayesian-Based Iterative Method of Image Restoration. *JOSA*, 62(1), 55–59. DOI: `10.1364/JOSA.62.000055`.
42. Rodrigues, F., & Pereira, F. (2017). Deep Learning from Crowds. `arXiv:1709.01779`.
43. Saerens, M., Latinne, P., & Decaestecker, C. (2002). Adjusting the Outputs of a Classifier to New a Priori Probabilities: A Simple Procedure. *Neural Computation*, 14(1), 21–41. DOI: `10.1162/089976602753284446`.
44. Sebastián, S., & Caballero, J. (2020). AVClass2: Massive Malware Tag Extraction from AV Labels. `arXiv:2006.10615`.
45. Shepp, L. A., & Vardi, Y. (1982). Maximum Likelihood Reconstruction for Emission Tomography. *IEEE Trans. Medical Imaging*, 1(2), 113–122. DOI: `10.1109/TMI.1982.4307558`.
46. Sun, S., et al. (2024). FedMADE: Robust Federated Learning for Intrusion Detection in IoT Networks Using a Dynamic Aggregation Method. `arXiv:2408.07152`.
47. Tan, Y., et al. (2021). FedProto: Federated Prototype Learning across Heterogeneous Clients. `arXiv:2105.00243`.
48. Tsouvalas, V., Saeed, A., Ozcelebi, T., & Meratnia, N. (2022). Labeling Chaos to Learning Harmony: Federated Learning with Noisy Labels. `arXiv:2208.09378`.
49. Wu, N., et al. (2023). FedNoRo: Towards Noise-Robust Federated Learning by Addressing Class Imbalance and Label Noise Heterogeneity. `arXiv:2305.05230`.
50. Xia, X., et al. (2019). Are Anchor Points Really Indispensable in Label-Noise Learning? `arXiv:1906.00189`.
51. Xu, J., et al. (2022). FedCorr: Multi-Stage Federated Learning for Label Noise Correction. `arXiv:2204.04677`.
52. Yan, Y., & Guo, Y. (2024). Federated Partial Label Learning with Local-Adaptive Augmentation and Regularization (`FedPLL`). *AAAI-24*, 38(15), 16272–16280. DOI: `10.1609/aaai.v38i15.29562`.
53. Yin, D., Chen, Y., Ramchandran, K., & Bartlett, P. (2018). Byzantine-Robust Distributed Learning: Towards Optimal Statistical Rates. `arXiv:1803.01498`.
54. Zhang, J., et al. (2022). Federated Learning with Label Distribution Skew via Logits Calibration (`FedLC`). `arXiv:2209.00189`.
55. Zhang, J., et al. (2023). Navigating Alignment for Non-Identical Client Class Sets: A Label Name-Anchored FL Framework. `arXiv:2301.00489`.
56. Zhang, Q., et al. (2022). FedMT: Federated Learning with Mixed-Type Labels. `arXiv:2210.02042`.
57. Zhang, Y., Chen, X., Zhou, D., & Jordan, M. I. (2014). Spectral Methods Meet EM: A Provably Optimal Algorithm for Crowdsourcing. `arXiv:1406.3824`.
58. Zhou, X., & Wang, X. (2024). Federated Label-Noise Learning with Local Diversity Product Regularization (`FedLNL`). *AAAI-24*, 38(15). DOI: `10.1609/aaai.v38i15.29659`.

---

## 17. Consolidated v7 Framework: One-Shot Neural-Free Cauchy-KL TomoTax with Prior Adaptation & Trust-Weighted EM (Development Seeds `[0, 1, 2]`)

> **Important scope note:** Everything in this section comes strictly from **development seeds `[0, 1, 2]`** (production implementation in `src/tomotax/`). Confirmatory seeds `[201..215]` have **never been run** and remain untouched.

### 17.1 Architecture Summary

The earlier `3f3fb2d` implementation ran 20 rounds of Stage-1 neural `FedRep` (`78.66 MB` of `80.75 MB`, `97.4%` of total traffic) solely to feed the recipient's `probe` branch of `local_prior`. Diagnostics showed that a poisoned Stage-1 neural `probe` caused `39–51%` critical-as-benign failures under `triggered_malware` (vs `0.0–0.1%` for `local_trees` and `0.0–0.7%` for honest peers), corrupting `own_model_check`.

**v6 (`cb6bc25`)** removed Stage-1 neural FL entirely and switched to exact monotonic Cauchy-KL MM fusion. **v7** adds two zero-communication, neural-free mechanisms discovered via controlled PoCs (`POC-09`–`POC-11`):

1. **One-Shot Neural-Free Evidence (`gather_tree_evidence`)**: Recipient uses its own `LightGBM` prior (`own_tree_shares = (1.0,)`) and receives only peer `LightGBM` coarse trees (`round_traffic = 0`, **`2,090.9 KiB`** vs `80,750.9 KiB` = **`38.6×` less communication**). Immune to `reversed_updates` (`0.00e+00` delta across all cohorts).
2. **Local Self-Distilled Prior Blend (`PriorMode.SELF_DISTILLED`, `adapted_share = 0.5`)**: Distills the raw local tree predictions on the recipient's own unlabeled flows into a local `LightGBM` model (zero peer data, zero communication, zero Stage-1 attack surface), blending `50/50` with raw local trees on `unlabeled`/`test` while preserving honest held-out OOF probabilities on `labeled` anchors.
3. **Empirical-Marginal Sinkhorn-OT (`transport_smoothing = 0.12`)**: Initial label-map estimator, confirmed lowest `M_L1` across suites (`A=0.0503`, `B=0.1502`, `D=0.0379`; `2×–4×` lower than empirical-Bayes and Dirichlet-MAP).
4. **Informative Weights + Clean Own-Model Check**: With `small_sample_cutoff = 100`, `small_sample_share = 0.95`, `smallest_spread = 1e-12`, and OOF NLL self-trust fallback when fusion cannot beat `local_prior`. `estimate_shift` operates on checked views.
5. **Exact Monotonic Cauchy-KL MM Fusion (`fuse_cauchy`, `cauchy_scale = 2.0`)**: Bounded-influence majorizer with exact tangent weights $\alpha_k^{(t)} = 1 / (2(1 + d_k^{(t)} / \tau^2))$, expanded `prior_strengths = [0.01, 0.05, 0.2, 0.6, 1.5, 4.0, 12.0]`, and `_divide_on_simplex` denominator floor `1e-18`.
6. **True OOF-CV Trust-Weighted Anchor-Pinned EM (`MapRefinement.TRUST_WEIGHTED_EM`)**: Runs `2` iterations refining active peers' label maps using anchor counts (`anchor_weight = 20.0`) plus unlabeled counts weighted by belief certainty (`smallest_certainty = 0.1`) and own-model-checked relative peer weights (`w_{n,k} / max(w_k, 1e-18)`). A blend share $\gamma \in \{0, 0.25, 0.5, 0.75, 1\}$ with the initial `Sinkhorn-OT` map is selected via strict held-out anchor OOF NLL (`refinement_margin = 1e-6`), leaving each fold's EM map built strictly from `kept` anchors. *Correction (2026-12-26): the numbers in this section used unlabeled statistics computed from maps fitted on all anchors, so the folds were not strictly held out. The code now recomputes them per fold. The local prior and the trust weights still use all anchors.*
7. **Exact-KL Weighted LightGBM Student**: Retained unchanged (`3.03–4.58 MiB`, `0.047–0.087 ms/flow` single-flow CPU, `0.023–0.047 ms/flow` batched CPU).
8. **Fair `centralized_trees` Oracle**: Unbalanced pooled `LightGBM` oracle (`0.9001` overall; `0.6884` on `N-BaIoT` — below local trees `0.7147` and `self_distillation` `0.7570`, proving genuine cross-device shift even with oracle fine labels).

### 17.2 Theoretical Properties

- **Proposition A (Zero Stage-1 Attack Surface):** With `round_traffic = 0`, Stage-1 gradient poisoning (`reversed_updates`, Stage-1 `triggered_malware` representation injection) exerts **strictly zero** effect on `p^(0)`, peer trees, `w_k`, or `tau_k`.
- **Theorem B (Exact Monotonic Cauchy-KL MM Descent & Bounded Influence):** Minimizing $\sum_k w_k \frac{\tau^2}{2}\log(1 + d_k(p)/\tau^2) + \lambda \operatorname{KL}(p^{(0)} \| p)$ via concavity of $\log(1 + u)$ yields tangent weights $\alpha_k^{(t)} = \frac{1}{2(1 + d_k(p^{(t)})/\tau^2)}$ that strictly decrease the surrogate and objective at every MM step while bounding outlier peer influence.
- **Theorem C (Within-Group Projective Bias & Sinkhorn Sharpening):** Under severe label skew (`strongly_skewed_mix`), `balanced_weights` balances coarse groups rather than fine classes inside an equivalence class, and hard-floored Sinkhorn-OT (`eps = 0.12`) applies effective `8.33×` sharpening. Trust-weighted anchor-pinned EM (`v7`) partially softens this sharpening using own-model-checked unlabeled evidence without letting dishonest peers pull $\hat M_k$.
- **Proposition D (Intra-Equivalence-Class Identifiability):** For classes sharing identical codewords across all peer views (e.g., `edge_iiot` `{SQL_injection, Uploading, XSS}` and `ton_iot` `{injection, xss}`), peer posteriors carry zero separating signal, so intra-class posteriors depend 100% on the calibrated local prior $p^{(0)}$.

### 17.3 Verified Development Progression (`3f3fb2d` → `cb6bc25` → `v7`, Seeds `[0, 1, 2]`)

**Detection (12 cells = 4 datasets × 3 shot levels × 3 seeds):**

| Method | Macro-F1 | Benign FPR | Crit. Rec. | Crit. as Benign | ECE | Comm (KiB) |
|---|---:|---:|---:|---:|---:|---:|
| `tomotax` (`3f3fb2d`, neural) | `0.8754` | `0.0102` | `0.9513` | `0.0078` | `0.0655` | `80,750.9` |
| `tomotax` (`cb6bc25`, v6) | `0.8786` | `0.0097` | `0.9372` | `0.0017` | `0.0523` | `2,090.9` |
| **`tomotax` (v7)** | **`0.8826`** | `0.0099` | `0.9599` | **`0.0006`** | **`0.0533`** | **`2,090.9`** |
| `tomotax_teacher` (v7) | `0.8812` | `0.0073` | `0.9730` | `0.0004` | `0.0431` | `2,090.9` |
| `product_of_experts` (tree-only) | `0.8785` | `0.0100` | `0.9571` | `0.0028` | `0.0728` | `2,090.9` |
| `informative_weights` (v7) | `0.8828` | `0.0098` | `0.9612` | `0.0006` | `0.0524` | `2,090.9` |
| `no_defense` (v7) | `0.8825` | `0.0098` | `0.9612` | `0.0007` | `0.0524` | `2,090.9` |
| `stacking_distilled` | `0.8555` | `0.0165` | `0.9153` | `0.0002` | `0.0633` | `80,750.9` |
| `self_distillation` | `0.8434` | `0.0323` | `0.9355` | `0.0012` | `0.0736` | `78,660.0` |
| `local_trees` | `0.7980` | `0.1027` | `0.9225` | `0.0055` | `0.1196` | `0.0` |
| `centralized_network` (MLP oracle) | `0.8923` | `0.0087` | `0.9198` | `0.0011` | `0.0570` | `0.0` |
| `centralized_trees` (LightGBM oracle) | `0.9001` | `0.0052` | `0.9936` | `0.0001` | `0.0486` | `0.0` |

By dataset (`tomotax` v7): `ciciot 0.9778`, `edge_iiot 0.9013`, `nbaiot 0.7310` (`+1.46 pp` vs v6, ahead of `3f3fb2d` `0.7304`, `stacking_distilled` `0.7295`, and `centralized_trees` `0.6884`), `ton_iot 0.9204` (`+2.23 pp` vs `3f3fb2d`). Paired Detection diffs (12 cells): `+0.41 pp` vs `product_of_experts`, `+2.72 pp` vs `stacking_distilled` (`11/12` cells), `+4.66 pp` vs `stacking` (`12/12`), `+3.93 pp` vs `self_distillation` (`9/12`), `+8.46 pp` vs `local_trees` (`11/12`), `-0.96 pp` vs `centralized_network`, `-1.74 pp` vs `centralized_trees`.

**Other Studies (Dev Seeds `[0, 1, 2]`):**

| Study | `3f3fb2d` | `cb6bc25` (v6) | **`v7`** | `product_of_experts` | `stacking_distilled` | Comm (KiB, v7 vs neural) |
|---|---:|---:|---:|---:|---:|---:|
| `label_shift` (11 cells) | `0.8804` | `0.8740` | **`0.8844`** | `0.8769` | `0.8669` | `2,056.4` vs `80,907.3` |
| `taxonomies` (6 cells) | `0.9163` | `0.9215` | **`0.9212`** | `0.9209` (CB `0.0105`, ECE `0.0467`) | `0.8992` | `2,060.1` vs `73,906.8` |
| `prevalence` (3 cells, 90% benign) | `0.8780` | `0.8893` | **`0.8860`** | `0.8868` (FPR `0.0112`, ECE `0.0127`) | `0.8510` | `1,841.9` vs `68,455.3` |

Notable `v7` highlights: `nbaiot / devices_without_mirai` jumped `0.6809 → 0.7328` (`+5.19 pp` vs v6, `+6.62 pp` vs `product_of_experts`, `+5.05 pp` vs `stacking_distilled`); `edge_iiot / strongly_skewed_mix` rose `0.8452 → 0.8672` (`+2.20 pp`); `ton_iot / strongly_skewed_mix` rose `0.8143 → 0.8257` (`+1.14 pp`); and `tomotax_prior_corrected` reached **`0.9077`** (`FPR 0.0021`) in `prevalence`.

**Components Ablation (v7, 12 cells):** Removing `with_shared_probe` (`0.8743`, `CB 0.0078`) costs `-0.84 pp` and `38.6×` more communication; `network_student` (`0.8069`) costs `-7.57 pp`; `no_local_trees` (`0.8503`) costs `-3.23 pp`; `no_labeled_anchors` (`0.8750`) costs `-0.77 pp`; `product_combination` (`0.8781`) costs `-0.46 pp`; `smoothed_label_map` (`0.8796`) costs `-0.30 pp`. Individual single-part removals of the three v7 refinements are small (`no_prior_adaptation` `-0.06 pp`, `no_map_refinement` `+0.01 pp`, `no_cauchy_fusion` `+0.05 pp` with `CB 0.0016` vs `0.0006`), indicating their benefit comes from joint synergy on Detection, Label Shift, `N-BaIoT`, and attack safety rather than one single knob.

**Robustness (Dev Seeds `[0, 1, 2]`):**
- **`ton_iot` + `edge_iiot` 10-shot all cohorts (`4p/{1,2}`, `8p/{1,3}`, `12p/{1,3,5}`, tree-only, 1,344 rows):**
  - All attacks: `tomotax` v7 **`0.9049`** (`FPR 0.0213`, `CritRec 0.9686`, `CB 0.0090`, `ECE 0.0267`, **`4,310.5 KiB`** vs `130,514.7 KiB`). Beats `no_defense` (`0.9026`) and `product_of_experts` (`0.9034`, `ECE 0.0514`).
  - `random_labels`: `0.9042` vs `no_defense` `0.8941` (`+1.01 pp`) and `product_of_experts` `0.8910` (`+1.32 pp`).
  - `region_backdoor`: `0.9019` vs `no_defense` `0.8941` (`+0.78 pp`) and `product_of_experts` `0.8917` (`+1.02 pp`).
  - `triggered_malware`: `0.8890` F1 / `0.0631` CB (vs `3f3fb2d` `0.8752 / 0.1734`, **`2.7×` lower CB**; beats `no_defense` `0.0698` and `informative_weights` `0.0843`).
  - Exact invariance: `renamed_labels` and `reversed_updates` both `max_abs_diff = 0.00e+00` (`42/42` cohort-matched runs).
- **`nbaiot` (`5/10/20` labels, 576 tree-only rows vs v6 neural baselines):**
  - All attacks: `tomotax` v7 **`0.7321`** (`FPR 0.0023`, `CritRec 0.9190`, **`CB 0.0033`**, `ECE 0.1427`, **`2,838.2 KiB`**) — `+1.64 pp` vs v6 (`0.7157`, `CB 0.0219`), beating `stacking_distilled` (`0.7264`, `117,678.2 KiB`), `product_of_experts` (`0.7116`), `no_defense` (`0.7315`), and `informative_weights` (`0.7303`).
  - `triggered_malware`: **`0.7313` F1 / `0.0242` CB** (vs v6 `0.6903 / 0.1459` — **`+4.10 pp` F1 and `6.0×` lower CB**; ahead of `stacking_distilled` `0.7094`, `self_distillation` `0.7027`, and `product_of_experts` `0.7067`).
  - Exact invariance: `renamed_labels` and `reversed_updates` both `max_abs_diff = 0.00e+00` (`18/18` runs).

### 17.4 Honest Limitations (v7)

1. **Unconfirmed on new seeds:** All v7 numbers come from dev seeds `[0, 1, 2]`. Confirmatory seeds `[201..215]` have not been run.
2. **Cell-level win rate vs `product_of_experts`:** Mean Detection rises `+0.41 pp` (`0.8826` vs `0.8785`) and `CB`/`ECE` improve substantially, though `tomotax` wins `5/12` cells (gains concentrate on harder `N-BaIoT` and low-shot cells).
3. **Extreme label skew (`strongly_skewed_mix`):** `stacking_distilled` still leads on `edge_iiot` (`0.9064` vs `0.8672`) and `ton_iot` (`0.8613` vs `0.8257`), at `39×` higher communication.
4. **N-BaIoT cross-device shift:** `tomotax` (`0.7310`) beats `stacking_distilled` (`0.7295`) and `centralized_trees` (`0.6884`), and beats `stacking_distilled` across attacks (`0.7321` vs `0.7264`), while peer-free `self_distillation` (`0.7570` clean / `0.7480` attacks) remains higher.
5. **Robustness scope & stale aggregate record:** `v7` re-ran tree-only methods on `ton_iot`/`edge_iiot` at `10` labels (`1,344` rows) and on `nbaiot` at `5/10/20` labels (`576` rows); neural baselines in `nbaiot` come from `cb6bc25`. `outputs/studies/robustness.json` remains the older Dec 25 08:42 file (`make results STUDY=<study>` was run for the 5 complete studies).
6. **Dataset & security caveats:** Five Edge-IIoTset columns (`udp.stream`, `tcp.srcport`, `tcp.ack`, `icmp.seq_le`, `icmp.transmit_timestamp`) may identify a capture. Taxonomies are constructed rather than multi-vendor. `LightGBM` carries the accepted `CVE-2026-92786` exemption (model loading and SHAP contributions are forbidden in `src/`).

### 17.5 Engineering & Test Verification

- `make check` (10 tools): **`716 passed in 66.30s`**, **`99.41%` branch coverage** (`100%` on `label_maps.py`, `recipient.py`, `units.py`, and `peer_methods.py`), **`1m15.99s` total wall time**.
- Standalone `LightGBM` deployment footprint (`outputs/studies/deployment.json`, Ryzen 5 7600 single-thread CPU): **`3.03–4.58 MiB`**, **`0.0473–0.0865 ms/flow`** single-flow, **`0.0228–0.0470 ms/flow`** batched.

## 18. Development protocol and evidence limits

The contribution under evaluation is recipient-side recovery of unknown coarse peer taxonomies from a few anchors, followed by robust fusion and local tree distillation. [FedMT](https://arxiv.org/abs/2210.02042) already estimates mixed-label correspondences. [DENSE](https://papers.neurips.cc/paper_files/paper/2022/hash/868f2266086530b2c71006ea1908b14a-Abstract-Conference.html) already demonstrates one-shot distillation. Here the recipient uses its own unlabeled flows with peer trees and deploys its own fine-label model. A human analyst would still need to test whether constructed maps reflect natural differences among sites.

### 18.1 Which claims survive reanalysis?

Development estimates below are from the archived runs in section 17. The matched-depth implementation has only a four-cell equivalence check. Keep those scopes separate.

| Claim | Evidence | Qualification |
|---|---|---|
| Communication | 2,091 KiB versus 80,751 KiB for distilled stacking. Mean macro-F1 0.8826 versus 0.8555 and benign FPR 0.00991 versus 0.01649. | Product of experts has the same exchange budget. Report wire payload separately from deployment size and runtime. |
| Fusion | At equal communication, product of experts has macro-F1 0.8785 and FPR 0.00997. With the prior and refinement matched, product combination has 0.8781 and 0.01187. | Removing N-BaIoT reverses the first mean gain from +0.00412 to −0.00142. Report all budgets and datasets. |
| Map refinement | Removing refinement reduces critical recall from 0.9599 to 0.9457. Macro-F1 changes from 0.8826 to 0.8828 and FPR from 0.00991 to 0.00987. | No average F1 benefit established. Fold scores select the blend. The prior and unlabeled statistics use shared training information, so these scores cannot estimate independent generalization. |
| Robustness | Section 17 reports attack-specific results and failures. | Require matched cohorts, clean cost, realized FPR and critical misses. Exclude the stale aggregate and cross-revision comparisons from confirmatory inference. |
| Transfer | Four benchmark datasets include a device holdout on N-BaIoT. | Preserve capture groups, audit proxy features on Edge-IIoTset and report extreme skew separately. No claim of generalization to arbitrary sites. |

### 18.2 Analysis and execution

Within each dataset the test flips all budget differences together, preserving dependence as in [Winkler et al.](https://pubmed.ncbi.nlm.nih.gov/26074200/). This requires independent, sign-symmetric dataset totals under the null. The signed-rank check ranks those totals. Means weight each cell equally. Leave-one-dataset-out bounds use the same weights on the remaining cells. Four blocks yield 16 assignments. Six historical macro-F1 wins against baselines from independent cell flips are descriptive only. Report direction and size even when the test cannot resolve significance.

For each refinement step compute beliefs from the current maps, then update the maps. Select the blend using the statistics of the last deployed update. The student requests only unlabeled targets. Teacher evaluation computes test predictions separately. A changed fold cap invalidates cached tree predictions. Freeze the code, splits, settings, comparison families and decision criteria before any confirmatory run. Recompute affected outcomes under one provenance.

## 19. Resolving classes with the same peer code

### 19.1 Where the product comparison changes sign

Archived detection and component results for seeds 0–2, averaged equally over 5, 10 and 20 labels per class. Each entry gives macro-F1 and benign FPR. The product ablation changes the fusion operator while retaining the same prior adaptation, defenses and refinement policy. The standalone product baseline uses the raw prior, no defenses and no map refinement.

| Dataset | Product baseline | Product ablation | TomoTax teacher | TomoTax student |
|---|---|---|---|---|
| TON-IoT | 0.92209 / 0.03415 | 0.91713 / 0.04072 | 0.92648 / 0.02388 | 0.92039 / 0.03313 |
| CICIoT | 0.97834 / 0.00022 | 0.97605 / 0.00044 | 0.97983 / 0.00000 | 0.97784 / 0.00022 |
| Edge-IIoT | 0.90333 / 0.00444 | 0.89855 / 0.00472 | 0.90521 / 0.00278 | 0.90127 / 0.00416 |
| N-BaIoT | 0.71033 / 0.00106 | 0.72053 / 0.00159 | 0.71346 / 0.00265 | 0.73105 / 0.00212 |

The student loses 0.61, 0.20 and 0.39 percentage points of macro-F1 relative to its teacher on the first three datasets. Each loss exceeds the corresponding gap to the product baseline. On N-BaIoT the student gains 1.76 points relative to the teacher, accounting arithmetically for most of the 2.07-point advantage over product. The 20-label cell contributes 4.82 points of the 6.22-point sum over the three budgets. Distillation changes the classifier and the supervision mix, so this decomposition cannot identify a unique causal mechanism. Differences among the standalone methods also reflect their prior and defense policies.

### 19.2 Recipient-only conditional specialists

The optional `tomotax_specialists` component uses the same tree exchange and student. The recipient forms a code per fine class from the modal group in each estimated transport map. At seed 0 with ten labels, the stable collisions included injection and XSS on TON, two Mirai classes on CIC, and SQL injection, uploading and XSS on Edge. N-BaIoT had no collision in this check. Equal modal codes indicate ambiguity. The full soft maps may still differ.

Require each group to recur unchanged on every retained fold. Fit randomized trees and boosted trees within that group using only recipient anchors. Compare conditional predictions on held-out anchors with the normalized local prior. Select the mixture with the lowest log loss subject to improving the prior loss by the configured margin and preserving at least its number of correct decisions. This is a selection rule on few labels. It gives no guarantee on individual classes or new captures.

For each unlabeled flow let the teacher assign group mass m and within-group probabilities p. Let q be the selected local conditional predictor and a its fitted share. Set w = a(1 − p₍₁₎ + p₍₂₎) using the largest and second largest probabilities. Replace only that group by m((1 − w)p + wq). The weights are convex, the group mass is unchanged and a certain conditional prediction remains fixed. Zero mass stays zero. No classifier survives distillation except the usual student. Claims of mass conservation apply to the targets before the student truncates small entries and fits its trees.

A five-label CIC example exposed a large critical recall loss under an unrestricted mixture. Margin weighting reduced the number of changed unlabeled decisions from 225 to 22 and the critical recall loss from 12.30 to 0.63 percentage points. This example informed the design and is exploratory. Keep the default unchanged pending evaluation of rare classes, shift and robustness.

### 19.3 Bounded development results

The following estimates cover 21 matched development cases. Average the available seeds within each dataset and budget first, then average the cells equally. Budgets 5 and 20 use seeds 0 and 1, and budget 10 uses seeds 0, 1 and 2. This subset differs from the complete archived table in section 19.1. Product scores come from archived paired runs. Each column gives macro-F1 and benign FPR.

| Dataset | Default | Conditional specialists | Product baseline |
|---|---|---|---|
| TON-IoT | 0.91948 / 0.03369 | 0.92217 / 0.03392 | 0.92343 / 0.03221 |
| CICIoT | 0.98041 / 0.00028 | 0.98084 / 0.00028 | 0.98026 / 0.00028 |
| Edge-IIoT | 0.90184 / 0.00514 | 0.90325 / 0.00514 | 0.90532 / 0.00527 |
| Equal-cell mean | 0.93391 / 0.01303 | 0.93542 / 0.01311 | 0.93633 / 0.01259 |

Fifteen exploratory cases informed development. On the six additional cases scored after fixing the rule (seed 1, budgets 5 and 20), specialists won four and lost two against the default. The mean was 0.934475 versus 0.934527 macro-F1, both at 0.012796 FPR. Product attained 0.938866 at 0.010992 FPR. Critical recall averaged 0.97350, 0.97262 and 0.97233 respectively. These are development checks on previously studied datasets. The gap to product shrank on the combined subset, but mean improvement over the default did not replicate. No deployment change follows from these data.

The production path matched the isolated results to the recorded precision at seed 0, ten labels. Selection added approximately 0.40 s on TON, 0.92 s on CIC and 0.63 s on Edge in one CPU run, excluding student fitting. N-BaIoT fell back in 0.002 s. Timing varies with load. The transmitted model payload did not change.

## 20. Full-distribution distillation

### 20.1 Why the specialist gain disappeared

The largest exploratory gain was 1.574 percentage points on TON-IoT with 20 labels at seed 0. On the replication draw, the five-label TON-IoT loss of 0.377 points alone offset four smaller wins. The specialist selection score estimates conditional log loss on a few labeled flows. The deployed student also applies a margin correction, drops small targets and fits shared trees across all classes. A better conditional score can therefore yield worse final decisions.

On that five-label draw, the specialist changed 159 top labels and 300 entries in the sparse training mask. Holding the original mask fixed while using the revised weights gave 0.910896 macro-F1, close to 0.910792 with the specialist mask and below 0.914558 with the original weights. Changing which entries crossed the cutoff explains little of this loss. The control leaves both the revised probabilities and the response of the fitted trees in play.

### 20.2 Design and selection

[Menon et al.](https://proceedings.mlr.press/v139/menon21a.html) analyze how the quality of teacher probabilities affects distillation. [Stanton et al.](https://arxiv.org/abs/2106.05945) distinguish matching a teacher from generalizing to new observations. We measure both, holding the teacher and exchange fixed.

The optional `tomotax_full_distribution` component assigns equal mass to unlabeled flows and keeps every class probability. Hard anchors retain 25% of the total training weight in this check. Each flow contributes one row. For weight w, target q and softmax prediction p over C classes, the cross-entropy gradient is w(p − q). The diagonal curvature approximation is w C/(C − 1) p(1 − p). The gradient matched literal expansion over all classes within 4.45 × 10⁻¹⁶ in numerical checks. Row counts, binning and initial scores can still change the trees. Prediction applies softmax to the [LightGBM custom objective's raw scores](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.train.html).

For seeds 0 and 1, split each 20-label draw into ten retained and ten validation anchors per class. Rebuild recipient predictions and targets using only retained labels. Withhold a fifth of the unlabeled flows from student fitting to measure teacher divergence. Across eight paired checks, mean teacher KL fell from 0.023572 to 0.014918 and validation log loss from 0.242120 to 0.222324. Macro-F1 moved from 0.947436 to 0.947118. Alternatives included certainty weighting, margin weighting, a conditional loss and a shorter fit. We selected the full target with equal flow weights at 120 rounds for probability quality before evaluating seed 2.

### 20.3 Paired development results

Each entry shows default → full distribution on the same seed-2 draw. KL measures teacher-to-student divergence on test flows. Log loss uses their true labels. Lower is better for both.

| Dataset | Labels per class | Macro-F1 | Log loss | Teacher KL |
|---|---:|---:|---:|---:|
| TON-IoT | 5 | 0.91505 → 0.92149 | 0.23606 → 0.23391 | 0.02856 → 0.01863 |
| TON-IoT | 20 | 0.92684 → 0.91995 | 0.23193 → 0.22523 | 0.02595 → 0.01987 |
| CICIoT | 5 | 0.96442 → 0.96380 | 0.15358 → 0.13357 | 0.02412 → 0.01604 |
| CICIoT | 20 | 0.97309 → 0.97337 | 0.11367 → 0.09921 | 0.02293 → 0.01579 |
| Edge-IIoT | 5 | 0.87376 → 0.87558 | 0.49322 → 0.40747 | 0.02302 → 0.01422 |
| Edge-IIoT | 20 | 0.92558 → 0.92629 | 0.21488 → 0.20988 | 0.02283 → 0.01509 |
| N-BaIoT | 5 | 0.71158 → 0.69699 | 1.24446 → 0.95198 | 0.31922 → 0.17427 |
| N-BaIoT | 20 | 0.73944 → 0.74588 | 1.49466 → 1.19567 | 0.14437 → 0.07283 |

Across the six cases outside N-BaIoT, mean macro-F1 was 0.93008 for full distribution, 0.92979 for default and 0.92767 for archived product of experts. Mean log loss fell from 0.24056 to 0.21821. These small F1 gaps depend on the draw.

Across all eight, equal weighting alone with sparse targets produced the highest mean F1 (0.87910), versus default (0.87872) and full distribution (0.87792). Its mean log loss was 0.52390 versus 0.52281 and 0.43212 respectively. Full distribution improved mean critical recall from 0.94415 to 0.95347, but the share of critical flows called benign rose from zero to 0.00556 on 20-label N-BaIoT. Keep the default. Seed 2 was reserved from this screen and had appeared in earlier development. One draw per budget cannot establish robustness under device or temporal shift.
