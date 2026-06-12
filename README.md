# AlphaSAGE-India: Structure-Aware Alpha Mining via GFlowNets for NSE

This repository contains a standalone, production-ready adaptation of the ICLR 2026 research framework: **"ALPHASAGE: STRUCTURE-AWARE ALPHA MINING VIA GFLOWNETS FOR ROBUST EXPLORATION"**. The system has been customized to run directly on the Indian Equity Market (NSE) using real-time data streams, bypassing historical dependencies on rigid platforms like Microsoft Qlib.

---

## Core Architecture and Mathematical Framework

Traditional automated alpha discovery frameworks relying on standard Reinforcement Learning (RL) face critical bottlenecks: severe reward sparsity during cold-starts, mode collapse towards a single highly correlated expression path, and inadequate token-sequence models (like sequential LSTMs) that fail to capture hierarchical mathematical logic.

AlphaSAGE addresses these interconnected issues using three mathematical layers:

1. [cite_start]**Structure-Aware Tree Encodings:** Expressions are treated as Abstract Syntax Trees (AST) parsed through a Relational Graph Convolutional Network (RGCN)[cite: 16, 55]. [cite_start]This representation is invariant to semantically identical syntax variations (e.g., $open + close$ vs $close + open$)[cite: 201].

2. [cite_start]**Generative Flow Networks (GFlowNets):** Formula mining is treated as a state-space trajectory $\tau = (s_0 \rightarrow s_1 \rightarrow \dots \rightarrow s_n = \alpha)$ inside a directed acyclic graph[cite: 113]. [cite_start]The policy is trained using Trajectory Balance (TB) loss[cite: 192]:
   $$\mathcal{L}_{TB}(\tau) = \left( \log Z_{\theta} + \sum_{t=1}^{n} \log P_F(s_t|s_{t-1}; \theta) - \log R(s_n) - \sum_{t=1}^{n} \log P_B(s_{t-1}|s_t; \theta) \right)^2$$
   [cite_start]This guarantees that the probability of sampling any unique alpha expression is directly proportional to its downstream reward metric ($P_{\theta}(\alpha) \propto R(\alpha)$), driving multi-modal exploration[cite: 107, 592].

3. [cite_start]**Multi-Faceted Dense Rewards:** The global reward objective balances raw signal returns with structural diversity[cite: 226, 227]:
   $$R(\alpha, T) = R_{IC}(\alpha) + \lambda(T)R_{SA}(\alpha) + \eta(T)R_{NOV}(\alpha)$$
   [cite_start]Where $R_{IC}$ evaluates the absolute cross-sectional correlation magnitude[cite: 229]:
   $$R_{IC}(\alpha) = \left| \mathbb{E}_d \left[ \frac{\text{Cov}(\alpha(X_d), y_d)}{\sqrt{\text{Var}(\alpha(X_d)) \cdot \text{Var}(y_d)}} \right] \right|$$
   [cite_start]$R_{SA}$ measures structural-behavioral alignment [cite: 231][cite_start], and $R_{NOV}$ applies a dynamic cross-correlation penalty against a factor library $\mathcal{F}_{\text{known}}$ to filter out redundant variations[cite: 233, 234]:
   $$R_{NOV}(\alpha) = 1 - \max_{\alpha' \in \mathcal{F}_{\text{known}}} |IC(\alpha, \alpha')|$$

---

## Repository Structure

```text
AlphaSAGE_India/
├── src/
│   ├── __init__.py           # Package namespace marker (empty)
│   ├── alpha_gfn/
│   │   └── __init__.py       # GFlowNet core module marker (empty)
│   └── alphagen/
│       └── __init__.py       # Factor compilation module marker (empty)
├── train_gfn_india.py        # Alpha Generation Layer (GFlowNet Core)
├── run_adaptive_india.py     # Alpha Combination Layer (Multicollinearity Engine)
└── README.md                 # System Documentation
