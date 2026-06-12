# AlphaSAGE-India: Structure-Aware Alpha Mining via GFlowNets for NSE

This repository contains a standalone, production-ready adaptation of the AlphaSAGE research framework. The system has been customized to run directly on the Indian Equity Market (NSE) using real-time data streams, bypassing historical dependencies on rigid platforms like Microsoft Qlib.

---

## Core Architecture and Framework

Traditional automated alpha discovery frameworks relying on standard Reinforcement Learning (RL) face critical bottlenecks: severe reward sparsity during cold-starts, mode collapse towards a single highly correlated expression path, and inadequate token-sequence models that fail to capture hierarchical mathematical logic.

AlphaSAGE addresses these interconnected issues using three distinct layers:

1. **Structure-Aware Tree Encodings:** Expressions are treated as Abstract Syntax Trees (AST) parsed through a Relational Graph Convolutional Network (RGCN). This representation ensures that the model recognizes semantically identical formulas instead of treating them as completely different sequences.
2. **Generative Flow Networks (GFlowNets):** Formula mining is treated as a state-space trajectory inside a directed acyclic graph. GFlowNets ensure that the probability of sampling any unique alpha expression is directly proportional to its downstream reward metric, driving multi-modal exploration and preventing the system from getting stuck on a single type of formula.
3. **Multi-Faceted Dense Rewards:** The global reward objective balances raw signal returns with structural diversity. It evaluates the absolute cross-sectional correlation magnitude alongside structural-behavioral alignment and a dynamic novelty filter that applies penalties against a known factor library to filter out redundant variations.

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
