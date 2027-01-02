# RELATE (TKGC) — MANDATORY RULES

Every architectural proposal, mathematical derivation, code edit, and experiment in this project MUST strictly comply with all rules below without exception.

## 1. Configuration, Causality & Fairness
1. **Fixed Scale:** Keep `d = 32` (embedding dim), `L = 2` (local window), `K = 16` (global relation lag horizon), and `num_same_modes = 128` fixed. Never inflate dimensions or widen windows for benchmark gains.
2. **`L = 2` Local Window Fairness:** The local R-GCN encoder may observe ONLY chronological snapshots in `[t - L, t - 1]` (`[G_{t-2}, G_{t-1}]`). Never sneak older active snapshots outside `[t-2, t-1]` per entity into the local branch.
3. **Strict Causality (`< t`):** Every state update, cached/inverse history lookup, relation statistic, and answer filter must use only timestamps `< t` (zero leakage from `>= t` or target labels). Select checkpoints strictly on validation data.

## 2. Architecture & Mathematical Grounding
4. **End-to-End Unified Principle:** Fuse structural, temporal, and historical evidence into representations before a single scoring pass (keep gradients flowing end-to-end; avoid post-hoc additive logit patches). Every operation must carry a clear geometric or probabilistic meaning within one unified framework—never patch disconnected micro-tricks.
5. **Zero Heuristics & Unjustified Knobs:** No data-patched `if-else` rules, hard-coded thresholds, or ad-hoc hyperparameters (`lambda`, `alpha`, `tau`, temperatures, manual mixing weights) unless derived directly from the mathematical formulation.
6. **Pure Vector Modulations (No Raw Scalars):** Never feed scalar quantities or raw counting statistics (degrees, occurrence counts, repeat ratios, scalar time gaps, weight sums) into `nn.Linear` / MLPs. All gates and modulations must operate on vectors in `R^d` / `S_d`.
7. **Riemannian Integrity & No Stacked Normalizations:** Do not chain `LayerNorm`, `L2-norm`, and `spherical_project` sequentially on `S_d` (`||x||_2 = sqrt(d)`). Verify base points, tangency, norms, and degenerate cases for all Riemannian operations.
8. **No Attention Blocks:** Do not add Self-Attention, Multi-Head Attention, or Cross-Attention modules.

## 3. PyTorch, Initialization & Code Hygiene
9. **Clean Initialization & Genuine Gradients:**
   - **No zero-init hacks:** Never use `torch.zeros` / `nn.init.zeros_` on weights to mute a branch back to a baseline.
   - **No dummy `* 0.0` autograd touches:** Every declared parameter must genuinely participate in forward computation.
   - **Zero dead code:** When retiring or replacing a mechanism, delete all associated code, parameters, and config flags, and flag any checkpoint incompatibility.
10. **Linear Layer Policy & Out-of-Place Ops:**
    - Standard `nn.Linear` layers must use `bias=True` and `in_features >= d` (explicitly justify any bias-free map, e.g., zero-preserving linear operators).
    - All tensor operations in `forward` must be strictly out-of-place (no `+=`, `*=`, `.add_()`, or in-place slice writes), and never call raw `F.linear` in place of module/parameter structure.

## 4. Throughput, VRAM & Engineering
11. **Full Vectorization & Bounded Memory:** Follow the [project layout](README.md). Avoid Python loops over queries/poles, `attach/detach` churn, dense `[Q, |V|]` allocations, unnecessary GPU-CPU syncs, and graph references retained across steps/epochs (`Reserved VRAM` leaks).
12. **Verification Discipline:** Run `python3 -m unittest discover -s tests` from `TKGC/`, verify gradient coverage and numerical equivalence after refactors, preserve model/optimizer state during read-only diagnostics, and restart the kernel for notebook checks. Clearly report what was verified vs. untested.

## 5. Research Workflow & Evaluation Standards
13. **Critical Scientific Analysis (Devil's Advocate):** Analyze user and agent hypotheses candidly—exposing mathematical flaws, distributional skew, or hidden trade-offs—without uncritical agreement or arbitrary dismissal of the [baseline architecture](docs/report.md). Distinguish hypotheses, proofs, and observations; never distort measurements.
14. **Evaluation Integrity:** Compare identical query populations and filtering rules. For full evaluations, report filtered MRR, Hits@k, per-regime counts and metrics, Macro-MRR, coverage, and reproducibility details.
15. **Small Sub-TKG Experiments & 2-Run Hard Cap:** Run initial empirical checks ONLY on small splits or compact sub-TKGs (never launch full benchmarks unprompted). **Stop after at most 2 runs** if an error, contradiction, or `repeat` vs. `inductive / unseen` trade-off appears—do not enter a trial-and-error patching loop; report exact metrics and root-cause analysis first.
16. **Concise Proposals (1–3 Options):** Present at most 1 to 3 strongest options when proposing solutions.
17. **Claim-Bounded Critique & Acceptance Stopping Rule:** Use critical analysis (Rule 13) strictly to verify mathematical soundness and protect the paper's **core claims**—never to expand the problem scope indefinitely. Once a solution is mathematically unified, complies with Rules 1–16, and resolves the core claims, **accept it and stop** rather than adding branches to eliminate natural boundary trade-offs (which belong in *Limitations*).
