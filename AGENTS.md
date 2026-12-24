# RELATE research guidelines

## Research freedom

Respect the user's constraints for each task. Treat the [current architecture](docs/report.md) as a baseline. Propose simpler or novel alternatives, state a testable hypothesis, and isolate changes where possible. Keep unrelated behavior stable.

## Design defaults

- Learn end to end. Fuse structural, temporal, and historical evidence into representations before a single scoring pass. Keep gradients flowing from prediction loss through the encoder. Avoid Facet and additive corrections to prediction logits. ConvTransE and PredictionNLL are replaceable.
- Prefer learned vector interactions and biased neural layers. Avoid heuristics, embedding concatenation, scalar or summary-statistic input features, redundant normalization, and unjustified hyperparameters. Explain exceptions, such as bias-free maps that preserve zero input.
- For Riemannian operations, check base points, tangency, norms, and degenerate cases.

## Scientific integrity

- Use only history strictly before the target time, including cached and inverse events. Keep target labels out of inference. Select checkpoints on validation data when available.
- Compare identical query populations and filtering rules. Report coverage, missing groups, uncertainty, and reproducibility details. For full evaluations, include filtered MRR, Hits@k, regime counts and metrics, and Macro-MRR.
- Prefer forward tensors. Verify reconstructions numerically. Preserve model state, gradients, and optimizer behavior during diagnostics.
- Write precisely. Distinguish hypotheses, proofs, and observations. Label schematics and disclose sample selection. Never distort measurements.

## Engineering

Follow the [project layout](README.md). Prefer batched operations. Profile GPU synchronization and copies before optimizing. Check output equivalence after refactors and flag checkpoint incompatibilities.

Run relevant tests from the repository root. Use `python3 -m unittest discover -s tests` for the full suite. Check gradients after model changes and restart the kernel for notebook checks. Report what was verified and what remains untested.
