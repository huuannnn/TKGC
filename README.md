# RELATE

Run [main.ipynb](main.ipynb) from the repository root. The default configuration uses YAGO. Restart the kernel and train a fresh checkpoint. The three-channel convolution and historical encoder are incompatible with earlier checkpoints.

Evolution produces the entity table. RATK reads that table and predicts dynamic relations and lag weights. Entity-Relation Fusion transports RATK displacements from the base relation poles to entities with matching directed roles. One retraction produces the shared table for subjects, historical targets and candidates.

The Historical Query Encoder builds one vector per subject–relation pair from three channels.

- **Same** gates historical target embeddings using event content and the lag embeddings of distinct active snapshots.
- **Cross** transfers the subject's history under other relations using each source relation's lag kernel.
- **Peer** aggregates paths through shared historical objects, excluding the same subject and the shared object as the final target.

Query-ConvTransE stacks the fused subject, dynamic relation and history vector. A single dot product against the fused table followed by scaled log-softmax produces the entity distribution. Training uses filtered prediction NLL. The final notebook cell defines three leave-one-channel-out configurations.

Validation and test reports include regime breakdowns and coverage. The previous facet-specific audits and ablation suite target the [earlier implementation](https://github.com/huuannnn/TKGC/tree/68f644d).

Run the regression suite with `python3 -m unittest discover -s tests`.
