# RELATE

Run [main.ipynb](main.ipynb) from the repository root. The default configuration uses YAGO. Restart the kernel and train a new checkpoint when switching from the facet model.

Evolution produces the entity table. RATK provides the dynamic relations and lag kernel. Composer combines three history embeddings before decoding.

- **Roles** encode the two endpoints of each historical event jointly.
- **Local history** groups repeated events by triple and transfers information across relations.
- **Peers** aggregate other subjects' interactions through shared historical objects.

Composer retracts the subject once and passes the RATK relation through unchanged. ConvTransE returns a single log probability distribution over the evolved entity table. Training uses filtered prediction NLL. The final notebook cell defines the three leave-one-source-out configurations.

Validation and test reports include regime breakdowns and coverage. The previous facet-specific audits and ablation suite target the [earlier implementation](https://github.com/huuannnn/TKGC/tree/68f644d).

Run the regression suite with `python3 -m unittest discover -s tests`.
