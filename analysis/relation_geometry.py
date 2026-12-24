"""Relation-centered spherical Log maps observed inside the two RGCN layers."""
from pathlib import Path

import numpy as np
import torch

from training.evaluation import SnapshotCoverage


def _measure(trace):
    """One invocation, hence one local source table and one history snapshot."""
    z, cut = trace["source_log"], trace["log_cut"]
    if z is None or cut is None:
        raise ValueError("Expected spherical RGCN with relation-centered Log maps")
    if not torch.isfinite(z).all():
        raise FloatingPointError("Non-finite source Log")
    src, rel = trace["src"], trace["edge_type"]
    # A repeated (source, role) has exactly the same Log, regardless of receiver.
    keys = src * len(trace["u_pole"]) + rel
    _, first = np.unique(keys.cpu().numpy(), return_index=True)
    angles = np.degrees(z.double().norm(dim=-1).cpu().numpy() / np.sqrt(z.shape[-1]))
    ids, invalid = src.cpu().numpy()[first], cut.cpu().numpy()[first]
    _, start, counts = np.unique(ids, return_index=True, return_counts=True)
    values = angles[first]
    span = np.maximum.reduceat(values, start) - np.minimum.reduceat(values, start)
    # Never compute a smaller range by silently dropping an unresolved role.
    complete = ~np.logical_or.reduceat(invalid, start)
    return dict(radius=values[~invalid], span=span[complete & (counts >= 2)],
                messages=len(src), pairs=len(first), excluded=int(invalid.sum()),
                sources=len(start), multi=int((counts >= 2).sum()))


def _paired_logs(graph, trace):
    """Recover global IDs by edge order, including active-only local reindexing."""
    src = graph.edge_index[0].cpu().numpy()
    rel = graph.edge_attr.flatten().cpu().numpy()
    if not np.array_equal(rel, trace["edge_type"].cpu().numpy()):
        raise RuntimeError("History and RGCN trace are misaligned")
    keys = src * len(trace["u_pole"]) + rel
    _, first = np.unique(keys, return_index=True)
    z = trace["source_log"]
    valid = ~trace["log_cut"] & (z.norm(dim=-1) > torch.finfo(z.dtype).eps)
    vectors = z.detach().cpu().numpy()
    ok = valid.cpu().numpy()
    return {(int(src[i]), int(rel[i])): vectors[i] for i in first if ok[i]}, set(src.tolist()), len(first) - int(ok[first].sum())


def _case(window, stamps, target):
    """Compare the final two consecutive snapshots, never cross a window boundary."""
    if len(stamps) < 2:
        return None, 0, 0
    if any(i not in window for i in (-2, -1)):
        return None, 0, sum(len(entry[0][1]) for entry in window.values())
    calls = [window[i][j] for j in (0, 1) for i in (-2, -1)]
    sources = calls[0][1] | calls[1][1]
    common = set.intersection(*(set(c[0]) for c in calls))
    roles = {}
    for entity, rel in sorted(common):
        roles.setdefault(entity, []).append(rel)
    eligible = [e for e in roles if len(roles[e]) >= 2]
    if not eligible:
        return None, 0, len(sources)
    entity = min(eligible, key=lambda e: (-len(roles[e]), e))
    ids = roles[entity]
    logs = np.array([[c[0][entity, r] for r in ids] for c in calls], dtype=float)
    return dict(entity=entity, roles=ids, times=tuple(map(int, stamps[-2:])), target=int(target),
                logs=logs.reshape(2, 2, len(ids), -1)), len(eligible), len(sources)


def _coordinates(pair):
    """Exact isometry of a pair of vectors in ONE tangent space, in angular units."""
    a, b = np.degrees(pair / np.sqrt(pair.shape[-1]))
    lengths = np.linalg.norm([a, b], axis=1)
    if np.any(lengths <= np.finfo(float).eps):
        raise ValueError("Undefined Log direction")
    along = np.dot(a / lengths[0], b)
    normal = np.linalg.norm(b - along * a / lengths[0])
    return np.array([[lengths[0], 0.], [along, normal]]), np.degrees(np.arctan2(normal, along))


@torch.no_grad()
def collect_relation_geometry(trainer, test_loader):
    model = trainer.model
    local = model.evolution.evolution_blocks.local_extractor
    layers = (local.rgcn, local.rgcn1)
    modes = [(m, m.training) for m in model.modules()]
    saved = [(m, m.capture_transport_trace, m.last_transport_trace) for m in layers]
    coverage = SnapshotCoverage(test_loader.dataset, "test")
    rows = {m: [] for m in layers}
    hooks = []
    n = batches = matched = population = excluded = 0
    best = None

    def observe(layer, inputs, output):
        nonlocal excluded
        if layer.last_transport_trace is None:
            raise RuntimeError("Missing RGCN transport trace")
        j = layers.index(layer)
        idx, graph = pending[j].pop(0)
        trace = layer.last_transport_trace
        rows[layer].append(_measure(trace))
        if idx >= -2:
            record = _paired_logs(graph, trace)
            window.setdefault(idx, {})[j] = record
            excluded += record[2]

    try:
        model.eval()
        for m in layers:
            m.capture_transport_trace, m.last_transport_trace = True, None
            hooks.append(m.register_forward_hook(observe))
        for batch in test_loader:
            coverage.check(trainer, batch)
            hg, q, _, ht, t, gh, gt = trainer._prepare_batch(batch)
            if not len(q):
                continue
            before = [len(rows[m]) for m in layers]
            window = {}
            history = hg[-model.L:]
            pending = [[(i, g) for i, g in enumerate(history, -len(history)) if g.edge_attr.numel()]
                       for _ in layers]
            model.encode_history(hg, ht, t, gh, gt)
            expected = sum(g.edge_attr.numel() > 0 for g in hg[-model.L:])
            if any(len(rows[m]) - k != expected for m, k in zip(layers, before)):
                raise RuntimeError("Incomplete RGCN layer coverage")
            case, count, total = _case(window, ht[-model.L:], t)
            matched += count
            population += total
            if case is not None and (best is None or (-len(case["roles"]), case["target"], case["entity"])
                                     < (-len(best["roles"]), best["target"], best["entity"])):
                best = case
            n += len(q)
            batches += 1
    finally:
        for hook in hooks:
            hook.remove()
        for m, flag, trace in saved:
            m.capture_transport_trace, m.last_transport_trace = flag, trace
        for m, mode in modes:
            m.training = mode

    data = dict(coverage=coverage.report(n, batches, verbose=True), layers=[], case=best,
                matched=matched, population=population, excluded=excluded,
                dataset=test_loader.dataset.dataset_name, raw_num_rels=test_loader.dataset.raw_num_rels)
    share = matched / population if population else float("nan")
    print(f"Eligible source-windows {matched}/{population} ({share:.2%}) | "
          f"undefined directions excluded {excluded} | most shared roles, then earliest target, lowest ID")
    for i, parts in enumerate(rows.values(), 1):
        layer = {k: sum(p[k] for p in parts)
                 for k in ("messages", "pairs", "excluded", "sources", "multi")}
        for k in ("radius", "span"):
            layer[k] = np.concatenate([p[k] for p in parts]) if parts else np.empty(0)
        data["layers"].append(layer)
        print(f"RGCN {i} | {len(parts)} snapshot calls | {layer['messages']} message instances | "
              f"{layer['pairs']} source-role instances ({layer['excluded']} cut exclusions) | "
              f"{layer['sources']} sources | multi-role included {len(layer['span'])}/{layer['multi']}")
    return data


def plot_relation_geometry(data):
    """Compare two observed source Logs per panel. Each panel has its own tangent basis."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Arc, FancyArrowPatch

    case = data.get("case")
    label = "Full Test Split" if data["coverage"]["full"] else "Partial Test Evaluation"
    style = {"figure.facecolor": "white", "axes.facecolor": "white", "text.color": "black",
             "font.family": "DejaVu Sans", "font.size": 10, "savefig.facecolor": "white"}
    with plt.rc_context(style):
        if case is None:
            fig, ax = plt.subplots(figsize=(8, 2))
            ax.axis("off")
            fig.text(.05, .74, label)
            ax.text(.5, .5, "No source with two shared roles and defined directions in both snapshots.",
                    ha="center", va="center", transform=ax.transAxes)
            return fig
        roles = case["roles"][:3]
        a, b = case["times"]
        fig, axes = plt.subplots(2, len(roles), figsize=(11, 7.15), squeeze=False)
        fig.subplots_adjust(left=.105, right=.965, top=.785, bottom=.17, wspace=.16, hspace=.38)
        fig.text(.038, .932, f"Entity {case['entity']} across relations", size=19, weight="bold")
        fig.text(.96, .945, f"{data['dataset']}   /   {label}", ha="right", size=10)
        fig.text(.038, .879, "Arrow length = distance to the relation pole     ·     Arc = change in Log direction",
                 size=10)
        handles = [Line2D([], [], color="black", ls=ls, lw=1.5, marker=m, markerfacecolor=fc,
                          markersize=5) for ls, m, fc in [("--", "o", "white"), ("-", "o", "black")]]
        fig.legend(handles, [f"t = {a}", f"t = {b}"], ncol=2, frameon=False,
                   loc="upper right", bbox_to_anchor=(.97, .924), handlelength=2.8)
        logs = case["logs"][:, :, :len(roles)]
        coords = [[_coordinates(pair) for pair in layer.transpose(1, 0, 2)] for layer in logs]
        points = np.stack([xy for row in coords for xy, _ in row])
        scale = np.linalg.norm(points, axis=-1).max()
        xmin, xmax = min(0., points[..., 0].min()), points[..., 0].max()
        ymax = points[..., 1].max()
        # Pad only the shorter axis so all panels have the same physical units.
        box = axes[0, 0].get_position()
        aspect = box.width * fig.get_figwidth() / (box.height * fig.get_figheight())
        height = max(ymax + .24*scale, (xmax - xmin + .24*scale)/aspect)
        half_width = height * aspect / 2
        mid = (xmax + xmin) / 2
        for i, row in enumerate(coords):
            for j, (xy, turn) in enumerate(row):
                ax = axes[i, j]
                ax.axis("off")
                ax.set_aspect("equal", adjustable="box")
                ax.set(xlim=(mid-half_width, mid+half_width), ylim=((ymax-height)/2, (ymax+height)/2))
                if not i:
                    raw = data["raw_num_rels"]
                    name = f"Relation {roles[j]}"
                    if roles[j] >= raw:
                        name += f"  (inverse of {roles[j]-raw})"
                    ax.text(.5, 1.08, name, transform=ax.transAxes, ha="center",
                            weight="bold", size=13)
                radius = .38 * np.linalg.norm(xy, axis=1).min()
                if turn > 0:
                    ax.add_patch(Arc((0, 0), 2*radius, 2*radius, theta1=0, theta2=turn,
                                     color="black", lw=.85))
                for k, (x, y) in enumerate(xy):
                    ax.add_patch(FancyArrowPatch((0, 0), (x, y), arrowstyle="-|>", mutation_scale=10,
                                                 shrinkA=0, shrinkB=2, lw=1.5, color="black",
                                                 linestyle="-" if k else "--"))
                    ax.plot(x, y, "o", ms=5.8, mec="black", mfc="black" if k else "white")
                ax.plot(0, 0, "o", color="black", ms=4)
                ax.text(-.025*scale, -.02*scale, rf"$u_{{{roles[j]}}}$", ha="right", va="top")
                r0, r1 = np.linalg.norm(xy, axis=1)
                ax.text(.5, -.092, f"{r0:.1f}°  →  {r1:.1f}°     |     Turn  {turn:.1f}°",
                        ha="center", transform=ax.transAxes, size=10.5)
            box = axes[i, 0].get_position()
            fig.text(.042, (box.y0+box.y1)/2, f"RGCN  {i+1}", rotation=90,
                     ha="center", va="center", weight="bold", size=11)
        for y in (.851, .47, .105):
            fig.add_artist(Line2D([.035, .965], [y, y], transform=fig.transFigure, color="black", lw=.5))
        n, total = data["matched"], data["population"]
        fig.text(.038, .065, f"Eligible source-windows   {n:,} / {total:,}  ({n/total:.2%})"
                 f"      ·      Most shared roles, then earliest target and lowest entity ID"
                 f"      ·      {len(roles)} of {len(case['roles'])} roles by ID", size=9)
        fig.text(.038, .028, "Each panel uses its own tangent plane. The earlier Log sets the horizontal direction. "
                 "All panels use the same scale.", size=9)
        return fig


def save_relation_geometry(data, directory="figures/relation_log"):
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    fig = plot_relation_geometry(data)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(path / f"log_map_light.{ext}", dpi=240, bbox_inches="tight", facecolor="white")
    return fig
