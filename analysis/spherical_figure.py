"""Paired, data-derived hemisphere maps for RELATE. No fitted embedding or jitter."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Circle


@torch.no_grad()
def paired_coordinates(pole, reference, before, after, eps, *extra):
    """Return [N, stages, 3] measured coordinates, retaining NaNs for excluded rows.

    y is cosine to the pole, x is cosine to the tangent component of reference,
    z is the *norm* in the remaining d-2 dimensions. Relative directions of the
    residuals are lost. Inter-point distances are not embedding distances.
    """
    def unit(v):
        length = v.norm(dim=-1, keepdim=True)
        return v / length.masked_fill(length <= eps, float("nan"))

    u = unit(pole.double())
    ref = reference.double()
    t = unit(ref - (ref * u).sum(-1, keepdim=True) * u)
    v = unit(torch.stack([before, after, *extra], dim=1).double())
    x = (v * t[:, None]).sum(-1)
    y = (v * u[:, None]).sum(-1)
    z = (v - x[..., None]*t[:, None] - y[..., None]*u[:, None]).norm(dim=-1)
    xyz = torch.stack((x, y, z), dim=-1)
    valid = torch.isfinite(xyz).all(dim=(1, 2), keepdim=True)
    return xyz.masked_fill(~valid, float("nan")).cpu().numpy()


@torch.no_grad()
def entry_radii(model):
    """Isolate the native manifold entry with zero history, before any evolution."""
    evo = model.evolution
    if not (evo.spherical_manifold and evo.use_equatorial_projection and evo.use_parallel_transport):
        raise ValueError("Expected spherical projection and parallel transport to be enabled.")
    raw = model.ent_embedding.detach()
    projected, *_ = evo([], raw, model.relation_embedding(), [], 0, 1., return_all=False)
    radii = torch.stack((raw.double().norm(dim=1), projected.double().norm(dim=1)), dim=1)
    if not torch.isfinite(radii).all():
        raise FloatingPointError("Non-finite entity radius")
    return (radii / raw.shape[1]**.5).cpu().numpy()


def transport_coordinates(trace, eps):
    """Same message instances before/after transport, both relative to x_dst."""
    dst = trace["x_dst"]
    pole = trace["u_pole"][trace["edge_type"]]
    m, transported = trace["msg_post_transport"], trace["msg_parallel_transported"]
    coords = paired_coordinates(dst, pole, m, transported, eps)
    norm = m.double().norm(dim=-1)
    error = (transported.double().norm(dim=-1) - norm).abs() / norm.masked_fill(norm <= eps, torch.nan)
    return coords, error.cpu().numpy(), trace["pt_near_antipodal"].cpu().numpy()


def facet_coordinates(target, reference, base, eta, log_prior, valid, eps):
    """The prior selection does not see the target. The oracle is diagnostic only."""
    if not valid.any(dim=1).all():
        raise ValueError("Expected at least one valid facet per active query")
    if not torch.isfinite(log_prior[valid]).all():
        raise FloatingPointError("Invalid prior on an active facet")
    rows = torch.arange(len(base), device=base.device)
    top = log_prior.masked_fill(~valid, -torch.inf).argmax(1)
    # The target norm is constant across all facets of a query.
    direction = eta.double()
    length = direction.norm(dim=-1)
    cosine = torch.einsum("nkd,nd->nk", direction, target.double()) / length.masked_fill(length <= eps, 1.)
    oracle = cosine.masked_fill(~valid | (length <= eps), -torch.inf).argmax(1)
    return paired_coordinates(target, reference, base, eta[rows, top], eps, eta[rows, oracle])


@torch.no_grad()
def collect_spherical_data(trainer, test_loader, eps=1e-6):
    """Single pass for the portable notebook cell. No ranking or training needed."""
    from diagnostics.diagnose_retrieval import _Coverage
    from training.evaluation import HistoricalRegimeEvaluator
    from tqdm.auto import tqdm

    model = trainer.model
    local = model.evolution.evolution_blocks.local_extractor
    coverage = _Coverage(test_loader, "test")
    regimes = HistoricalRegimeEvaluator(coverage.ds)
    modes = [(m, m.training) for m in model.modules()]
    flags = [(m, m.capture_transport_trace, m.last_transport_trace) for m in (local.rgcn, local.rgcn1)]
    old_aux = model.last_auxiliary
    messages, transports, errors, near = [], [], [], []
    queries, hits, ids, groups = [], [], [], []

    def observe(layer, inputs, output):
        tr = layer.last_transport_trace
        if tr is None:
            raise RuntimeError("Missing native RGCN trace")
        messages.append(paired_coordinates(tr["u_pole"][tr["edge_type"]], tr["x_dst"],
                                           tr["x_src_pre_transport"], tr["msg_post_transport"], eps))
        coords, error, flag = transport_coordinates(tr, eps)
        transports.append(coords)
        errors.append(error)
        near.append(flag)

    hook = local.rgcn1.register_forward_hook(observe)
    try:
        model.eval()
        radii = entry_radii(model)
        for batch in tqdm(test_loader, desc="Spherical diagnostics"):
            _, start = coverage.check(trainer, batch)
            hg, q, _, ht, t, gh, gt = trainer._prepare_batch(batch)
            if not len(q):
                continue
            model(history_graphs=hg, target_quads=q, history_times=ht, target_time=t,
                  global_history=gh, global_history_times=gt, _return_pair_only=True,
                  _capture_qualitative=True)
            aux = model.last_auxiliary
            bundle = aux["_qual_facet_bundle"]
            base = bundle["precomputed_eta_comp"]
            pair = aux["q_to_pair"]
            active = bundle["active_pairs"]
            index = torch.full((len(base),), -1, dtype=torch.long, device=q.device)
            index = index.index_copy(0, active, torch.arange(len(active), device=q.device))
            positions = index[pair]
            coords = torch.full((len(q), 3, 3), torch.nan, dtype=torch.float64, device="cpu")
            hit = torch.zeros(len(q), dtype=torch.bool, device="cpu")
            coord_rows, coord_values, hit_rows, hit_values = [], [], [], []
            for rows in (positions >= 0).nonzero().flatten().split(512):
                if not len(rows):
                    continue
                ix = positions[rows]
                mask = bundle["facet_valid"][ix].bool()
                target_ids = q[rows, 2]
                hit_rows.append(rows.cpu())
                hit_values.append(((bundle["facet_ent_id"][ix] == target_ids[:, None]) & mask).any(1).cpu())
                keep = mask.any(1)
                if not keep.any():
                    continue
                r, a = rows[keep], ix[keep]
                coord_rows.append(r.cpu())
                measured = facet_coordinates(
                    aux["_qual_ent_state"][q[r, 2]], aux["_qual_q_sub_state"][pair[r]], base[pair[r]],
                    bundle["facet_eta"][a], bundle["facet_log_alpha"][a], mask[keep], eps,
                )
                coord_values.append(torch.from_numpy(measured))
            if coord_rows:
                coords = coords.index_copy(0, torch.cat(coord_rows), torch.cat(coord_values))
            if hit_rows:
                hit = hit.index_copy(0, torch.cat(hit_rows), torch.cat(hit_values))
            queries.append(coords.numpy())
            hits.append(hit.numpy())
            ids.append(q[:, :4].cpu().numpy())
            groups.extend(regimes.classify_query(*row, start)["regime"] for row in ids[-1].tolist())
    finally:
        hook.remove()
        for mod, capture, trace in flags:
            mod.capture_transport_trace, mod.last_transport_trace = capture, trace
        for mod, training in modes:
            mod.training = training
        model.last_auxiliary = old_aux

    counts = coverage.report(len(groups), len(queries))
    if not queries:
        raise ValueError("No test queries evaluated")
    if not messages:
        raise RuntimeError("No RGCN message traces recorded")
    triplets = np.concatenate(queries)
    return dict(radii=radii, messages=np.concatenate(messages), total_messages=sum(map(len, messages)),
                transport=np.concatenate(transports), norm_error=np.concatenate(errors),
                near_antipodal=np.concatenate(near), queries=triplets[:, :2], oracle=triplets[:, 2],
                facet_hit=np.concatenate(hits), regimes=np.asarray(groups), quadruples=np.concatenate(ids),
                full_test=counts["full"], **{f"coverage_{k}": v for k, v in counts.items()})


def _disk(xyz):
    """Lambert azimuthal equal-area projection scaled to a unit disk."""
    return xyz[..., :2] / np.sqrt(1 + xyz[..., 2:])


def _globe(ax, dark, *, target):
    ink = "#c1d4ed" if dark else "#425b78"
    grid = "#4c6279" if dark else "#c2d1df"
    ax.set(aspect="equal", xlim=(-1.3, 1.3), ylim=(-1.09, 1.09))
    ax.axis("off")
    ax.add_patch(Circle((0, 0), 1, fc="#17283c" if dark else "#f4f8fc", ec=ink, lw=.75))
    a = np.linspace(-np.pi/2, np.pi/2, 181)
    for deg in (-60, -30, 0, 30, 60):
        b = np.deg2rad(deg)
        xyz = np.stack((np.cos(b)*np.sin(a), np.full_like(a, np.sin(b)), np.cos(b)*np.cos(a)), axis=1)
        ax.plot(*_disk(xyz).T, color=ink if deg == 0 else grid, lw=.8 if deg == 0 else .45)
        ax.plot(*_disk(xyz[:, [1, 0, 2]]).T, color=grid, lw=.45)
        tick = 90 - deg if target else deg
        ax.text(1.21*np.cos(b), 1.15*np.sin(b), rf"${tick}^\circ$", ha="center", va="center",
                fontsize=7.5, color=ink)


def _mass(xy, bins):
    """Percentage in each equal-area grid cell, with all observations retained."""
    edges = np.linspace(-1, 1, bins+1)
    hist, _, _ = np.histogram2d(*xy.T, bins=(edges, edges))
    if hist.sum() != len(xy):
        raise ValueError("Observation outside hemisphere map")
    ids = np.searchsorted(edges[1:-1], xy, side="right")
    return 100 * hist[ids[:, 0], ids[:, 1]] / len(xy)


def _paper(theme):
    if theme not in {"light", "dark"}:
        raise ValueError("Expected light or dark")
    if theme == "dark":
        return "#0d1828", "#f7fbff", "#b5c9e1"
    return "white", "#122c46", "#49637b"


def _panel(xyz, target):
    xy = _disk(xyz)
    if not len(xyz):
        return "N/A", xy, np.empty(0)
    cosine = np.clip(xyz[:, 1], -1., 1.)
    if target:
        angle = np.degrees(np.arccos(cosine))
        stat = f"Median {np.median(angle):.2f}°   ·   {np.mean(angle <= 30):.1%} within 30°"
    else:
        lat = np.degrees(np.arcsin(cosine))
        stat = f"RMS latitude {np.sqrt(np.mean(lat**2)):.3g}°"
    return stat, xy, _mass(xy, 81)


def _scale(fig, panels, dark, fg, muted, bottom):
    masses = [mass for _, _, mass in panels if mass.size]
    if not masses:
        return None, None
    lo, hi = min(m.min() for m in masses), max(m.max() for m in masses)
    norm = mpl.colors.LogNorm(lo, hi) if lo < hi else mpl.colors.Normalize(0., hi)
    colors = ["#588cd2", "#48c8de", "#75eed0", "#ffda70", "#ff8250"] if dark else [
        "#8eafcf", "#2876b5", "#164080", "#74276e", "#d33c29", "#ff9c16"]
    cmap = mpl.colors.LinearSegmentedColormap.from_list("mass", colors)
    cax = fig.add_axes([.365, bottom, .56, .014])
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm, cmap), cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=muted, labelsize=7.5, length=2)
    cb.ax.minorticks_off()
    if lo < hi:
        ticks = 10.**np.arange(np.ceil(np.log10(lo)), np.floor(np.log10(hi))+1)
        if len(ticks) < 2:
            ticks = np.geomspace(lo, hi, 3)
        cb.set_ticks(ticks, labels=[f"{v:.3g}" for v in ticks])
    scale = "%, log" if lo < hi else "%"
    fig.text(.045, bottom, f"Share per cell ({scale})   ·   81 × 81 grid", color=fg, fontsize=8)
    return norm, cmap


def _draw_panel(fig, box, panel, scale, dark, fg, target):
    stat, xy, mass = panel
    ax = fig.add_axes(box)
    _globe(ax, dark, target=target)
    if len(xy):
        order = np.argsort(mass)
        ax.scatter(*xy[order].T, c=mass[order], norm=scale[0], cmap=scale[1],
                   s=2.4, lw=0, rasterized=True, zorder=4)
    else:
        ax.text(0, 0, "N/A", ha="center", color=fg)
    fig.text(box[0]+box[2]/2, box[1]-.018, stat, ha="center", fontsize=8.2, color=fg)


def _heading(fig, data, title, muted, fg):
    scope = "Full Test Split" if data["full_test"] else "Partial Test Evaluation"
    fig.text(.035, .97, scope, color=muted, fontsize=8)
    fig.text(.965, .97, "Lambert equal-area projection", ha="right", color=muted, fontsize=8)
    if title:
        fig.text(.5, .97, title, color=fg, fontsize=8.5, weight="bold", ha="center")


_STYLE = {"font.family": "DejaVu Sans", "mathtext.fontset": "stix", "pdf.fonttype": 42,
          "text.usetex": False}


def plot_spherical_maps(data, *, theme="light", figsize=None, title=None):
    """Original 2 x 3 overview, including all non-repeats in the last column."""
    dark = theme == "dark"
    bg, fg, muted = _paper(theme)
    regimes = data["regimes"]
    repeat = np.isin(regimes, ("repeat_in_window", "repeat_out_window"))
    novel = np.isin(regimes, ("new_tail", "cross_relation", "unseen_pair"))
    if not (repeat | novel).all():
        raise ValueError("Unrecognized historical regime")
    groups = [("RGCN message instances", data["messages"], data["total_messages"]),
              ("Repeat queries", data["queries"][repeat], repeat.sum()),
              ("Novel queries", data["queries"][novel], novel.sum())]
    panels = []
    for i, (_, pairs, _) in enumerate(groups):
        paired = pairs[np.isfinite(pairs).all(axis=(1, 2))]
        panels.extend(_panel(paired[:, j], i > 0) for j in range(2))
    with mpl.rc_context(_STYLE):
        fig = plt.figure(figsize=figsize or (9.4, 7.1), facecolor=bg, dpi=160)
        _heading(fig, data, title, muted, fg)
        for col, (name, _, total) in enumerate(groups):
            cx = .18 + .32*col
            count = len(panels[2*col][1])
            fig.text(cx, .915, name, ha="center", weight="bold", fontsize=11, color=fg)
            fig.text(cx, .885, f"{count:,} paired   ·   {total-count:,} excluded", ha="center", fontsize=8, color=muted)
        scale = _scale(fig, panels, dark, fg, muted, .103)
        for k, panel in enumerate(panels):
            col, row = divmod(k, 2)
            cx, y = .18 + .32*col, .535 - .355*row
            label = ("Base direction", r"Facet with highest prior $\alpha_j$") if col else ("Before projection", "After projection")
            fig.text(cx, y+.301, label[row], color=fg, ha="center", fontsize=9, weight="bold")
            _draw_panel(fig, [cx-.147, y+.013, .294, .277], panel, scale, dark, fg, col > 0)
        fig.text(.045, .035, "Left grid     latitude relative to the relation equator", color=muted, fontsize=7.6)
        fig.text(.955, .035, "Center and right grids     angle to the true target at the north pole",
                 ha="right", color=muted, fontsize=7.6)
        return fig


def _cdf(fig, box, series, xlabel, fg, muted):
    ax = fig.add_axes(box, facecolor="none")
    for values, name, color in series:
        if len(values):
            x, count = np.unique(values, return_counts=True)
            ax.step(np.r_[x[0], x], np.r_[0, count.cumsum()/len(values)], where="post",
                    color=color, label=name, lw=1.7)
    if not ax.lines:
        ax.text(.5, .5, "N/A", transform=ax.transAxes, ha="center", color=muted)
    elif len(ax.lines) > 1:
        ax.legend(loc="center left", bbox_to_anchor=(0., 1.105), ncol=2, borderaxespad=0,
                  frameon=False, labelcolor=fg, fontsize=7.5, columnspacing=1.)
    ax.set_xlabel(xlabel, fontsize=8, color=fg)
    ax.set_yticks([0,.25,.5,.75,1], ["0", "25", "50", "75", "100%"])
    ax.tick_params(colors=muted, labelsize=7.5, length=0, pad=4)
    ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
    ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:.2g}"))
    ax.grid(axis="y", color=muted, alpha=.25, lw=.6)
    ax.spines[:].set_visible(False)


def plot_geometry(data, *, theme="light", title=None):
    """Native entry radii, equatorial projection and transport to the destination."""
    bg, fg, muted = _paper(theme)
    dark = theme == "dark"
    columns = [data["messages"], data["transport"]]
    masks = [np.isfinite(c).all(axis=(1, 2)) for c in columns]
    panels = [_panel(c[ok, j], False) for c, ok in zip(columns, masks) for j in range(2)]
    with mpl.rc_context(_STYLE):
        fig = plt.figure(figsize=(9.8, 7.2), facecolor=bg, dpi=160)
        _heading(fig, data, title, muted, fg)
        scale = _scale(fig, panels, dark, fg, muted, .098)
        for col, name in enumerate(("Radius and length", "Equatorial projection", "Parallel transport")):
            cx = .18 + .32*col
            fig.text(cx, .915, name, ha="center", fontsize=11, weight="bold", color=fg)
            if col == 0:
                sub = f"{len(data['radii']):,} entities   ·   empirical CDFs"
            else:
                n = int(masks[col-1].sum())
                sub = f"{n:,} messages   ·   {data['total_messages']-n:,} excluded"
            fig.text(cx, .884, sub, ha="center", fontsize=8, color=muted)
        labels = ("Incoming message", "Projected message", "Before transport", "Transported message")
        for k, panel in enumerate(panels):
            col, row = divmod(k, 2)
            cx, y = .50 + .32*col, .548 - .355*row
            fig.text(cx, y+.287, labels[k], ha="center", fontsize=9, weight="bold", color=fg)
            _draw_panel(fig, [cx-.145, y, .29, .277], panel, scale, dark, fg, False)
        raw, projected = data["radii"].T
        blue, teal = ("#79bbff", "#66e7c0") if dark else ("#215f9c", "#00826f")
        _cdf(fig, [.08,.599,.226,.18], [(raw, "Raw", blue), (projected, "Projected", teal)],
             r"Entity radius $\|e\|/\sqrt{d}$", fg, muted)
        fig.text(.184, .836, "Spherical normalization", ha="center", fontsize=9, weight="bold", color=fg)
        err = data["norm_error"]
        valid = np.isfinite(err)
        _cdf(fig, [.08,.284,.226,.16], [(err[valid], "Transport", teal)],
             r"Relative length error $|\|m'\|/\|m\|-1|$", fg, muted)
        fig.text(.184, .481, "Length preservation", ha="center", fontsize=9, weight="bold", color=fg)
        fig.text(.184, .193, f"{valid.sum():,} measured   ·   {(~valid).sum():,} excluded",
                 ha="center", fontsize=7.7, color=muted)
        fig.text(.184, .173, f"Near-antipodal cases   {data['near_antipodal'].sum():,}",
                 ha="center", fontsize=7.7, color=muted)
        fig.text(.045, .028, "Message instances across snapshots. Latitude is relative to the relation pole (center) or destination entity (right).",
                 color=muted, fontsize=7.8)
        return fig


def plot_alignment(data, *, theme="light", title=None):
    """Base, selected facet and oracle in the same query frame, on matched rows."""
    bg, fg, muted = _paper(theme)
    dark = theme == "dark"
    regimes = data["regimes"]
    groups = [("Repeat", np.isin(regimes, ("repeat_in_window", "repeat_out_window"))),
              ("New tail", regimes == "new_tail"), ("Unseen pair", regimes == "unseen_pair")]
    xyz = np.concatenate((data["queries"], data["oracle"][:, None]), axis=1)
    valid = np.isfinite(xyz).all(axis=(1, 2))
    panels = [_panel(xyz[mask & valid, j], True) for _, mask in groups for j in range(3)]
    with mpl.rc_context(_STYLE):
        fig = plt.figure(figsize=(10., 9.4), facecolor=bg, dpi=160)
        _heading(fig, data, title, muted, fg)
        scale = _scale(fig, panels, dark, fg, muted, .083)
        for j, label in enumerate(("Base direction", r"Highest prior $\alpha_j$", "Nearest facet (oracle)")):
            fig.text(.293+.275*j, .918, label, ha="center", fontsize=11, weight="bold", color=fg)
        for i, (name, mask) in enumerate(groups):
            y = .661 - i*.261
            paired = mask & valid
            n = int(paired.sum())
            recall = f"{data['facet_hit'][paired].mean():.1%}" if n else "N/A"
            fig.text(.023, y+.139, name, color=fg, weight="bold", fontsize=10)
            for k, line in enumerate((f"{n:,} paired", f"{mask.sum()-n:,} excluded", "Candidate recall", recall)):
                fig.text(.023, y+.108-.023*k, line, color=muted if k<3 else fg, fontsize=8)
            for j in range(3):
                _draw_panel(fig, [.158+j*.275, y, .27, .234], panels[3*i+j], scale, dark, fg, True)
        cross = int((regimes == "cross_relation").sum())
        fig.text(.045, .031, "North pole = true target. Recall counts explicit facet IDs. Oracle uses the target only after prediction.",
                 color=muted, fontsize=7.5)
        fig.text(.955, .031, f"Cross-relation omitted   n = {cross:,}", ha="right", color=muted, fontsize=7.5)
        return fig


def save_spherical_figures(data, out_dir="figures/corpus_analysis", *, theme="light",
                           dpi=300, title=None, show=True):
    """Render two figures without additional inference."""
    folder = Path(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    figures = {}
    for name, draw in (("spherical_geometry", plot_geometry), ("spherical_alignment", plot_alignment)):
        fig = draw(data, theme=theme, title=title)
        figures[name] = fig
        try:
            for ext in ("png", "pdf", "svg"):
                fig.savefig(folder / f"{name}_{theme}.{ext}", facecolor=fig.get_facecolor(),
                            bbox_inches="tight", pad_inches=.12, dpi=dpi)
            if show:
                plt.show()
        finally:
            plt.close(fig)
    return figures
