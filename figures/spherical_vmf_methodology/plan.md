# Drawing Plan: `relate-spherical-vmf` (504 pt × 214 pt)

## 1. Canvas & Grid
- **Width**: `504 pt` (IEEE/ACM double-column width), **Height**: `214 pt` (aspect ratio `2.36`, clean white background `#ffffff`).
- **Three Horizontal Panels** (`y = 6..186`, `h = 180 pt`, `w = 158 pt` each, `9 pt` gutters):
  - `p:p-single` at `x = 6..164` (`cx = 85, cy = 97, R = 50`)
  - `p:p-riemann` at `x = 173..331` (`cx = 252, cy = 97, R = 50`)
  - `p:p-vmf` at `x = 340..498` (`cx = 419, cy = 97, R = 50`)
- **Panel Header Band**: `y = 6..23` (title centred at `y = 17.5`, `7 pt` bold).
- **Bottom Verdict Pill inside each panel**: `y = 165..181` (`h = 16 pt`, `w = 146 pt`, `rx = 3`), crisp summary with formula/icon.
- **Unified Legend Strip**: `y = 192..209` (`x = 6..498`), 4 horizontal items evenly spaced across `504 pt` with `6.5 pt` text.

## 2. Geometric Elements per Panel (3D Orthographic Projection `yaw = -24°`, `pitch = 16°`, `R = 50 pt`)
- **Panel (a)**:
  - Sphere outline (`stroke="#64748b"`, `0.7 pt`), subtle equator & meridian dashed arcs (`#cbd5e1`).
  - Large single convex spherical cap centred at compromise vector $\eta_{\mathrm{single}}$ (`fill="#fee2e2"`, `stroke="#dc2626"`, `0.9 pt`).
  - Vector arrow from sphere centre $O$ to $\eta_{\mathrm{single}}$, labelled $\eta(s,r,t)$ outside top-right.
  - Identical target positions: $o_1$ (repeat, `#16a34a`) at upper-right, $o_2$ (novel target, `#16a34a`) at lower-left, and 6 red impostor dots (`#dc2626`) trapped inside the wide single cap!
- **Panel (b)**:
  - Sphere $\mathcal{S}_d$ with north relation pole $\hat{u}_r(t)$ (`#7c3aed`) and bold purple equatorial great circle (`\Pi_{\hat{u}_r(t)}^\perp`, anti-polar collapse).
  - Tilted 3D tangent plane patch $\mathcal{T}_{\hat{x}}\mathcal{S}_d$ (`fill="#dbeafe"`, `stroke="#2563eb"`) anchored at $\hat{x}_u(t^-)$.
  - Tangential velocity vector $v_{\mathrm{tan}} = \Pi_{\hat{x}}^\perp(v)$ (`#2563eb` arrow) orthogonal to $\hat{x}_u(t^-)$ (right-angle marker), dashed retraction projection down to the geodesic arc on $\mathcal{S}_d$ landing on $\mathrm{Retr}_{\hat{x}}(v)$ (`#16a34a`).
- **Panel (c)**:
  - Same sphere and exact same coordinates for $o_1$, $o_2$, $o_3$ (inductive base) and the 6 red false-positive dots as Panel (a).
  - Three tight, high-concentration vMF spherical caps:
    - $\eta_0$ (blue `#dbeafe` / `#2563eb`) around $o_3$
    - $\eta_1$ (green `#dcfce7` / `#16a34a`) around $o_1$ (repeat)
    - $\eta_2 \in \mathcal{B}_{r^*}(\epsilon)$ (green `#dcfce7` / `#16a34a`) around $o_2$ (diffused novel target)
  - One wider dashed amber spherical cap (`fill="#fef3c7"`, `stroke="#d97706"`, dashed) for the $\le \epsilon$ truncated tail with shortened resultant arrow $\eta_{\mathrm{tail}} = \kappa_q \bar{R}\bar{\mu}$ (`R_bar < 1`).
  - All 6 red false-positive dots sit cleanly in the white void outside every cap!

## 3. Visual Check List
1. Zero overlapping text or TeX paths (`tex_fill.py --check` + `check.py` 0 errors).
2. All font sizes `>= 6.0 pt` (`6.5 pt` body labels, `7.0 pt` panel headers).
3. Identical 3D coordinates for $o_1, o_2$ and false-positive cluster across Panels (a) and (c) so the visual contrast is immediate in < 3 seconds.
4. High contrast (`>= 4.5:1`) on every text and formula against white/pastel backgrounds.
