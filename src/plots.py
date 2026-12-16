"""
plots.py — Interactive Plotly figures for CanineTraitMap.

Three figures power the dashboard:

1. :func:`manhattan_plot`   — GWAS significance landscape across the 38 canine autosomes.
2. :func:`pareto_scatter`   — 2-trait selection space with the non-dominated frontier.
3. :func:`edit_vector_figure` — the same space with an annotation arrow showing where a
   multiplex edit moves one dog.

All styling lives here so ``app.py`` stays a thin UI layer.
"""

import numpy as np
import plotly.graph_objects as go

from src.preprocess import TRAITS

# ---------------------------------------------------------------------------
# Shared scientific theme
# ---------------------------------------------------------------------------

THEME = {
    "font": "Inter, Helvetica Neue, Arial, sans-serif",
    # Both canvases are fully transparent so the figure inherits whatever ground
    # Streamlit paints behind it — no light rectangle floating on a dark page.
    "paper": "rgba(0,0,0,0)",
    "plot": "rgba(0,0,0,0)",
    "text": "#E6EDF3",         # crisp light text: titles, axis labels, ticks, legend
    "muted": "#9BA7B4",        # subtitles & secondary annotation text
    "grid": "#2D3742",         # low-contrast gridlines that recede on dark
    "surface": "#161B22",      # hover/annotation card background
    "marker_edge": "#0E1117",  # marker outline = Streamlit's dark canvas
    # Series colours re-tuned for luminance against a dark ground: the original
    # deep navy/crimson read as near-black on #0E1117.
    "chr_odd": "#58A6FF",      # bright blue
    "chr_even": "#316DCA",     # deeper blue (alternating chromosome bands)
    "significant": "#FF7B72",  # salmon for SNPs past the cutoff
    "pareto": "#F85149",       # frontier dogs
    "dominated": "#6E7A89",    # dominated dogs
    "focus": "#FFB224",        # the dog under study in Tab 2
    "edited": "#3FB950",       # post-edit position
}


def _base_layout(fig, title, subtitle=None, height=520, margin_top=90, title_y=0.98):
    """Apply the shared dark scientific look to any figure.

    Layout note: the title block lives in the top margin anchored at ``title_y``,
    while the horizontal legend sits at y=1.02 — just above the plotting area but
    below the subtitle. That ordering is what keeps the legend from colliding with
    the two-line heading.

    ``margin_top`` and ``title_y`` are parameters because the header needs differ
    per figure: the Manhattan plot carries a longer subtitle and a three-entry
    legend, so it reserves more room (t=115) and anchors its title higher (0.96)
    than the Pareto figures, which are comfortable at the 90/0.98 defaults.
    """
    heading = f"<b>{title}</b>"
    if subtitle:
        heading += f"<br><span style='font-size:12px;color:{THEME['muted']}'>{subtitle}</span>"

    fig.update_layout(
        template="plotly_dark",
        title={
            "text": heading,
            "x": 0.01,
            "xanchor": "left",
            "y": title_y,
            "yanchor": "top",
            "font": {"size": 18, "color": THEME["text"]},
        },
        font={"family": THEME["font"], "color": THEME["text"], "size": 12},
        paper_bgcolor=THEME["paper"],
        plot_bgcolor=THEME["plot"],
        height=height,
        margin=dict(l=70, r=30, t=margin_top, b=60),
        hoverlabel={
            "font_size": 12,
            "font_color": THEME["text"],
            "bgcolor": THEME["surface"],
            "bordercolor": THEME["grid"],
        },
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "x": 0,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"color": THEME["text"], "size": 11},
        },
    )
    # Explicit label/tick colours: plotly_dark alone would leave these at its own
    # grey, which washes out against a transparent canvas.
    axis_kwargs = {
        "zeroline": False,
        "linecolor": THEME["grid"],
        "ticks": "outside",
        "tickcolor": THEME["grid"],
        "tickfont": {"color": THEME["text"], "size": 11},
        "title_font": {"color": THEME["text"], "size": 13},
    }
    fig.update_xaxes(showgrid=False, **axis_kwargs)
    fig.update_yaxes(showgrid=True, gridcolor=THEME["grid"], **axis_kwargs)
    return fig


# ---------------------------------------------------------------------------
# 1. Manhattan plot
# ---------------------------------------------------------------------------


def manhattan_plot(weights, trait_key="WORKING", p_threshold=0.05, height=520):
    """Plot -log10(p) against genomic position, coloured by chromosome.

    Biologically: each point is one SNP tested for association with the trait.
    The higher the point, the less likely the association is chance alone. The
    dashed line is the user's significance cutoff — only SNPs above it are kept
    by ``filter_snps`` and therefore contribute to the polygenic score.
    """
    trait = TRAITS[trait_key]
    p_col = trait["p_col"]
    beta_col = trait["beta_col"]
    y_col = f"NEGLOG10_{p_col}"

    df = weights.sort_values(["CHR", "BP"]).reset_index(drop=True).copy()

    # Build a single continuous x-axis by stacking each chromosome end-to-end,
    # the standard Manhattan layout. A fixed pad keeps chromosomes visually separated.
    offsets, tick_pos, tick_text = {}, [], []
    running = 0.0
    for chrom, block in df.groupby("CHR", sort=True):
        span = float(block["BP"].max() - block["BP"].min())
        offsets[chrom] = running - float(block["BP"].min())
        tick_pos.append(running + span / 2.0)
        tick_text.append(str(chrom))
        running += span + max(span * 0.35, 5_000_000)

    df["X"] = df["BP"] + df["CHR"].map(offsets)
    df["IS_SIG"] = df[p_col] < p_threshold

    fig = go.Figure()

    hover = (
        "<b>%{customdata[0]}</b><br>"
        "Gene: %{customdata[1]}<br>"
        "Chromosome: %{customdata[2]}<br>"
        "Position: %{customdata[3]:,} bp<br>"
        "−log₁₀(p): %{y:.2f}  (p = %{customdata[4]:.3g})<br>"
        "Effect size β: %{customdata[5]:+.3f}<extra></extra>"
    )

    def _custom(block):
        return np.column_stack(
            [
                block["SNP"].to_numpy(),
                block["GENE"].to_numpy(),
                block["CHR"].to_numpy(),
                block["BP"].to_numpy(),
                block[p_col].to_numpy(),
                block[beta_col].to_numpy(),
            ]
        )

    # Non-significant SNPs: alternating navy/blue by chromosome parity.
    background = df[~df["IS_SIG"]]
    for parity, colour, name in ((1, THEME["chr_odd"], "Odd chromosomes"), (0, THEME["chr_even"], "Even chromosomes")):
        block = background[background["CHR"] % 2 == parity]
        if block.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=block["X"],
                y=block[y_col],
                mode="markers",
                name=name,
                marker={"size": 8, "color": colour, "opacity": 0.65,
                        "line": {"width": 0.5, "color": THEME["marker_edge"]}},
                customdata=_custom(block),
                hovertemplate=hover,
            )
        )

    # Significant SNPs: highlighted, sized by |beta| so strong effects read loudest.
    sig = df[df["IS_SIG"]]
    if not sig.empty:
        fig.add_trace(
            go.Scatter(
                x=sig["X"],
                y=sig[y_col],
                mode="markers",
                name=f"Significant (p < {p_threshold:g})",
                marker={
                    "size": 9 + 14 * (sig[beta_col].abs() / max(sig[beta_col].abs().max(), 1e-9)),
                    "color": THEME["significant"],
                    "opacity": 0.9,
                    "line": {"width": 1, "color": THEME["marker_edge"]},
                    "symbol": "circle",
                },
                customdata=_custom(sig),
                hovertemplate=hover,
            )
        )

    # The significance threshold, drawn on the -log10 scale.
    fig.add_hline(
        y=-np.log10(max(p_threshold, 1e-300)),
        line={"dash": "dash", "color": THEME["significant"], "width": 1.5},
        annotation_text=f"p = {p_threshold:g}",
        annotation_position="top right",
        annotation_font_color=THEME["significant"],
    )

    fig.update_xaxes(tickmode="array", tickvals=tick_pos, ticktext=tick_text, title="Chromosome")
    fig.update_yaxes(title="−log₁₀(p)")
    return _base_layout(
        fig,
        f"Manhattan Plot — {trait['label']}",
        f"{int(df['IS_SIG'].sum())} of {len(df)} SNPs pass p &lt; {p_threshold:g} and enter the polygenic score. "
        "Marker size scales with |β|.",
        height=height,
        # Extra headroom: this figure's legend can run to three entries (odd/even
        # chromosomes + significant), and its subtitle is the longest of the three
        # figures, so it is the one most at risk of the heading crowding the legend.
        margin_top=115,
        title_y=0.96,
    )


# ---------------------------------------------------------------------------
# 2. Pareto scatter
# ---------------------------------------------------------------------------


def _frontier_path(scored):
    """Return the Pareto dogs ordered along the frontier (ascending working z)."""
    front = scored[scored["IS_PARETO"]].sort_values(TRAITS["WORKING"]["z_col"])
    return front


def _dog_hover():
    return (
        "<b>%{customdata[0]}</b> — %{customdata[1]}<br>"
        "Working z: %{x:+.2f}<br>"
        "Longevity z: %{y:+.2f}<br>"
        "Observed working score: %{customdata[2]}<br>"
        "Observed lifespan: %{customdata[3]} yrs<extra></extra>"
    )


def _dog_custom(block):
    return np.column_stack(
        [
            block["dog_id"].to_numpy(),
            block["breed"].to_numpy(),
            block["observed_working_score"].to_numpy(),
            block["observed_lifespan_yrs"].to_numpy(),
        ]
    )


def pareto_scatter(scored, selection_weight=None, highlight_dog=None, height=560, title=None):
    """Scatter the population in 2-trait z-score space and mark the Pareto frontier.

    A dog is *non-dominated* (on the frontier) when no other dog beats it on one
    trait without losing on the other — these are the only defensible breeding
    candidates once you refuse to pick a single trait to maximise.
    """
    x_col = TRAITS["WORKING"]["z_col"]
    y_col = TRAITS["LONGEVITY"]["z_col"]

    fig = go.Figure()

    # Quadrant guides at the population mean (z = 0) on both axes.
    fig.add_hline(y=0, line={"color": THEME["grid"], "width": 1})
    fig.add_vline(x=0, line={"color": THEME["grid"], "width": 1})

    dominated = scored[~scored["IS_PARETO"]]
    if not dominated.empty:
        fig.add_trace(
            go.Scatter(
                x=dominated[x_col],
                y=dominated[y_col],
                mode="markers",
                name="Dominated",
                marker={"size": 10, "color": THEME["dominated"], "opacity": 0.75,
                        "line": {"width": 0.8, "color": THEME["marker_edge"]}},
                customdata=_dog_custom(dominated),
                hovertemplate=_dog_hover(),
            )
        )

    front = _frontier_path(scored)
    if not front.empty:
        # Step line connecting the frontier makes the trade-off curve legible.
        fig.add_trace(
            go.Scatter(
                x=front[x_col],
                y=front[y_col],
                mode="lines",
                name="Pareto frontier",
                line={"color": THEME["pareto"], "width": 1.5, "dash": "dot", "shape": "hv"},
                hoverinfo="skip",
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=front[x_col],
                y=front[y_col],
                mode="markers",
                name=f"Pareto-optimal (n={len(front)})",
                marker={"size": 14, "color": THEME["pareto"], "symbol": "diamond",
                        "line": {"width": 1, "color": THEME["marker_edge"]}},
                customdata=_dog_custom(front),
                hovertemplate=_dog_hover(),
            )
        )

    # Optional: the iso-value line of the weighted selection index through the
    # best-scoring dog. Everything on that line is equally good under the
    # breeder's current emphasis, so its slope visualises the chosen trade-off.
    if selection_weight is not None and "SELECTION_INDEX" in scored.columns and len(scored):
        w = float(selection_weight)
        best = scored.loc[scored["SELECTION_INDEX"].idxmax()]
        if 0.0 < w < 1.0:
            x_line = np.linspace(scored[x_col].min() - 0.3, scored[x_col].max() + 0.3, 50)
            # w*x + (1-w)*y = I  ->  y = (I - w*x) / (1-w)
            y_line = (best["SELECTION_INDEX"] - w * x_line) / (1.0 - w)
            fig.add_trace(
                go.Scatter(
                    x=x_line,
                    y=y_line,
                    mode="lines",
                    name=f"Iso-index through {best['dog_id']}",
                    line={"color": THEME["focus"], "width": 1.5, "dash": "dash"},
                    hoverinfo="skip",
                )
            )

    if highlight_dog is not None:
        focus = scored[scored["dog_id"] == highlight_dog]
        if not focus.empty:
            fig.add_trace(
                go.Scatter(
                    x=focus[x_col],
                    y=focus[y_col],
                    mode="markers",
                    name=f"Selected: {highlight_dog}",
                    marker={"size": 20, "color": THEME["focus"], "symbol": "star",
                            "line": {"width": 1.2, "color": THEME["marker_edge"]}},
                    customdata=_dog_custom(focus),
                    hovertemplate=_dog_hover(),
                )
            )

    fig.update_xaxes(title=f"{TRAITS['WORKING']['label']} (z-score) →")
    fig.update_yaxes(title=f"{TRAITS['LONGEVITY']['label']} (z-score) →")
    return _base_layout(
        fig,
        title or "2-Trait Selection Space",
        "Upper-right is simultaneously high-drive and high-durability. Diamonds are non-dominated.",
        height=height,
    )


# ---------------------------------------------------------------------------
# 3. Multiplex edit vector shift
# ---------------------------------------------------------------------------


def edit_vector_figure(scored, dog_id, before, after, modules=(), height=600):
    """Draw the baseline population plus an arrow from ``before`` to ``after``.

    ``before``/``after`` are the ``(z_working, z_longevity)`` tuples returned by
    the user's ``simulate_multiplex_edit``. The arrow is the whole point of the
    module: a single-trait edit usually moves the dog *right and down* (more
    drive, less durability), and only a paired compensatory edit lifts it back
    toward the frontier.
    """
    fig = pareto_scatter(
        scored,
        highlight_dog=None,
        height=height,
        title=f"In Silico Multiplex Edit — {dog_id}",
    )

    bx, by = float(before[0]), float(before[1])
    ax_, ay = float(after[0]), float(after[1])

    # Baseline marker.
    fig.add_trace(
        go.Scatter(
            x=[bx],
            y=[by],
            mode="markers",
            name=f"{dog_id} baseline",
            marker={"size": 20, "color": THEME["focus"], "symbol": "star",
                    "line": {"width": 1.2, "color": THEME["marker_edge"]}},
            hovertemplate=f"<b>{dog_id} — baseline</b><br>Working z: {bx:+.3f}<br>Longevity z: {by:+.3f}<extra></extra>",
        )
    )

    # Post-edit marker.
    fig.add_trace(
        go.Scatter(
            x=[ax_],
            y=[ay],
            mode="markers",
            name=f"{dog_id} post-edit",
            marker={"size": 20, "color": THEME["edited"], "symbol": "star",
                    "line": {"width": 1.2, "color": THEME["marker_edge"]}},
            hovertemplate=(
                f"<b>{dog_id} — post-edit</b><br>Working z: {ax_:+.3f}<br>Longevity z: {ay:+.3f}"
                f"<br>Δ working: {ax_ - bx:+.3f}<br>Δ longevity: {ay - by:+.3f}<extra></extra>"
            ),
        )
    )

    # The vector shift itself: a Plotly annotation arrow in data coordinates
    # (axref/ayref = "x"/"y" anchors the tail to the baseline point).
    if not (np.isclose(bx, ax_) and np.isclose(by, ay)):
        fig.add_annotation(
            x=ax_,
            y=ay,
            ax=bx,
            ay=by,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            showarrow=True,
            arrowhead=3,
            arrowsize=1.3,
            arrowwidth=2.6,
            arrowcolor=THEME["edited"],
            opacity=0.95,
        )

        # Label the magnitude of the shift at the arrow midpoint.
        d_work, d_long = ax_ - bx, ay - by
        fig.add_annotation(
            x=(bx + ax_) / 2.0,
            y=(by + ay) / 2.0,
            text=f"<b>Δ = ({d_work:+.2f}, {d_long:+.2f})</b>",
            showarrow=False,
            yshift=16,
            font={"size": 12, "color": THEME["edited"]},
            bgcolor="rgba(22,27,34,0.88)",
            bordercolor=THEME["edited"],
            borderwidth=1,
            borderpad=4,
        )

    if modules:
        fig.add_annotation(
            xref="paper",
            yref="paper",
            x=0.99,
            y=0.02,
            xanchor="right",
            yanchor="bottom",
            text="<b>Edits applied:</b><br>" + "<br>".join(f"• {m}" for m in modules),
            showarrow=False,
            align="left",
            font={"size": 11, "color": THEME["text"]},
            bgcolor="rgba(22,27,34,0.92)",
            bordercolor=THEME["grid"],
            borderwidth=1,
            borderpad=6,
        )

    return fig
