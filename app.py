"""
app.py — CanineTraitMap Streamlit dashboard.

Open-source Canine Multi-Trait Polygenic Risk, Selection & Multiplex Edit Pipeline.

Tab 1 — GWAS & Multi-Trait Selection Explorer: Manhattan plot + Pareto frontier.
Tab 2 — In Silico Multiplex Edit Simulator: move one dog through edit space and
        watch the vector shift across the frontier.

All genetics math is imported from the user-owned ``src/pgs.py``; this file is
presentation only.
"""

import pandas as pd
import streamlit as st

from src.pgs import simulate_multiplex_edit
from src.plots import edit_vector_figure, manhattan_plot, pareto_scatter
from src.preprocess import (
    EDIT_DISCLAIMER,
    EDIT_MODULES,
    TRAITS,
    add_selection_index,
    build_edit_dict,
    describe_edit_coverage,
    load_genotypes,
    load_gwas_weights,
    score_population,
)

# Deadband for z-score comparisons. Re-running the dot product in
# simulate_multiplex_edit can return a value that differs from the baseline by
# ~1e-17 even when the edit touched no SNP inside that trait's filtered weight
# set — e.g. the olfactory module's SNPs are dropped from the longevity score by
# the p-cutoff, so longevity genuinely does not change. Treating that drift as a
# real decrease renders it as "−0.000" and wrongly trips the trade-off warning.
# Anything below this threshold is 1000x smaller than the 3-decimal display
# precision, so snapping it to zero cannot hide a shift a user could see.
Z_TOLERANCE = 1e-6


def _deadband(delta, tol=Z_TOLERANCE):
    """Return ``delta``, or exactly 0.0 when it is sub-tolerance noise."""
    return 0.0 if abs(delta) < tol else float(delta)


st.set_page_config(
    page_title="CanineTraitMap",
    page_icon="🐺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Light scientific polish on top of the default Streamlit theme.
st.markdown(
    """
    <style>
      .block-container {padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1400px;}
      h1, h2, h3 {letter-spacing: -0.01em;}
      div[data-testid="stMetricValue"] {font-size: 1.5rem;}
      .ctm-caption {color: #8A96A3; font-size: 0.86rem; line-height: 1.45;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached data layer
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def get_inputs():
    """Read the two CSVs once per session."""
    return load_gwas_weights(), load_genotypes()


@st.cache_data(show_spinner=False)
def get_scores(p_threshold):
    """Re-score the whole population whenever the p-value cutoff changes."""
    weights, dogs = get_inputs()
    return score_population(dogs, weights, p_threshold=p_threshold)


try:
    weights, dogs = get_inputs()
except FileNotFoundError as exc:
    st.error(f"Could not load input CSVs from `data/`: {exc}")
    st.stop()


# ---------------------------------------------------------------------------
# Sidebar — global model controls
# ---------------------------------------------------------------------------

st.sidebar.title("🐺 CanineTraitMap")
st.sidebar.caption("Multi-trait polygenic selection & multiplex edit pipeline")

st.sidebar.subheader("Scoring model")
p_threshold = st.sidebar.select_slider(
    "SNP significance cutoff (p <)",
    options=[5e-8, 1e-6, 1e-4, 1e-3, 0.01, 0.05, 0.1, 0.25, 1.0],
    value=0.05,
    format_func=lambda v: f"{v:g}",
    help="Handed to filter_snps(). Stricter cutoffs keep only the strongest "
         "associations; looser cutoffs admit noisier markers into the score.",
)

working_weight = st.sidebar.slider(
    "Selection emphasis — Working Drive",
    min_value=0.0,
    max_value=1.0,
    value=0.5,
    step=0.05,
    help="Weighted selection index I = w·z_working + (1−w)·z_longevity. "
         "0 = breed purely for durability, 1 = purely for drive.",
)
st.sidebar.caption(
    f"Longevity emphasis: **{1 - working_weight:.2f}** · Working emphasis: **{working_weight:.2f}**"
)

scored, context = get_scores(p_threshold)
scored = add_selection_index(scored, working_weight)

n_work = context["WORKING"]["n_snps"]
n_long = context["LONGEVITY"]["n_snps"]

st.sidebar.divider()
st.sidebar.metric("Dogs genotyped", len(scored))
st.sidebar.metric("SNPs in working score", n_work)
st.sidebar.metric("SNPs in longevity score", n_long)

if n_work == 0 or n_long == 0:
    st.warning(
        "No SNP survives the current significance cutoff for at least one trait, so that "
        "score is flat. Loosen the cutoff in the sidebar."
    )

st.sidebar.divider()
st.sidebar.caption(
    "Data: Darwin's Ark–formatted canine genotype & GWAS summary panel. "
    "Core math (`filter_snps`, `compute_pgs`, `rank_candidates`, "
    "`simulate_multiplex_edit`) hand-written in `src/pgs.py`."
)


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.title("Canine Multi-Trait Polygenic Selection & Multiplex Edit Explorer")
st.markdown(
    "<p class='ctm-caption'>Working dogs wash out because the alleles that raise "
    "<b>drive and trainability</b> frequently depress <b>longevity and orthopedic "
    "durability</b>. This dashboard scores both traits from the same genotype matrix, "
    "identifies the non-dominated breeding candidates, and simulates how multiplex "
    "genome edits move an individual through that trade-off space.</p>",
    unsafe_allow_html=True,
)

tab1, tab2 = st.tabs(
    ["📊  Manhattan Plot & Pareto Frontier Explorer", "🧬  In Silico Multiplex Edit Simulator"]
)


# ===========================================================================
# TAB 1 — GWAS & Multi-Trait Selection Explorer
# ===========================================================================

with tab1:
    st.subheader("GWAS significance landscape")

    manhattan_trait = st.radio(
        "Trait to display",
        options=list(TRAITS.keys()),
        format_func=lambda k: TRAITS[k]["label"],
        horizontal=True,
        key="manhattan_trait",
    )

    st.plotly_chart(
        manhattan_plot(weights, trait_key=manhattan_trait, p_threshold=p_threshold),
        width="stretch",
    )
    st.markdown(
        "<p class='ctm-caption'>Each point is one SNP. Height is −log₁₀(p): the taller the "
        "peak, the less likely the association is chance. Marker size scales with the "
        "absolute effect size |β|. Only SNPs above the dashed cutoff are multiplied into "
        "the polygenic score.</p>",
        unsafe_allow_html=True,
    )

    st.divider()
    st.subheader("2-trait Pareto frontier")

    left, right = st.columns([3, 2], gap="large")

    with left:
        st.plotly_chart(
            pareto_scatter(scored, selection_weight=working_weight),
            width="stretch",
        )

    with right:
        front = scored[scored["IS_PARETO"]]
        c1, c2 = st.columns(2)
        c1.metric("Pareto-optimal dogs", len(front))
        c2.metric("Dominated dogs", len(scored) - len(front))

        st.markdown("**Top candidates by weighted selection index**")
        table = scored[
            [
                "dog_id",
                "breed",
                TRAITS["WORKING"]["z_col"],
                TRAITS["LONGEVITY"]["z_col"],
                "SELECTION_INDEX",
                "IS_PARETO",
            ]
        ].head(12)
        st.dataframe(
            table.rename(
                columns={
                    "dog_id": "Dog",
                    "breed": "Breed",
                    TRAITS["WORKING"]["z_col"]: "z Working",
                    TRAITS["LONGEVITY"]["z_col"]: "z Longevity",
                    "SELECTION_INDEX": "Index",
                    "IS_PARETO": "Pareto",
                }
            ),
            hide_index=True,
            width="stretch",
            column_config={
                "z Working": st.column_config.NumberColumn(format="%+.2f"),
                "z Longevity": st.column_config.NumberColumn(format="%+.2f"),
                "Index": st.column_config.NumberColumn(format="%+.3f"),
            },
        )
        st.markdown(
            "<p class='ctm-caption'>A dog is <b>Pareto-optimal</b> when no other dog in the "
            "panel beats it on one trait without giving ground on the other. Move the "
            "emphasis slider to re-rank within that frontier — the frontier itself does "
            "not move, only which point on it you prefer.</p>",
            unsafe_allow_html=True,
        )

    with st.expander("Correlation between the two polygenic scores"):
        r = scored[TRAITS["WORKING"]["z_col"]].corr(scored[TRAITS["LONGEVITY"]["z_col"]])
        st.markdown(
            f"Pearson **r = {r:+.3f}** between the working and longevity polygenic scores "
            f"at p < {p_threshold:g}. A negative correlation is the genomic signature of "
            "antagonistic pleiotropy: loci such as *IGF1*, *HMGA2* and *LCORL* raise drive "
            "and body mass while shortening durable working life. That is precisely why a "
            "single-trait selection index produces washout."
        )


# ===========================================================================
# TAB 2 — In Silico Multiplex Edit Simulator
# ===========================================================================

with tab2:
    st.subheader("In Silico Multiplex Edit Simulator")
    st.info(
        f"**Scientific rigor disclaimer — {EDIT_DISCLAIMER}** "
        "Each module forces its target SNPs to homozygous donor dosage (2) and re-scores "
        "the dog against the original population mean and standard deviation. All cohort "
        "genotypes and effect sizes in this prototype are synthetically generated on the "
        "Darwin's Ark GCTA/PLINK schema.",
        icon="⚠️",
    )

    controls, readout = st.columns([2, 3], gap="large")

    with controls:
        dog_id = st.selectbox(
            "Select a dog from the panel",
            options=scored["dog_id"].tolist(),
            format_func=lambda d: f"{d} — {scored.loc[scored['dog_id'] == d, 'breed'].iloc[0]}",
        )

        dog_row = scored.loc[scored["dog_id"] == dog_id].iloc[0]

        st.markdown("**Toggle 1–3 hypothetical wild / revived canid allele edits**")
        selected = []
        for name, module in EDIT_MODULES.items():
            if st.checkbox(f"+ {name}", key=f"edit_{name}", help=module["rationale"]):
                selected.append(name)
            st.markdown(
                f"<p class='ctm-caption' style='margin:-0.6rem 0 0.6rem 1.8rem'>"
                f"<i>{module['genes']}</i></p>",
                unsafe_allow_html=True,
            )

        if len(selected) > 3:
            st.warning(
                "More than 3 simultaneous modules is beyond the 1–3 multiplex edit envelope "
                "this model is framed around — interpret the result with extra caution.",
                icon="🧪",
            )

    edit_dict = build_edit_dict(selected)

    with readout:
        st.markdown("**Baseline position**")
        b1, b2, b3 = st.columns(3)
        b1.metric("z Working", f"{dog_row[TRAITS['WORKING']['z_col']]:+.3f}")
        b2.metric("z Longevity", f"{dog_row[TRAITS['LONGEVITY']['z_col']]:+.3f}")
        b3.metric("On Pareto frontier", "Yes" if dog_row["IS_PARETO"] else "No")
        st.caption(
            f"Breed: **{dog_row['breed']}** · observed working score "
            f"**{dog_row['observed_working_score']}** · observed lifespan "
            f"**{dog_row['observed_lifespan_yrs']} yrs**"
        )

    if not edit_dict:
        st.markdown("---")
        st.plotly_chart(
            pareto_scatter(
                scored,
                highlight_dog=dog_id,
                title=f"Baseline position — {dog_id}",
            ),
            width="stretch",
        )
        st.caption(
            "Toggle at least one edit module on the left to simulate a multiplex edit and "
            "draw the vector shift."
        )
    else:
        # ------------------------------------------------------------------
        # Call the user's simulate_multiplex_edit() from src/pgs.py.
        # It copies the dog's genotype row, overwrites the target SNPs, recomputes
        # both raw polygenic scores, and re-standardizes them against the ORIGINAL
        # population mean/std so the before/after coordinates share one scale.
        # ------------------------------------------------------------------
        before, after = simulate_multiplex_edit(
            dog_row,
            edit_dict,
            context["WORKING"]["weights"],
            context["LONGEVITY"]["weights"],
            context["WORKING"]["mean"],
            context["WORKING"]["std"],
            context["LONGEVITY"]["mean"],
            context["LONGEVITY"]["std"],
        )

        # Snap floating-point drift to exactly zero before anything is displayed or
        # branched on (see Z_TOLERANCE). A trait whose scored SNPs were untouched can
        # still come back ~1e-17 off, which would otherwise render as "−0.000".
        d_work = _deadband(float(after[0]) - float(before[0]))
        d_long = _deadband(float(after[1]) - float(before[1]))

        # Rebuild the post-edit coordinates from the de-noised deltas so the metrics,
        # the verdict banner and the arrow label in the figure all tell one story.
        after_clean = (float(before[0]) + d_work, float(before[1]) + d_long)
        d_index = _deadband(working_weight * d_work + (1 - working_weight) * d_long)

        st.markdown("---")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("z Working (post-edit)", f"{after_clean[0]:+.3f}", f"{d_work:+.3f}")
        m2.metric("z Longevity (post-edit)", f"{after_clean[1]:+.3f}", f"{d_long:+.3f}")
        m3.metric("SNPs edited", len(edit_dict))
        m4.metric("Net index shift", f"{d_index:+.3f}")

        st.plotly_chart(
            edit_vector_figure(scored, dog_id, before, after_clean, modules=selected),
            width="stretch",
        )

        # Plain-English interpretation of the quadrant the vector points into.
        # Directions are compared against the deadband, not against 0.0, so "did not
        # move" is a real third state alongside "rose" and "fell".
        work_dir = 0 if d_work == 0.0 else (1 if d_work > 0 else -1)
        long_dir = 0 if d_long == 0.0 else (1 if d_long > 0 else -1)

        if work_dir == 0 and long_dir == 0:
            verdict = (
                "➖ **No measurable shift.** Neither polygenic score moved. The edited SNPs "
                "are not inside either trait's filtered weight set at the current p-cutoff, "
                "so they carry no β into the score — see the per-SNP audit below, or loosen "
                "the cutoff in the sidebar."
            )
        elif work_dir >= 0 and long_dir >= 0:
            if long_dir == 0:
                detail = "Drive rose with no measurable durability cost."
            elif work_dir == 0:
                detail = "Durability rose with no measurable cost to drive."
            else:
                detail = "Both traits rose."
            verdict = (
                f"✅ **Pareto-improving edit.** {detail} This dog strictly dominates its own "
                "baseline — the rare case where no compensatory edit is needed."
            )
        elif work_dir > 0 and long_dir < 0:
            verdict = (
                "⚠️ **Classic trade-off.** Drive went up while durability went down. This is "
                "the antagonistic-pleiotropy signature of the growth-axis loci; pair it with the "
                "**Orthopedic Protective Variant** module to buy the durability back."
            )
        elif work_dir < 0 and long_dir > 0:
            verdict = (
                "🛡️ **Protective edit.** Durability rose at some cost to drive — useful as the "
                "compensatory half of a multiplex design rather than on its own."
            )
        else:
            verdict = (
                "❌ **Dominated edit.** No trait gained and at least one fell relative to "
                "baseline in this donor background. Donor-background interaction matters: the "
                "same edit can help one dog and hurt another depending on what it already carries."
            )
        st.markdown(verdict)

        # Which edits actually reach the score at the current cutoff?
        coverage = describe_edit_coverage(edit_dict, context)
        with st.expander("Per-SNP edit audit — what actually changed, and what was filtered out"):
            rows = []
            for snp, dosage in edit_dict.items():
                snp_meta = weights.loc[weights["SNP"] == snp]
                rows.append(
                    {
                        "SNP": snp,
                        "Gene": snp_meta["GENE"].iloc[0] if len(snp_meta) else "—",
                        "Baseline dosage": dog_row.get(snp, "—"),
                        "Edited dosage": dosage,
                        "β working": snp_meta["BETA_WORKING"].iloc[0] if len(snp_meta) else None,
                        "β longevity": snp_meta["BETA_LONGEVITY"].iloc[0] if len(snp_meta) else None,
                        "In working score": snp in coverage["WORKING"]["included"],
                        "In longevity score": snp in coverage["LONGEVITY"]["included"],
                    }
                )
            st.dataframe(
                pd.DataFrame(rows),
                hide_index=True,
                width="stretch",
                column_config={
                    "β working": st.column_config.NumberColumn(format="%+.3f"),
                    "β longevity": st.column_config.NumberColumn(format="%+.3f"),
                },
            )

            for key in ("WORKING", "LONGEVITY"):
                excluded = coverage[key]["excluded"]
                if excluded:
                    st.caption(
                        f"**{coverage[key]['label']}:** {len(excluded)} edited SNP(s) "
                        f"({', '.join(excluded)}) do not clear p < {p_threshold:g} for this trait, "
                        "so editing them leaves this score unchanged. The significance cutoff "
                        "defines the scoring model — loosen it in the sidebar to let them count."
                    )

    st.divider()
    st.markdown(
        "<p class='ctm-caption'><b>Why this matters for revived-trait programs:</b> an edit's "
        "effect is read out against the donor background it lands in. The same "
        "musculoskeletal-density module that lifts one dog onto the frontier can push "
        "another off it, because the baseline dosage at the surrounding loci differs. "
        "Multiplex designs therefore have to be evaluated per-individual in 2-trait space, "
        "not as a single-trait effect size.</p>",
        unsafe_allow_html=True,
    )
