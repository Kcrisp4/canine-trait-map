"""
preprocess.py — Data ingestion & scoring layer for CanineTraitMap.

This module is the "plumbing" around the user-owned math in ``src/pgs.py``.
It never re-implements the genetics: it loads clean DataFrames, then calls
``filter_snps``, ``compute_pgs`` and ``rank_candidates`` to produce a single
scored population table that the Streamlit app and the plotting layer consume.

Biology recap
-------------
Each dog carries an *allele dosage* of 0, 1 or 2 at every SNP (how many copies
of the effect allele A1 it inherited). A polygenic score is the dot product of
that dosage vector with the GWAS effect sizes (beta), i.e. PGS_i = sum_j beta_j * G_ij.
We score two traits that pull against each other in real working-dog breeding:

* WORKING  — drive / trainability / biddability
* LONGEVITY — lifespan & orthopedic durability
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.pgs import compute_pgs, filter_snps, rank_candidates

# ---------------------------------------------------------------------------
# Paths & schema constants
# ---------------------------------------------------------------------------

# Resolve data/ relative to this file so the app works from any working directory
# (important for Hugging Face Spaces, which launches from an arbitrary cwd).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

GWAS_CSV = DATA_DIR / "gwas_weights.csv"
GENOTYPES_CSV = DATA_DIR / "dog_genotypes.csv"

# Non-genotype columns in dog_genotypes.csv — everything else is a SNP dosage column.
METADATA_COLS = [
    "dog_id",
    "breed",
    "observed_working_score",
    "observed_lifespan_yrs",
]

# Trait configuration: (display name, beta column, p-value column)
TRAITS = {
    "WORKING": {
        "label": "Working Drive / Trainability",
        "beta_col": "BETA_WORKING",
        "p_col": "P_WORKING",
        "z_col": "Z_WORKING",
        "raw_col": "RAW_WORKING",
    },
    "LONGEVITY": {
        "label": "Longevity / Orthopedic Durability",
        "beta_col": "BETA_LONGEVITY",
        "p_col": "P_LONGEVITY",
        "z_col": "Z_LONGEVITY",
        "raw_col": "RAW_LONGEVITY",
    },
}


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------


def load_gwas_weights(path=GWAS_CSV):
    """Load GWAS summary statistics and add Manhattan-plot helper columns.

    Returns a DataFrame with one row per SNP, carrying both traits' effect
    sizes (beta) and p-values, plus -log10(p) columns used as the y-axis of
    the Manhattan plot (small p-value -> tall peak).
    """
    weights = pd.read_csv(path)

    # Guarantee numeric dtypes; a stray string in a beta column would silently
    # break the matrix multiply inside compute_pgs.
    numeric_cols = ["CHR", "BP", "FREQ"]
    for trait in TRAITS.values():
        numeric_cols += [trait["beta_col"], trait["p_col"]]
    for col in numeric_cols:
        weights[col] = pd.to_numeric(weights[col], errors="coerce")

    weights = weights.dropna(subset=["SNP", "CHR"]).reset_index(drop=True)

    # -log10(p): the standard GWAS significance axis. Clip at a tiny floor so a
    # p-value of exactly 0 does not become infinity and blow up the y-axis.
    for trait in TRAITS.values():
        p = weights[trait["p_col"]].clip(lower=1e-300)
        weights[f"NEGLOG10_{trait['p_col']}"] = -np.log10(p)

    weights["CHR"] = weights["CHR"].astype(int)
    return weights.sort_values(["CHR", "BP"]).reset_index(drop=True)


def load_genotypes(path=GENOTYPES_CSV):
    """Load the per-dog genotype matrix (dosages 0/1/2) plus phenotype metadata."""
    dogs = pd.read_csv(path)

    # Coerce every genotype column to numeric. Darwin's Ark style exports
    # sometimes use "NA" for a failed assay; we impute those to 0 copies so the
    # dot product stays defined rather than returning NaN for the whole dog.
    for col in snp_columns(dogs):
        dogs[col] = pd.to_numeric(dogs[col], errors="coerce").fillna(0)

    return dogs


def snp_columns(dogs_df):
    """Return the genotype (SNP dosage) column names of the dog table."""
    return [c for c in dogs_df.columns if c not in METADATA_COLS]


def align_weights_to_genotypes(weights, dogs_df):
    """Keep only SNPs that were actually genotyped in the dog panel.

    compute_pgs indexes ``dogs_df[filtered_weights["SNP"]]``, so any SNP present
    in the GWAS file but missing from the genotype matrix would raise a KeyError.
    """
    available = set(snp_columns(dogs_df))
    return weights[weights["SNP"].isin(available)].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Scoring pipeline (wraps the user-owned functions in src/pgs.py)
# ---------------------------------------------------------------------------


def score_population(dogs_df, weights, p_threshold=0.05):
    """Filter SNPs, compute both polygenic scores, z-score them, flag the Pareto front.

    Parameters
    ----------
    dogs_df : DataFrame
        Genotype matrix from :func:`load_genotypes`.
    weights : DataFrame
        GWAS table from :func:`load_gwas_weights`.
    p_threshold : float
        Significance cutoff handed to ``filter_snps``. Loosening it adds noisier
        SNPs to the score; tightening it keeps only the strongest associations.

    Returns
    -------
    (scored, context) : tuple
        ``scored`` is a copy of ``dogs_df`` with RAW_/Z_ score columns and an
        ``IS_PARETO`` boolean. ``context`` carries the filtered weight tables and
        the population mean/std for each trait — exactly the arguments that the
        user's ``simulate_multiplex_edit`` needs to re-standardize an edited dog
        against the *original* population baseline.
    """
    scored = dogs_df.copy()
    context = {"p_threshold": p_threshold}

    for key, trait in TRAITS.items():
        # 1. Drop statistically noisy markers (user's filter_snps).
        filtered = filter_snps(weights, trait["p_col"], threshold=p_threshold)
        filtered = align_weights_to_genotypes(filtered, dogs_df)

        if filtered.empty:
            # No SNP survived the cutoff: emit a flat score rather than crashing,
            # and let the UI warn the user to loosen the threshold.
            scored[trait["raw_col"]] = 0.0
            scored[trait["z_col"]] = 0.0
            context[key] = {"weights": filtered, "mean": 0.0, "std": 1.0, "n_snps": 0}
            continue

        # 2. PGS = dosage matrix @ beta vector, then z-score (user's compute_pgs).
        raw, z = compute_pgs(scored, filtered, trait["beta_col"])
        scored[trait["raw_col"]] = raw
        scored[trait["z_col"]] = z

        # Cache the *same* mean/std compute_pgs used internally so an edited dog
        # is standardized on the identical scale as the baseline population.
        context[key] = {
            "weights": filtered,
            "mean": float(raw.mean()),
            "std": float(raw.std()),
            "n_snps": int(len(filtered)),
        }

    # 3. Flag the non-dominated dogs — the 2-trait Pareto frontier (user's rank_candidates).
    scored = rank_candidates(
        scored,
        z_longevity=TRAITS["LONGEVITY"]["z_col"],
        z_working=TRAITS["WORKING"]["z_col"],
    )

    return scored, context


def add_selection_index(scored, working_weight=0.5):
    """Collapse the two traits into one breeder-style weighted selection index.

    ``working_weight`` is the share of emphasis placed on drive/trainability;
    the remainder goes to longevity. This is the classic selection index of
    quantitative genetics: I = w*z_A + (1-w)*z_B.
    """
    w = float(np.clip(working_weight, 0.0, 1.0))
    out = scored.copy()
    out["SELECTION_INDEX"] = (
        w * out[TRAITS["WORKING"]["z_col"]] + (1.0 - w) * out[TRAITS["LONGEVITY"]["z_col"]]
    )
    return out.sort_values("SELECTION_INDEX", ascending=False)


# ---------------------------------------------------------------------------
# In silico multiplex edit modules (Tab 2)
# ---------------------------------------------------------------------------
#
# MANDATORY FRAMING: these are *illustrative effect-size (beta) perturbations
# modeled on multiplex genome editing paradigms* — NOT raw ancient-DNA
# alignments. Each module forces the listed SNPs to homozygous donor dosage (2),
# which is how a successful multiplex edit of both chromosomes would read out in
# a genotype table.

EDIT_MODULES = {
    "Dire Wolf Musculoskeletal Density": {
        "edits": {
            "BICF2P1500412": 2,  # IGF1   — body size / mass
            "BICF2P1000831": 2,  # HMGA2  — skeletal growth
            "BICF2P0309182": 2,  # LCORL  — limb & body length
        },
        "genes": "IGF1, HMGA2, LCORL",
        "rationale": (
            "Growth-axis loci that scale mass and bone size. Strongly positive for "
            "working drive, but the same alleles carry a documented longevity and "
            "orthopedic penalty — the core antagonistic-pleiotropy trade-off."
        ),
    },
    "Wolf Olfactory Acuity Module": {
        "edits": {
            "BICF2P2102945": 2,  # OR52A1 — olfactory receptor cluster
            "BICF2P1403901": 2,  # FOXP2  — vocal / sensorimotor learning
        },
        "genes": "OR52A1, FOXP2",
        "rationale": (
            "Sensory-detection loci. Raises scent-work performance with a near-neutral "
            "longevity effect, i.e. a largely Pareto-improving edit."
        ),
    },
    "Orthopedic Protective Variant": {
        "edits": {
            "BICF2P0902614": 2,  # COL1A1 — type I collagen
            "BICF2P1105421": 2,  # FBN2   — fibrillin / connective tissue
            "BICF2P1903310": 2,  # CHST3  — cartilage sulfation
        },
        "genes": "COL1A1, FBN2, CHST3",
        "rationale": (
            "Connective-tissue and cartilage loci used as a compensatory edit: it buys "
            "back the durability lost to the musculoskeletal density module."
        ),
    },
    "Dopaminergic Drive Module": {
        "edits": {
            "BICF2P1804612": 2,  # DRD4 — dopamine receptor, novelty seeking
            "BICF2P1804629": 2,  # TH   — tyrosine hydroxylase, catecholamine synthesis
            "BICF2P2001498": 2,  # OXTR — oxytocin receptor, handler bonding
        },
        "genes": "DRD4, TH, OXTR",
        "rationale": (
            "Behavioural drive and handler-bonding loci. Lifts working score with only a "
            "mild longevity cost."
        ),
    },
}

EDIT_DISCLAIMER = (
    "Illustrative effect-size (β) perturbations modeled on multiplex genome editing "
    "paradigms (not raw ancient DNA alignments)."
)


def build_edit_dict(selected_modules):
    """Merge the SNP->dosage maps of every selected module into one edit_dict.

    This is the dictionary handed straight to the user's ``simulate_multiplex_edit``.
    Later modules win on overlapping SNPs (all modules here target dosage 2, so
    overlaps are idempotent in practice).
    """
    edit_dict = {}
    for name in selected_modules:
        edit_dict.update(EDIT_MODULES[name]["edits"])
    return edit_dict


def describe_edit_coverage(edit_dict, context):
    """Report which edited SNPs actually reach each trait's score.

    An edit only moves a trait if its SNP survived that trait's p-value filter.
    Surfacing this prevents the confusing "I toggled an edit and nothing moved"
    case, and teaches that the significance cutoff defines the scoring model.
    """
    coverage = {}
    for key, trait in TRAITS.items():
        trait_ctx = context.get(key, {})
        scored_snps = set(trait_ctx.get("weights", pd.DataFrame({"SNP": []}))["SNP"])
        included = [s for s in edit_dict if s in scored_snps]
        excluded = [s for s in edit_dict if s not in scored_snps]
        coverage[key] = {
            "label": trait["label"],
            "included": included,
            "excluded": excluded,
        }
    return coverage


def load_all(p_threshold=0.05):
    """Convenience entry point: load both CSVs and score the population."""
    weights = load_gwas_weights()
    dogs = load_genotypes()
    scored, context = score_population(dogs, weights, p_threshold=p_threshold)
    return weights, dogs, scored, context
