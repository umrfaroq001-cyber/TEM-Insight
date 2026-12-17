from pathlib import Path

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ctf_analysis import correct_ctf
from visual_diagnostics import (
    render_shared_input,
    render_visual_diagnostics,
    json_safe,
)

APP_DIR = Path(__file__).parent

# Defocus range (nm) covered by the calibration set, e.g. (-150.0, -20.0).
# Set this from your calibration CSV. While it is None, no range check is done.
CAL_DEFOCUS_RANGE = None

# Provisional screening thresholds. They rest on one failed validation group
# and should be re-derived from the calibration set.
ASTIG_RATIO_WARN = 0.75
FIT_SCORE_MIN = 0.4


@st.cache_data
def load_csv(name):
    return pd.read_csv(APP_DIR / name)


def bootstrap_ci(values, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(n, len(values))).mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


st.set_page_config(
    page_title="TEM-Insight",
    page_icon="🔬",
    layout="wide"
)

st.sidebar.title("🔬 TEM-Insight")

st.sidebar.caption(
    "Bias-Corrected Physics-Informed TEM Analysis"
)

section = st.sidebar.radio(
    "Navigation",
    ["Automatic Analysis", "Advanced Tools", "Validation & Methodology", "AI Scientific Assistant"],
    index=0,
    key="teminsight_section_v2"
)
if section == "Automatic Analysis":
    page = "AI Visual Diagnostics"
elif section == "Advanced Tools":
    page = st.sidebar.radio(
        "Analysis tools",
        ["CTF Correction", "Diffraction Analysis", "Advanced Lattice Analysis", "Batch Predictions"],
        key="teminsight_tools_v2"
    )
elif section == "Validation & Methodology":
    page = st.sidebar.radio(
        "Research evidence",
        ["Validation", "Methodology", "Home"],
        format_func=lambda item: "Project Overview" if item == "Home" else item,
        key="teminsight_evidence_v2"
    )
else:
    page = "AI Scientific Assistant"

# Render the upload widget on every page so Streamlit never discards it
# merely because the user switches tools.
shared_input = render_shared_input()

if page == "Home":

    st.header("Automated Electron Microscopy Analysis")

    st.write(
        "Physics-informed analysis of TEM parameters "
        "and electron diffraction patterns."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("TEM cases", 60)
    c2.metric("Diffraction cases", 32)
    c3.metric("Total predictions", 92)

    st.info(
        "Median defocus bias correction tested on held-out "
        "simulated groups, and training-free crystallographic analysis."
    )

elif page == "CTF Correction":
    if shared_input is not None:
        render_visual_diagnostics(preferred_mode="ctf", shared_input=shared_input)
    else:
        st.header("Defocus and Astigmatism Correction")
        st.caption("Upload once in the sidebar for automatic TEM diagnostics, or supply existing fit values below.")

    with st.expander("Manual correction for existing TEM-view fit parameters", expanded=shared_input is None):
        st.caption("Supply parameters from your original calibrated CTF estimator, not exploratory estimates.")

        # A form plus session_state keeps the result on screen after the
        # download button triggers a rerun.
        with st.form("ctf_manual_form"):
            defocus_in = st.number_input(
                "Estimated defocus (nm)", value=-80.0
            )

            ast_in = st.number_input(
                "Estimated astigmatism (nm)", value=20.0, min_value=0.0
            )

            angle_in = st.number_input(
                "Estimated orientation (degrees)", value=45.0
            )

            submitted = st.form_submit_button("Correct parameters")

        if submitted:
            st.session_state["ctf_manual_result"] = json_safe(
                correct_ctf(defocus_in, ast_in, angle_in)
            )
            st.session_state["ctf_manual_input"] = (defocus_in, ast_in)

        if "ctf_manual_result" in st.session_state:
            result = st.session_state["ctf_manual_result"]
            used_defocus, used_ast = st.session_state["ctf_manual_input"]

            if CAL_DEFOCUS_RANGE is not None:
                lo, hi = CAL_DEFOCUS_RANGE
                if not (lo <= used_defocus <= hi):
                    st.warning(
                        f"Defocus {used_defocus:.1f} nm is outside the calibrated "
                        f"range ({lo:.0f} to {hi:.0f} nm). The correction is not "
                        "validated here."
                    )

            if used_ast > ASTIG_RATIO_WARN * abs(used_defocus):
                st.warning(
                    "Astigmatism is comparable to the defocus. The original fit "
                    "failed in this regime during validation, so treat this "
                    "result as unreliable."
                )

            c1, c2, c3 = st.columns(3)
            c1.metric("Corrected defocus", f"{float(result['defocus_nm']):.1f} nm")
            c2.metric("Astigmatism", f"{float(result['astigmatism_nm']):.1f} nm")
            c3.metric("Astigmatism axis", f"{float(result['astigmatism_deg']):.1f}°")
            st.caption("Correction from supplied fit parameters; not an independent image fit.")
            st.download_button(
                "Download corrected parameters",
                pd.DataFrame([result]).to_csv(index=False),
                "ctf_correction.csv",
                "text/csv"
            )
            with st.expander("Technical output"):
                st.json(result, expanded=False)

        st.caption("Only use this correction with supplied parameters from the original calibrated estimator. It is not a correction for the exploratory CTF fit above.")

elif page == "Diffraction Analysis":
    render_visual_diagnostics(preferred_mode="diffraction", shared_input=shared_input)

elif page == "Batch Predictions":

    st.header("Hackathon Predictions")

    predictions = load_csv("predictions.csv")

    st.dataframe(predictions)

    st.download_button(
        "Download predictions.csv",
        predictions.to_csv(index=False),
        "predictions.csv",
        "text/csv"
    )

elif page == "Validation":

    st.header("Held-out Simulation Validation")

    val = load_csv("independent_validation.csv")

    # ---- Group-level view: one group = one independent test case ----
    groups = val.groupby("group").agg(
        true_defocus_nm=("true_defocus_nm", "first"),
        true_astigmatism_nm=("true_astigmatism_nm", "first"),
        fit_score=("score", "mean"),
        baseline_AE=("defocus_AE", "mean"),
        corrected_AE=("corrected_AE", "mean"),
        baseline_score=("benchmark_score", "mean"),
        corrected_score=("corrected_score", "mean"),
    )
    groups["flag"] = np.where(
        groups["fit_score"] < FIT_SCORE_MIN, "fit failure", ""
    )

    n_groups = len(groups)
    n_improved = int((groups["corrected_AE"] < groups["baseline_AE"]).sum())
    failed = groups.index[groups["flag"] != ""].tolist()
    median_before = groups["baseline_AE"].median()
    median_after = groups["corrected_AE"].median()
    ci_lo, ci_hi = bootstrap_ci(
        (groups["baseline_AE"] - groups["corrected_AE"]).values
    )

    g1, g2, g3, g4 = st.columns(4)
    g1.metric("Independent groups", n_groups)
    g2.metric(
        "Median group error (nm)",
        f"{median_after:.2f}",
        f"{median_after - median_before:+.2f}",
        delta_color="inverse"
    )
    g3.metric("Groups improved", f"{n_improved} / {n_groups}")
    g4.metric("Fit failures", len(failed))

    st.caption(
        f"Mean error reduction: {ci_lo:.2f} to {ci_hi:.2f} nm "
        "(95% bootstrap interval over groups). Each group contributes "
        "four dose rows with nearly identical estimates, so the number "
        "of independent tests is the number of groups."
    )

    if failed:
        st.warning(
            f"Group(s) {failed} have a low fit score and large errors. "
            "The bias correction does not repair failed fits, and these "
            "groups dominate the mean error below."
        )

    st.dataframe(groups.round(3))

    # ---- Image-level summary (original view) ----
    st.subheader("Image-level summary")

    baseline_mae = val["defocus_AE"].mean()
    corrected_mae = val["corrected_AE"].mean()

    baseline_score = val["benchmark_score"].mean()
    corrected_score = val["corrected_score"].mean()

    reduction = 100 * (
        1 - corrected_mae / baseline_mae
    )

    improvement = corrected_score - baseline_score

    c1, c2 = st.columns(2)

    c1.metric(
        "Defocus MAE reduction",
        f"{reduction:.1f}%"
    )

    c2.metric(
        "Benchmark score change",
        f"{improvement:+.2f} points"
    )

    comparison = pd.DataFrame({
        "Baseline": [
            baseline_mae,
            baseline_score
        ],
        "Corrected": [
            corrected_mae,
            corrected_score
        ]
    }, index=[
        "Defocus MAE (nm)",
        "Benchmark score"
    ])

    st.dataframe(comparison.round(4))

    fig, axes = plt.subplots(
        1, 2, figsize=(11, 4)
    )

    labels = ["Baseline", "Corrected"]

    for i, ax in enumerate(axes):

        bars = ax.bar(
            labels,
            comparison.iloc[i].values,
            color=["steelblue", "seagreen"]
        )

        ax.bar_label(bars, fmt="%.3f")
        ax.set_title(comparison.index[i])
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)

    axes[0].set_ylim(
        0, max(baseline_mae, corrected_mae) * 1.2
    )

    axes[1].set_ylim(0, 110)

    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Scientific interpretation")

    st.write(
        f"Median bias correction reduced the defocus error in {n_improved} "
        f"of {n_groups} held-out simulated groups ({len(val)} images)."
    )

    st.info(
        "These are held-out results from the same simulator used for "
        "calibration, not official hackathon ground-truth scores and "
        "not a test on experimental data."
    )

    st.download_button(
        "Download validation results",
        val.to_csv(index=False),
        "independent_validation.csv",
        "text/csv"
    )

elif page == "AI Scientific Assistant":
    if shared_input is not None:
        render_visual_diagnostics(preferred_mode="ai", shared_input=shared_input)
    else:
        from ai_science import render_ai_science
        render_ai_science()

elif page == "Advanced Lattice Analysis":
    render_visual_diagnostics(preferred_mode="lattice", shared_input=shared_input)

elif page == "AI Visual Diagnostics":
    render_visual_diagnostics(shared_input=shared_input)

elif page == "Methodology":

    st.header("Research Methodology")

    st.subheader("Research gap")

    st.write(
        "Systematic defocus bias, occasional CTF fitting "
        "failures, and reliable crystallographic analysis "
        "without large training datasets."
    )

    st.subheader("Part A: Bias correction")

    st.latex(
        r"f_{corrected}=f_{estimated}-\hat{b}"
    )

    st.latex(
        r"\hat{b}=-0.97\,nm"
    )

    st.write(
        "The correction was estimated using 64 calibration "
        "images (16 groups) and evaluated on 32 held-out "
        "images (8 groups)."
    )

    st.subheader("Part B: Diffraction analysis")

    st.latex(
        r"q_{hkl}=\frac{\sqrt{h^2+k^2+l^2}}{a}"
    )

    st.write(
        "Calibration-aware peak detection, subpixel "
        "localization, reflection matching, and robust "
        "multi-peak lattice estimation."
    )

    st.subheader("Scientific limitations")

    st.write(
        "Gaussian adaptive refitting did not outperform "
        "bias correction alone. Official challenge accuracy "
        "is unknown. The raw-image CTF fit in the diagnostics "
        "view is exploratory and has not been validated; the "
        "bias correction applies only to the original calibrated "
        "estimator. One held-out group with astigmatism larger "
        "than its defocus was fitted incorrectly, and the bias "
        "correction does not repair such failures. Diffraction "
        "accuracy has not yet been validated against ground truth."
    )

    st.subheader("Research references")

    st.markdown("""
- [FASTDEF — Vargas et al. (2013)](https://pubmed.ncbi.nlm.nih.gov/23261401/)
- [CTER — Penczek et al. (2014)](https://pubmed.ncbi.nlm.nih.gov/24562077/)
- [ACE — Mallick et al. (2005)](https://pubmed.ncbi.nlm.nih.gov/15935913/)
- [TEM-view Hackathon 2026](https://github.com/Advanced-EM/TEM-view-hackathon-2026)
    """)
