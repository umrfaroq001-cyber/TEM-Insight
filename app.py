
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from diffraction import (
    analyse_diffraction,
    extract_diffraction_features,
    refine_gold_lattice,
    REFERENCE
)

from ctf_analysis import correct_ctf
from visual_diagnostics import render_shared_input, render_visual_diagnostics

st.set_page_config(
    page_title="TEM-Insight",
    page_icon="🔬",
    layout="wide"
)

st.sidebar.title("🔬 TEM-Insight")

st.sidebar.caption(
    "Dose-Adaptive and Bias-Corrected "
    "Physics-Informed TEM Analysis"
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
        "Validated median defocus bias correction "
        "and training-free crystallographic analysis."
    )

elif page == "CTF Correction":
    if shared_input is not None:
        render_visual_diagnostics(preferred_mode="ctf",shared_input=shared_input)
    else:
        st.header("Defocus and Astigmatism Correction")
        st.caption("Upload once in the sidebar for automatic TEM diagnostics, or supply existing fit values below.")
    with st.expander("Manual correction for existing TEM-view fit parameters",expanded=shared_input is None):
        st.caption("Supply parameters from your original calibrated CTF estimator, not exploratory estimates.")
        df = st.number_input(
            "Estimated defocus (nm)", value=-80.0
        )

        ast = st.number_input(
            "Estimated astigmatism (nm)", value=20.0
        )

        angle = st.number_input(
            "Estimated orientation (degrees)", value=45.0
        )

        if st.button("Correct parameters"):

            result = correct_ctf(df, ast, angle)

            from visual_diagnostics import json_safe

            result = json_safe(result)
            c1, c2, c3 = st.columns(3)
            c1.metric("Corrected defocus", f"{float(result['defocus_nm']):.2f} nm")
            c2.metric("Astigmatism", f"{float(result['astigmatism_nm']):.2f} nm")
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
    render_visual_diagnostics(preferred_mode="diffraction",shared_input=shared_input)

elif page == "Batch Predictions":

    st.header("Hackathon Predictions")

    df = pd.read_csv("predictions.csv")

    st.dataframe(df)

    st.download_button(
        "Download predictions.csv",
        df.to_csv(index=False),
        "predictions.csv",
        "text/csv"
    )


elif page == "Validation":

    from pathlib import Path

    st.header("Independent Simulation Validation")

    val = pd.read_csv(
        Path(__file__).with_name(
            "independent_validation.csv"
        )
    )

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
        f"{reduction:.2f}%"
    )

    c2.metric(
        "Benchmark improvement",
        f"+{improvement:.2f} points"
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
        0, max(baseline_mae, corrected_mae)*1.2
    )

    axes[1].set_ylim(0, 110)

    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Scientific interpretation")

    st.write(
        "Median bias correction improves defocus "
        "estimation on 32 held-out simulated images."
    )

    st.info(
        "These are independent simulation results, "
        "not official hackathon ground-truth scores."
    )

    st.download_button(
        "Download validation results",
        val.to_csv(index=False),
        "independent_validation.csv",
        "text/csv"
    )


elif page == "AI Scientific Assistant":
    if shared_input is not None:
        render_visual_diagnostics(preferred_mode="ai",shared_input=shared_input)
    else:
        from ai_science import render_ai_science
        render_ai_science()

elif page == "Advanced Lattice Analysis":
    render_visual_diagnostics(preferred_mode="lattice",shared_input=shared_input)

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
        r"\hat{b}=-0.9678228692\,nm"
    )

    st.write(
        "The correction was estimated using 64 calibration "
        "images and evaluated on 32 held-out images."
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
        "is unknown. Live raw-image CTF fitting is not enabled."
    )

    st.subheader("Research references")

    st.markdown("""
- [FASTDEF — Vargas et al. (2013)](https://pubmed.ncbi.nlm.nih.gov/23261401/)
- [CTER — Penczek et al. (2014)](https://pubmed.ncbi.nlm.nih.gov/24562077/)
- [ACE — Mallick et al. (2005)](https://pubmed.ncbi.nlm.nih.gov/15935913/)
- [TEM-view Hackathon 2026](https://github.com/Advanced-EM/TEM-view-hackathon-2026)
    """)
