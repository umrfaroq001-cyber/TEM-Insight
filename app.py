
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

    st.header("Defocus and Astigmatism Correction")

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

        st.json(result)

    st.caption(
        "Uses existing CTF estimates. "
        "Live TEM-image fitting is not yet enabled."
    )



elif page == "Diffraction Analysis":

    from pathlib import Path

    st.header("Electron Diffraction Analysis")

    metadata = pd.read_csv(
        Path(__file__).with_name(
            "diffraction_metadata.csv"
        )
    )

    mode = st.radio(
        "Select input source",
        ["Built-in demonstration", "Upload pattern"]
    )

    pattern = None
    calibration = 0.0
    camera = 0

    if mode == "Built-in demonstration":

        calibration = 0.008
        lattice = 5.431

        yy, xx = np.indices((256, 256))
        center = 127.5

        pattern = np.full((256, 256), 0.05)

        reflections = [
            (0, 0, 5.0),
            (2, 2, 1.2), (-2, -2, 1.2),
            (2, -2, 0.7), (-2, 2, 0.7),
            (4, 0, 1.0), (-4, 0, 1.0),
            (0, 4, 0.65), (0, -4, 0.65),
            (4, 4, 0.6), (-4, 4, 0.6),
            (4, -4, 0.6), (-4, -4, 0.6)
        ]

        for h, k, amplitude in reflections:

            x = center + h/lattice/calibration
            y = center + k/lattice/calibration

            pattern += amplitude * np.exp(
                -((xx-x)**2 + (yy-y)**2)/8
            )

        st.info(
            "Synthetic silicon demonstration. "
            "Reference lattice parameter: 5.431 Å."
        )

    else:

        uploaded = st.file_uploader(
            "Upload diffraction pattern",
            type=["npz"]
        )

        if uploaded is not None:

            filename = Path(uploaded.name).name

            match = metadata[
                metadata["filename"] == filename
            ]

            if not match.empty:

                calibration = float(
                    match.iloc[0]["k_per_px_invA"]
                )

                camera = int(
                    match.iloc[0]["camera_length_mm"]
                )

                st.success(
                    "Calibration retrieved automatically."
                )

            else:

                st.warning(
                    "Unknown filename. Enter the "
                    "instrument calibration manually."
                )

            manual = st.checkbox(
                "Enter or override calibration",
                value=match.empty,
                key="override_" + filename
            )

            if manual or match.empty:

                calibration = st.number_input(
                    "Calibration (Å⁻¹/pixel)",
                    min_value=0.0,
                    value=calibration,
                    step=0.000001,
                    format="%.9f",
                    key="cal_" + filename
                )

                camera = st.number_input(
                    "Camera length (mm)",
                    min_value=0,
                    value=camera,
                    key="cam_" + filename
                )

            try:

                with np.load(
                    uploaded,
                    allow_pickle=False
                ) as data:

                    pattern = data["pattern"]

            except Exception as error:
                st.error(str(error))

    if pattern is not None:

        try:

            if calibration <= 0:
                raise ValueError(
                    "A positive calibration is required."
                )

            if (
                pattern.ndim != 2
                or not np.isfinite(pattern).all()
                or pattern.min() < 0
                or pattern.mean() <= 0
            ):
                raise ValueError("Invalid diffraction pattern")

            st.caption(
                f"Calibration: {calibration:.9f} Å⁻¹/pixel"
            )

            if camera > 0:
                st.caption(
                    f"Camera length: {camera} mm"
                )

            result = analyse_diffraction(
                pattern, calibration
            )

            if result["specimen"] == "au" and camera >= 1500:

                refined = refine_gold_lattice(
                    pattern, calibration
                )

                if (
                    np.isfinite(refined)
                    and abs(
                        refined / REFERENCE["au"] - 1
                    ) < 0.025
                ):
                    result["a_A"] = refined

            q, weights, coords = (
                extract_diffraction_features(
                    pattern, calibration
                )
            )

            fig, ax = plt.subplots(figsize=(6, 6))

            ax.imshow(
                np.log1p(pattern),
                cmap="gray"
            )

            ax.scatter(
                coords[:, 1],
                coords[:, 0],
                facecolors="none",
                edgecolors="red",
                s=60
            )

            ax.set_title("Detected diffraction features")
            ax.axis("off")

            st.pyplot(fig)
            plt.close(fig)

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Predicted material",
                result["specimen"].upper()
            )

            c2.metric(
                "Lattice parameter",
                f"{result['a_A']:.5f} Å"
            )

            c3.metric(
                "Match score",
                f"{result['match_score']:.4f}"
            )

            if result["requires_review"]:
                st.warning(
                    "Prediction requires further review."
                )
            else:
                st.success(
                    "Prediction passes internal quality checks."
                )

            result = {
                k: v.item()
                if isinstance(v, np.generic)
                else v
                for k, v in result.items()
            }

            result["calibration_invA_per_px"] = calibration

            st.json(result)

            st.download_button(
                "Download individual analysis",
                pd.DataFrame([result]).to_csv(index=False),
                "diffraction_analysis.csv",
                "text/csv"
            )

            st.caption(
                "Limited to Au, Si and STO. Match scores "
                "are not calibrated probabilities."
            )

        except Exception as error:
            st.error(str(error))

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
    from ai_science import render_ai_science
    render_ai_science()

elif page == "Advanced Lattice Analysis":
    from advanced_lattice_ui import render_advanced_lattice
    render_advanced_lattice()

elif page == "AI Visual Diagnostics":
    from visual_diagnostics import render_visual_diagnostics
    render_visual_diagnostics()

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
