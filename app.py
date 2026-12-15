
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

st.title("🔬 TEM-Insight")

st.caption(
    "Dose-Adaptive and Bias-Corrected "
    "Physics-Informed TEM Analysis"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "CTF Correction",
        "Diffraction Analysis",
        "Batch Predictions",
        "Validation"
    ]
)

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

    st.header("Electron Diffraction Analysis")

    uploaded = st.file_uploader(
        "Upload diffraction pattern",
        type=["npz"]
    )

    calibration = st.number_input(
        "Reciprocal-space calibration (Å⁻¹/pixel)",
        min_value=0.000001,
        value=0.005,
        format="%.6f"
    )

    camera = st.number_input(
        "Camera length (mm)",
        min_value=1,
        value=1000
    )

    if uploaded is not None:

        try:

            with np.load(
                uploaded, allow_pickle=False
            ) as data:
                pattern = data["pattern"]

            if (
                pattern.ndim != 2
                or not np.isfinite(pattern).all()
                or pattern.min() < 0
                or pattern.mean() <= 0
            ):
                raise ValueError("Invalid pattern")

            result = analyse_diffraction(
                pattern, calibration
            )

            if (
                result["specimen"] == "au"
                and camera >= 1500
            ):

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
                edgecolors="red"
            )

            ax.axis("off")

            st.pyplot(fig)
            plt.close(fig)

            c1, c2 = st.columns(2)

            c1.metric(
                "Predicted material",
                result["specimen"].upper()
            )

            c2.metric(
                "Lattice parameter",
                f"{result['a_A']:.5f} Å"
            )

            st.json(result)

            st.caption(
                "Predictions are limited to Au, Si and STO. "
                "Match scores are not calibrated probabilities."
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

    st.header("Independent Simulation Validation")

    val = pd.read_csv(
        "independent_validation.csv"
    )

    comparison = pd.DataFrame({
        "Baseline": [
            val["defocus_AE"].mean(),
            val["benchmark_score"].mean()
        ],
        "Corrected": [
            val["corrected_AE"].mean(),
            val["corrected_score"].mean()
        ]
    }, index=[
        "Defocus MAE (nm)",
        "Benchmark score"
    ])

    st.dataframe(comparison)

    st.bar_chart(comparison.iloc[[0]])
    st.bar_chart(comparison.iloc[[1]])

    st.caption(
        "Held-out simulation results, not official "
        "hackathon ground-truth scores."
    )
