
import numpy as np
import json
from pathlib import Path

MODEL = json.loads(
    Path(__file__).with_name(
        "bias_model.json"
    ).read_text()
)

def correct_ctf(defocus, astigmatism, angle):

    corrected = (
        defocus - MODEL["defocus_bias_nm"]
    )

    return {
        "defocus_nm": float(
            np.clip(corrected, -150, -20)
        ),
        "astigmatism_nm": float(
            np.clip(astigmatism, 0, 40)
        ),
        "astigmatism_deg": float(angle % 180)
    }
