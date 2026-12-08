from pathlib import Path
import sys
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.gfs_forecast import PapitaEnsembleForecaster

MODELS_DIR = REPO_ROOT / "models"


def main():
    forecaster = PapitaEnsembleForecaster(MODELS_DIR)
    rng = np.random.default_rng(42)
    sample_w = rng.normal(size=(4, 3, 17, 13, 4)).astype(np.float32)
    sample_t = np.array(["2026-07-15T00:00", "2026-07-15T06:00", "2026-07-15T12:00", "2026-07-15T18:00"])
    preds = forecaster.predict(sample_w, sample_t, batch_size=4)
    print("Predicciones generadas:", preds.shape)
    print("Rango RH (%):", float(preds[..., 0].min()), "a", float(preds[..., 0].max()))
    print("Rango T:", float(preds[..., 1].min()), "a", float(preds[..., 1].max()))


if __name__ == "__main__":
    main()
