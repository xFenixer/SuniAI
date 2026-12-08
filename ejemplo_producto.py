import sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.gfs_forecast import PapitaEnsembleForecaster


def main():
    print("SuniAI (Equipo PapitaSz) · Prueba de inferencia de downscaling")
    forecaster = PapitaEnsembleForecaster(models_dir=REPO_ROOT / "models")
    print(f"Dispositivo: {forecaster.device}")
    print(f"Pesos del ensamble: {forecaster.fam_weights}")
    print(f"Checkpoints cargados: {len(forecaster.models)}")

    rng = np.random.default_rng(42)
    n_samples = 4
    sample_x = np.zeros((n_samples, 3, 17, 13, 4), dtype=np.float32)
    sample_x[..., 0] = rng.uniform(50.0, 90.0, size=(n_samples, 3, 17, 13))
    sample_x[..., 1] = rng.uniform(270.0, 290.0, size=(n_samples, 3, 17, 13)) + 273.15
    sample_x[..., 2] = rng.uniform(-5.0, 5.0, size=(n_samples, 3, 17, 13))
    sample_x[..., 3] = rng.uniform(-5.0, 5.0, size=(n_samples, 3, 17, 13))
    sample_hours = np.array([0, 3, 6, 9], dtype=np.int64)

    pred = forecaster.predict_windows(sample_x, sample_hours)
    print(f"Salida generada: {pred.shape} | RH rango: [{pred[..., 0].min():.2f}, {pred[..., 0].max():.2f}]")


if __name__ == "__main__":
    main()
