import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.gfs_forecast import PapitaEnsembleForecaster


def clasificar_alerta(tmin_val):
    if tmin_val < -3.0:
        return "HELADA SEVERA (< -3.0 °C)"
    if tmin_val < 0.0:
        return "HELADA (< 0.0 °C)"
    if tmin_val <= 2.0:
        return "ALERTA PREVENTIVA (0.0 a 2.0 °C)"
    return "SIN RIESGO INMEDIATO (> 2.0 °C)"


def alerta_heladas(Y, umbral_c=0.0):
    t_c = Y[..., 1] - 273.15
    idx_min = t_c.argmin(axis=0)
    tmin = t_c.min(axis=0)
    helada = tmin < umbral_c

    filas, cols = np.indices(tmin.shape)
    rh_en_min = Y[idx_min, filas, cols, 0]
    u_en_min = Y[idx_min, filas, cols, 2]
    v_en_min = Y[idx_min, filas, cols, 3]
    viento_en_min = np.hypot(u_en_min, v_en_min)
    return tmin, idx_min, helada, rh_en_min, viento_en_min


def guardar_mapa(tmin, helada, dem, wlat, wlon, punto_critico, titulo, ruta):
    ext = [float(wlon.min()), float(wlon.max()), float(wlat.min()), float(wlat.max())]
    lat_p, lon_p = punto_critico

    fig, ax = plt.subplots(1, 2, figsize=(10, 8), constrained_layout=True)

    im = ax[0].imshow(tmin, origin="lower", extent=ext, cmap="coolwarm")
    ax[0].contour(wlon, wlat, tmin, levels=[0.0], colors=["#1d4ed8"], linewidths=1.2)
    ax[0].scatter([lon_p], [lat_p], c="black", marker="x", s=70, linewidths=2, label="Mínima T")
    ax[0].set_title("Temperatura mínima (°C)")
    ax[0].legend(loc="upper right")
    fig.colorbar(im, ax=ax[0], shrink=0.7)

    ax[1].imshow(dem, origin="lower", extent=ext, cmap="gray")
    ax[1].contourf(
        wlon,
        wlat,
        helada.astype(float),
        levels=[0.5, 1.5],
        colors=["#4aa3ff"],
        alpha=0.6,
    )
    ax[1].scatter([lon_p], [lat_p], c="yellow", edgecolor="black", s=60, zorder=5, label="Punto crítico")
    ax[1].set_title("Relieve (m) y zonas con helada (< 0 °C)")
    ax[1].legend(loc="upper right")

    for a in ax:
        a.set_xlabel("Longitud")
        a.set_ylabel("Latitud")

    fig.suptitle(titulo)
    fig.savefig(ruta, dpi=130)
    plt.close(fig)


def main():
    print("SuniAI (Equipo PapitaSz) · Prueba de inferencia y alerta de heladas")
    models_dir = REPO_ROOT / "models"
    forecaster = PapitaEnsembleForecaster(models_dir=models_dir)
    print(f"Dispositivo: {forecaster.device}")
    print(f"Pesos del ensamble: {forecaster.fam_weights}")
    print(f"Checkpoints cargados: {len(forecaster.models)}")

    art = np.load(models_dir / "artefactos.npz", allow_pickle=True)
    dem = art["dem"].astype(np.float32)
    wlat = art["wrf_lats"]
    wlon = art["wrf_lons"]
    art.close()

    rng = np.random.default_rng(42)
    n_samples = 4
    sample_x = np.zeros((n_samples, 3, 17, 13, 4), dtype=np.float32)
    sample_x[..., 0] = rng.uniform(50.0, 90.0, size=(n_samples, 3, 17, 13))
    sample_x[..., 1] = rng.uniform(268.0, 285.0, size=(n_samples, 3, 17, 13))
    sample_x[..., 2] = rng.uniform(-5.0, 5.0, size=(n_samples, 3, 17, 13))
    sample_x[..., 3] = rng.uniform(-5.0, 5.0, size=(n_samples, 3, 17, 13))
    sample_hours = np.array([0, 3, 6, 9], dtype=np.int64)

    pred = forecaster.predict_windows(sample_x, sample_hours)
    print(f"Salida generada: {pred.shape} | RH rango: [{pred[..., 0].min():.2f}, {pred[..., 0].max():.2f}]")

    tmin, idx_min, helada, rh_min, viento_min = alerta_heladas(pred)
    i, j = np.unravel_index(tmin.argmin(), tmin.shape)
    lat_p = float(wlat[i])
    lon_p = float(wlon[j])
    alt_p = float(dem[i, j])
    t_p = float(tmin[i, j])
    rh_p = float(rh_min[i, j])
    v_p = float(viento_min[i, j])
    nivel_alerta = clasificar_alerta(t_p)

    out_dir = REPO_ROOT / "salidas"
    out_dir.mkdir(exist_ok=True)
    ruta_mapa = out_dir / "alerta_heladas.png"

    guardar_mapa(
        tmin,
        helada,
        dem,
        wlat,
        wlon,
        (lat_p, lon_p),
        f"SuniAI · {nivel_alerta}",
        ruta_mapa,
    )

    print(f"Nivel de alerta: {nivel_alerta}")
    print(f"Temperatura mínima en el dominio: {t_p:.1f} °C")
    print(f"Zonas con helada (< 0 °C): {100 * helada.mean():.1f}% del territorio")
    print(
        f"Punto más frío: lat {lat_p:.2f}, lon {lon_p:.2f}, altitud {alt_p:.0f} m, "
        f"{t_p:.1f} °C | RH: {rh_p:.0f}% | Viento: {v_p:.1f} m/s"
    )
    print("Mapa guardado en", ruta_mapa)
    if os.name == "nt":
        os.startfile(ruta_mapa)


if __name__ == "__main__":
    main()
