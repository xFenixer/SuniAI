from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _hour_from_t(t):
    arr = np.asarray(t)
    if np.issubdtype(arr.dtype, np.datetime64):
        return arr.astype("datetime64[h]").astype(np.int64) % 24
    if arr.dtype.kind in ("U", "S", "O"):
        out = []
        for item in arr.tolist():
            s = item.decode() if isinstance(item, bytes) else str(item)
            if "T" in s:
                hh = s.split("T", 1)[1][:2]
                out.append(int(hh))
            elif "_" in s:
                tail = s.split("_")[-1]
                out.append(int(tail[:2]))
            else:
                out.append(int(s[-2:]))
        return np.array(out, dtype=np.int64) % 24
    return arr.astype(np.int64) % 24


def _build_grid_and_dem(art, device):
    glat, glon = art["gfs_lats"], art["gfs_lons"]
    wlat, wlon = art["wrf_lats"], art["wrf_lons"]
    lat_2d, lon_2d = np.meshgrid(wlat, wlon, indexing="ij")
    gy = (lat_2d - glat[0]) / (glat[-1] - glat[0]) * 2.0 - 1.0
    gx = (lon_2d - glon[0]) / (glon[-1] - glon[0]) * 2.0 - 1.0
    grid = torch.tensor(np.stack([gx, gy], axis=-1)[None], dtype=torch.float32, device=device)

    dem = art["dem"].astype(np.float32)
    d = (dem - dem.mean()) / (dem.std() + 1e-6)
    dy, dx = np.gradient(d)
    lat_n = (lat_2d - lat_2d.mean()) / (lat_2d.std() + 1e-6)
    lon_n = (lon_2d - lon_2d.mean()) / (lon_2d.std() + 1e-6)

    dem1 = torch.tensor(d[None, None], dtype=torch.float32, device=device)
    dem5 = torch.tensor(
        np.stack([
            d,
            dy / (dy.std() + 1e-6),
            dx / (dx.std() + 1e-6),
            lat_n.astype(np.float32),
            lon_n.astype(np.float32),
        ])[None],
        dtype=torch.float32,
        device=device,
    )
    return grid, {"dem1": dem1, "dem5": dem5}


class BaseNet(nn.Module):
    def __init__(self, grid, demch, w=64, w_dec=64):
        super().__init__()
        self.register_buffer("grid", grid, persistent=False)
        self.register_buffer("demch", demch, persistent=False)
        self.enc = nn.Sequential(
            nn.Conv2d(14, w, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(w, w, 3, padding=1),
            nn.GELU(),
        )
        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        self.dec = nn.Sequential(
            nn.Conv2d(w + demch.shape[1] + 8, w_dec, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(w_dec, w_dec, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(w_dec, 4, 1),
        )

    def forward(self, x, h):
        b = x.shape[0]
        x_seq = x.permute(0, 1, 4, 2, 3).reshape(b, 12, 17, 13)
        ang = 2.0 * np.pi * h / 24.0
        hh = torch.stack([torch.sin(ang), torch.cos(ang)], dim=1)[..., None, None].expand(b, 2, 17, 13)
        f = self.enc(torch.cat([x_seq, hh], dim=1))
        f = F.grid_sample(f, self.grid.expand(b, -1, -1, -1), align_corners=True)
        f = torch.cat([f, self.demch.expand(b, -1, -1, -1), self.static.expand(b, -1, -1, -1)], dim=1)
        return self.dec(f).permute(0, 2, 3, 1)


class PhysSkipNet(nn.Module):
    def __init__(self, grid, demch, w=64, w_dec=64):
        super().__init__()
        self.register_buffer("grid", grid, persistent=False)
        self.register_buffer("demch", demch, persistent=False)
        self.enc = nn.Sequential(
            nn.Conv2d(22, w, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(w, w, 3, padding=1),
            nn.GELU(),
        )
        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        self.dec = nn.Sequential(
            nn.Conv2d(w + 4 + demch.shape[1] + 8, w_dec, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(w_dec, w_dec, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(w_dec, 4, 1),
        )

    def forward(self, x, h):
        b = x.shape[0]
        g_cur = x[:, 2].permute(0, 3, 1, 2)
        d1 = (x[:, 2] - x[:, 1]).permute(0, 3, 1, 2)
        d2 = (x[:, 2] - x[:, 0]).permute(0, 3, 1, 2)
        x_seq = x.permute(0, 1, 4, 2, 3).reshape(b, 12, 17, 13)
        ang = 2.0 * np.pi * h / 24.0
        hh = torch.stack([torch.sin(ang), torch.cos(ang)], dim=1)[..., None, None].expand(b, 2, 17, 13)
        f = self.enc(torch.cat([x_seq, d1, d2, hh], dim=1))
        g_grid = self.grid.expand(b, -1, -1, -1)
        f = F.grid_sample(f, g_grid, align_corners=True)
        g_up = F.grid_sample(g_cur, g_grid, align_corners=True)
        f = torch.cat([f, g_up, self.demch.expand(b, -1, -1, -1), self.static.expand(b, -1, -1, -1)], dim=1)
        return self.dec(f).permute(0, 2, 3, 1)


ARCH_MAP = {"base": BaseNet, "phys_skip": PhysSkipNet}


class PapitaEnsembleForecaster:
    def __init__(self, models_dir, device=None):
        self.models_dir = Path(models_dir)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        art = np.load(self.models_dir / "artefactos.npz", allow_pickle=True)
        self.clim_all = torch.tensor(art["clim_all"], dtype=torch.float32, device=self.device)
        self.mu_x = art["mu_x"].astype(np.float32)
        self.sd_x = np.where(art["sd_x"].astype(np.float32) < 1e-6, 1.0, art["sd_x"].astype(np.float32))
        self.anom_sd = torch.tensor(art["anom_sd"], dtype=torch.float32, device=self.device)
        self.fam_weights = (
            art["fam_weights"].astype(np.float32)
            if "fam_weights" in art
            else np.array([0.40, 0.60], dtype=np.float32)
        )
        grid, dem_bank = _build_grid_and_dem(art, self.device)

        names = art["checkpoints"].tolist()
        fams = art["ckpt_family"].tolist()
        archs = art["ckpt_arch"].tolist()
        dems = art["ckpt_dem"].tolist()

        self.fam_order = []
        self.models_by_fam = {}
        self.models = []
        for ckpt_name, fam, arch, dem_key in zip(names, fams, archs, dems):
            if fam not in self.models_by_fam:
                self.fam_order.append(fam)
                self.models_by_fam[fam] = []
            cls = ARCH_MAP[str(arch)]
            m = cls(grid, dem_bank[str(dem_key)]).to(self.device)
            state = torch.load(self.models_dir / str(ckpt_name), map_location=self.device)
            m.load_state_dict(state)
            m.eval()
            self.models_by_fam[fam].append(m)
            self.models.append(m)

        art.close()

    def predict(self, w_input, timestamps, batch_size=128):
        w_arr = np.asarray(w_input, dtype=np.float32)
        hrs_all = _hour_from_t(timestamps)
        fam_preds = []

        with torch.no_grad():
            for fam in self.fam_order:
                models = self.models_by_fam[fam]
                acc_fam = np.zeros((len(w_arr), 70, 35, 4), dtype=np.float32)
                for m in models:
                    chunks = []
                    for s in range(0, len(w_arr), batch_size):
                        x_norm = (w_arr[s : s + batch_size] - self.mu_x) / self.sd_x
                        x_t = torch.tensor(x_norm, dtype=torch.float32, device=self.device)
                        h_t = torch.tensor(hrs_all[s : s + batch_size], dtype=torch.long, device=self.device)
                        pred = self.clim_all[h_t] + m(x_t, h_t.float()) * self.anom_sd
                        chunks.append(pred.cpu().numpy())
                    acc_fam += np.concatenate(chunks, axis=0) / len(models)
                fam_preds.append(acc_fam)

        weights = self.fam_weights[: len(fam_preds)]
        weights = weights / weights.sum()
        out = sum(w * p for w, p in zip(weights, fam_preds))
        out[..., 0] = np.clip(out[..., 0], 0.0, 100.0)
        return out

    def predict_windows(self, w_input, timestamps, batch_size=128):
        return self.predict(w_input, timestamps, batch_size=batch_size)


SuniEnsembleForecaster = PapitaEnsembleForecaster
