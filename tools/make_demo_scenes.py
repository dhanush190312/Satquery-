"""Generate high-quality realistic satellite demo scenes for SatQuery AI.

Produces bi-temporal optical pairs, 4-band multispectral stacks (with real NIR),
SAR VV/VH backscatter pairs, and coastal/urban/deforestation/agricultural benchmark scenes.

Run: ``python tools/make_demo_scenes.py`` -> writes into ``demo/``.
"""

from __future__ import annotations

import os
from pathlib import Path
import numpy as np
from PIL import Image

SIZE = 512
SEED = 20260828

# Class IDs
WATER, DENSE_FOREST, CROPLAND_A, CROPLAND_B, BARE_SOIL, URBAN_BUILDING, ROAD, INDUSTRIAL = range(8)

# Reflectance (R, G, B, NIR) & SAR backscatter
SIGNATURES: dict[int, tuple[tuple[float, float, float, float], float]] = {
    WATER:            ((0.020, 0.045, 0.085, 0.015), 0.04),
    DENSE_FOREST:     ((0.035, 0.075, 0.035, 0.450), 0.90),
    CROPLAND_A:       ((0.090, 0.160, 0.070, 0.380), 0.55),
    CROPLAND_B:       ((0.140, 0.180, 0.090, 0.310), 0.40),
    BARE_SOIL:        ((0.320, 0.260, 0.190, 0.320), 0.35),
    URBAN_BUILDING:   ((0.240, 0.235, 0.230, 0.250), 3.50),
    ROAD:             ((0.150, 0.150, 0.155, 0.150), 1.20),
    INDUSTRIAL:       ((0.280, 0.285, 0.290, 0.270), 4.20),
}

GRAIN: dict[int, float] = {
    WATER: 0.03, DENSE_FOREST: 0.35, CROPLAND_A: 0.18, CROPLAND_B: 0.22,
    BARE_SOIL: 0.28, URBAN_BUILDING: 0.42, ROAD: 0.10, INDUSTRIAL: 0.45,
}

def smooth(array: np.ndarray, sigma: float) -> np.ndarray:
    try:
        from scipy.ndimage import gaussian_filter
        return np.asarray(gaussian_filter(array, sigma=sigma))
    except ImportError:
        out = array.astype(np.float64)
        w = max(1, int(sigma * 2) | 1)
        k = np.ones(w) / w
        for axis in (0, 1):
            for _ in range(3):
                out = np.apply_along_axis(lambda row: np.convolve(row, k, mode="same"), axis, out)
        return out

def noise_field(rng: np.random.Generator, sigma: float, size: int = SIZE) -> np.ndarray:
    raw = rng.normal(0.0, 1.0, size=(size, size))
    out = smooth(raw, sigma)
    span = float(out.max() - out.min())
    return (out - out.min()) / max(1e-9, span)

def create_base_map(rng: np.random.Generator, mode: str = "city") -> np.ndarray:
    cover = np.full((SIZE, SIZE), CROPLAND_A, dtype=np.int16)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]

    if mode == "city":
        # Dense forest north-west
        forest = smooth(rng.normal(0, 1, (SIZE, SIZE)), 20.0)
        forest = (forest - forest.mean()) / forest.std()
        cover[(forest > 0.25) & (yy < SIZE * 0.65) & (xx < SIZE * 0.60)] = DENSE_FOREST

        # Field patches
        for y0 in range(int(SIZE * 0.50), SIZE, 50):
            for x0 in range(int(SIZE * 0.40), SIZE, 60):
                h, w = 45 - int(rng.integers(2, 12)), 55 - int(rng.integers(2, 12))
                cover[y0:y0+h, x0:x0+w] = CROPLAND_A if rng.random() < 0.5 else CROPLAND_B

        # River
        t = np.linspace(0.0, 1.0, SIZE)
        centre = SIZE * 0.25 + SIZE * 0.35 * t + 30.0 * np.sin(t * 6.0)
        half_w = 6.0 + 3.0 * t
        cover[np.abs(xx - centre[yy]) < half_w[yy]] = WATER

        # Lake / Reservoir
        lake = ((yy - SIZE * 0.75) / (SIZE * 0.12))**2 + ((xx - SIZE * 0.18) / (SIZE * 0.15))**2
        cover[lake < 1.0] = WATER

        # Urban town
        _add_grid(cover, rng, y0=int(SIZE * 0.18), x0=int(SIZE * 0.62), rows=5, cols=6, clss=URBAN_BUILDING)
        cover[int(SIZE * 0.32):int(SIZE * 0.32)+4, :] = ROAD
        cover[int(SIZE * 0.65):int(SIZE * 0.65)+4, :] = ROAD
        cover[:, int(SIZE * 0.70):int(SIZE * 0.70)+4] = ROAD

    elif mode == "amazon":
        # Complete rainforest
        cover[:, :] = DENSE_FOREST
        
        # Meandering Amazonian River
        t = np.linspace(0.0, 1.0, SIZE)
        centre = SIZE * 0.5 + 80.0 * np.sin(t * 8.0) + 40.0 * np.cos(t * 15.0)
        half_w = 12.0 + 4.0 * np.sin(t * 10.0)
        cover[np.abs(xx - centre[yy]) < half_w[yy]] = WATER

        # Oxbow lake
        oxbow = ((yy - SIZE * 0.35) / (SIZE * 0.08))**2 + ((xx - SIZE * 0.35) / (SIZE * 0.06))**2
        cover[(oxbow > 0.7) & (oxbow < 1.1)] = WATER

    elif mode == "coastal":
        # Ocean half
        coast_line = SIZE * 0.45 + 25.0 * np.sin(yy / 40.0)
        cover[xx < coast_line] = WATER

        # Port & urban infrastructure
        _add_grid(cover, rng, y0=int(SIZE * 0.20), x0=int(SIZE * 0.50), rows=8, cols=8, clss=INDUSTRIAL)
        _add_grid(cover, rng, y0=int(SIZE * 0.60), x0=int(SIZE * 0.55), rows=6, cols=6, clss=URBAN_BUILDING)
        
        # Coastal roads
        cover[:, int(SIZE * 0.48):int(SIZE * 0.48)+6] = ROAD
        cover[int(SIZE * 0.50):int(SIZE * 0.50)+5, int(SIZE * 0.48):] = ROAD

    elif mode == "agriculture":
        cover[:, :] = BARE_SOIL
        # Circular pivot irrigation fields
        centers = [(120, 120), (120, 360), (360, 120), (360, 360), (240, 240)]
        radii = [85, 95, 90, 80, 70]
        crops = [CROPLAND_A, CROPLAND_B, DENSE_FOREST, CROPLAND_A, CROPLAND_B]
        
        for (cy, cx), r, crop in zip(centers, radii, crops):
            dist = np.sqrt((yy - cy)**2 + (xx - cx)**2)
            cover[dist <= r] = crop

    return cover

def _add_grid(cover: np.ndarray, rng: np.random.Generator, y0: int, x0: int, rows: int, cols: int, clss: int):
    for r in range(rows):
        for c in range(cols):
            if rng.random() < 0.1: continue
            top = y0 + r * 20 + int(rng.integers(0, 3))
            left = x0 + c * 22 + int(rng.integers(0, 3))
            cover[top:top+14, left:left+16] = clss

def render_optical(cover: np.ndarray, rng: np.random.Generator, brightness: float = 1.0) -> np.ndarray:
    bands = np.zeros((4, SIZE, SIZE), dtype=np.float32)
    fine = noise_field(rng, 1.0) - 0.5
    medium = noise_field(rng, 8.0) - 0.5
    drift = noise_field(rng, 30.0) - 0.5

    for class_id, (reflectance, _sar) in SIGNATURES.items():
        mask = (cover == class_id)
        if not mask.any(): continue
        g = GRAIN.get(class_id, 0.2)
        mod = 1.0 + g * 2.0 * fine[mask] + g * 1.2 * medium[mask] + 0.3 * drift[mask]
        for b, val in enumerate(reflectance):
            extra = 0.5 * drift[mask] if b == 3 and class_id in (DENSE_FOREST, CROPLAND_A, CROPLAND_B) else 0.0
            bands[b][mask] = val * (mod + extra)

    bands *= brightness
    bands = np.stack([smooth(b, 0.55) for b in bands]).astype(np.float32)
    bands += rng.normal(0.0, 0.003, bands.shape).astype(np.float32)
    # Atmospheric haze offset
    bands += np.array([0.015, 0.018, 0.025, 0.005], dtype=np.float32)[:, None, None]
    return np.clip(bands, 0.0, 1.0).astype(np.float32)

def render_sar(cover: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    scale = np.zeros((SIZE, SIZE), dtype=np.float32)
    for class_id, (_ref, sar) in SIGNATURES.items():
        scale[cover == class_id] = sar

    vv = rng.gamma(4.0, scale / 4.0 * 0.06).astype(np.float32)
    vh = rng.gamma(4.0, scale / 4.0 * 0.02).astype(np.float32)
    # Bright metallic points / ships
    for _ in range(16):
        y, x = rng.integers(0, SIZE, 2)
        vv[y:y+3, x:x+3] *= float(rng.uniform(25.0, 70.0))
    return np.stack([vv, vh]).astype(np.float32)

def save_png(array: np.ndarray, path: Path, gamma: float = 0.85) -> Path:
    rgb = np.asarray(array[:3], dtype=np.float32)
    low, high = np.percentile(rgb, (1.0, 99.2))
    stretched = np.clip((rgb - low) / max(1e-9, high - low), 0.0, 1.0) ** gamma
    hwc = np.transpose((stretched * 255).round().astype(np.uint8), (1, 2, 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(hwc).save(path)
    return path

def main(out_dir: Path | None = None) -> Path:
    rng = np.random.default_rng(SEED)
    out = Path(out_dir) if out_dir is not None else (Path(__file__).resolve().parent.parent / "demo")
    out.mkdir(parents=True, exist_ok=True)

    # 1. Urban Expansion bi-temporal pair (2020 vs 2024)
    city_2020_cover = create_base_map(rng, mode="city")
    city_2024_cover = city_2020_cover.copy()
    # Add new suburb & cleared patch
    _add_grid(city_2024_cover, rng, y0=int(SIZE * 0.45), x0=int(SIZE * 0.65), rows=4, cols=5, clss=URBAN_BUILDING)
    city_2024_cover[int(SIZE * 0.15):int(SIZE * 0.28), int(SIZE * 0.12):int(SIZE * 0.28)] = BARE_SOIL
    
    city_2020_opt = render_optical(city_2020_cover, np.random.default_rng(SEED + 10))
    city_2024_opt = render_optical(city_2024_cover, np.random.default_rng(SEED + 10), brightness=1.06)

    save_png(city_2020_opt, out / "urban_expansion_2020.png")
    save_png(city_2024_opt, out / "urban_expansion_2024.png")

    # 2. Amazon Deforestation bi-temporal pair (2020 vs 2024)
    amazon_2020_cover = create_base_map(rng, mode="amazon")
    amazon_2024_cover = amazon_2020_cover.copy()
    # Clear large patches of rainforest
    amazon_2024_cover[100:220, 100:260] = BARE_SOIL
    amazon_2024_cover[300:420, 320:460] = BARE_SOIL
    amazon_2024_cover[160:170, :] = ROAD  # access road

    amazon_2020_opt = render_optical(amazon_2020_cover, np.random.default_rng(SEED + 20))
    amazon_2024_opt = render_optical(amazon_2024_cover, np.random.default_rng(SEED + 20), brightness=1.05)

    save_png(amazon_2020_opt, out / "amazon_deforestation_2020.png")
    save_png(amazon_2024_opt, out / "amazon_deforestation_2024.png")

    # 3. Coastal Harbor Optical & SAR Pair (Multispectral & Radar Fusion)
    coastal_cover = create_base_map(rng, mode="coastal")
    coastal_opt = render_optical(coastal_cover, np.random.default_rng(SEED + 30))
    coastal_sar = render_sar(coastal_cover, np.random.default_rng(SEED + 35))

    save_png(coastal_opt, out / "coastal_harbor_optical.png")
    np.save(out / "coastal_harbor_4band.npy", coastal_opt)
    np.save(out / "coastal_harbor_sar_vv_vh.npy", coastal_sar)

    # 4. Agricultural Vegetation & Health (Pivot Irrigation)
    agri_cover = create_base_map(rng, mode="agriculture")
    agri_opt = render_optical(agri_cover, np.random.default_rng(SEED + 40))

    save_png(agri_opt, out / "agricultural_health.png")
    np.save(out / "agricultural_health_4band.npy", agri_opt)

    # Keep backwards compatibility aliases for existing docs
    save_png(city_2020_opt, out / "city_2019.png")
    save_png(city_2024_opt, out / "city_2021.png")
    np.save(out / "city_2019_4band.npy", city_2020_opt)

    print(f"[OK] Generated 8 high-quality realistic satellite demo scenes under: {out}")
    for path in sorted(out.iterdir()):
        print(f"  {path.name:32} {path.stat().st_size / 1024:8.0f} KB")
    return out

if __name__ == "__main__":
    main()
