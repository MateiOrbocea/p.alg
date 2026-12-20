
### 3. `src/synthetic_mpmri.py`
```python
import numpy as np


def generate_synthetic_mpmri(
    H: int = 48,
    W: int = 48,
    M: int = 4,
    rank_bg: int = 2,
    noise_std: float = 0.05,
    seed: int = 42,
):
    rng = np.random.default_rng(seed)

    U_bg = rng.normal(loc=1.0, scale=0.3, size=(H * W, rank_bg))
    V_bg = rng.normal(loc=0.5, scale=0.2, size=(M, rank_bg))
    bg = (U_bg @ V_bg.T).reshape(H, W, M)

    infl = np.zeros((H, W, M))
    yy, xx = np.ogrid[:H, :W]
    mask_infl = ((yy - 22) ** 2 / 8**2 + (xx - 20) ** 2 / 9**2) <= 1.0
    infl[mask_infl, :] = np.array([0.8, 0.5, 0.4, 0.7])[:M]

    lesion = np.zeros((H, W, M))
    mask_lesion = ((yy - 26) ** 2 + (xx - 27) ** 2) <= 3**2
    lesion[mask_lesion, :] = np.array([2.5, -1.8, 2.0, 2.8])[:M]

    noise = noise_std * rng.normal(size=(H, W, M))
    X = bg + infl + lesion + noise

    return {
        "X": X,
        "bg": bg,
        "infl": infl,
        "lesion": lesion,
        "noise": noise,
        "mask_infl": mask_infl,
        "mask_lesion": mask_lesion,
    }
