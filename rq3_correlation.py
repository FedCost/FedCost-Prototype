import argparse
import numpy as np
from scipy.stats import pearsonr, spearmanr

CLASSES = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]


def compute_exact_loo(coalition_seeds):
    full = coalition_seeds[:, 63, :]
    loo = np.zeros((coalition_seeds.shape[0], 6, 8))
    for k in range(6):
        loo[:, k, :] = full - coalition_seeds[:, 63 ^ (1 << k), :]
    return loo


def analyze(npz_path, coalition_path):
    data = np.load(npz_path, allow_pickle=True)
    keys = list(data.keys())

    preview_key = next((k for k in keys if "preview" in k), None)
    retrain_key = next((k for k in keys if "retrain" in k or "loo" in k or "exact" in k), None)

    if preview_key is None:
        raise KeyError(f"Preview array not found in {npz_path}. Keys: {keys}")

    preview = data[preview_key]
    if preview.ndim == 4:
        preview = preview[:, -1, :, :]

    if retrain_key is not None:
        retrain = data[retrain_key]
    else:
        coalition_seeds = np.load(coalition_path)
        retrain = compute_exact_loo(coalition_seeds)

    n_seeds = preview.shape[0]
    seed_pearsons = []
    seed_spearmans = []

    for s in range(n_seeds):
        p_flat = preview[s].flatten()
        r_flat = retrain[s].flatten()
        seed_pearsons.append(pearsonr(p_flat, r_flat)[0])
        seed_spearmans.append(spearmanr(p_flat, r_flat)[0])

    mean_preview = preview.mean(axis=0)
    mean_retrain = retrain.mean(axis=0)

    r_mean, p_val_r = pearsonr(mean_preview.flatten(), mean_retrain.flatten())
    rho_mean, p_val_rho = spearmanr(mean_preview.flatten(), mean_retrain.flatten())

    mask_no_c0 = np.ones((6, 8), dtype=bool)
    mask_no_c0[0, :] = False
    r_no_c0, _ = pearsonr(mean_preview[mask_no_c0], mean_retrain[mask_no_c0])

    max_idx = np.unravel_index(np.argmax(np.abs(mean_retrain)), mean_retrain.shape)
    mask_no_max = np.ones((6, 8), dtype=bool)
    mask_no_max[max_idx] = False
    r_no_max, _ = pearsonr(mean_preview[mask_no_max], mean_retrain[mask_no_max])

    denom = np.where(np.abs(mean_preview) > 1e-6, np.abs(mean_preview), np.nan)
    mag_ratio = np.nanmedian(np.abs(mean_retrain) / denom)

    print(f"=== RQ3 Correlation Summary (seeds={n_seeds}) ===")
    print(f"Single-seed Pearson r : {np.mean(seed_pearsons):.3f} +/- {np.std(seed_pearsons):.3f} (min={np.min(seed_pearsons):.2f}, max={np.max(seed_pearsons):.2f})")
    print(f"Single-seed Spearman  : {np.mean(seed_spearmans):.3f} +/- {np.std(seed_spearmans):.3f}")
    print(f"20-seed Mean Pearson r: {r_mean:.3f} (p={p_val_r:.2e})")
    print(f"20-seed Mean Spearman : {rho_mean:.3f} (p={p_val_rho:.2e})")
    print(f"Pearson r excl. max cell (c{max_idx[0]} {CLASSES[max_idx[1]]}): {r_no_max:.3f}")
    print(f"Pearson r excl. center 0: {r_no_c0:.3f}")
    print(f"Magnitude ratio (retrain / preview): {mag_ratio:.2f}x")
    print("\n=== Per-Center 8-Class Pearson r (20-seed mean) ===")
    for k in range(6):
        rk, _ = pearsonr(mean_preview[k], mean_retrain[k])
        print(f"Center c{k}: r = {rk:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RQ3 Preview vs Exact Retrain LOO Correlation")
    parser.add_argument("--npz", default="results/rq3_preview_vs_retrain.npz", help="Path to rq3_preview_vs_retrain.npz")
    parser.add_argument("--coalition", default="reference/coalition_recall_seeds.npy", help="Path to coalition_recall_seeds.npy")
    args = parser.parse_args()
    analyze(args.npz, args.coalition)