"""
V13.3.12 Deterministic Coordinate System Verification.

Tests coordinate transformations with synthetic fixtures to verify:
  M' = T_source @ M @ inv(T_candidate)

Records all coordinate frames, normalization matrices, and residuals.
No PA-04 specific data used.
"""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / "outputs" / "production_acceptance" / "v13_3_12_coordinate_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def apply_affine(pts: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Apply 2x3 affine matrix M to Nx2 points."""
    assert pts.shape[1] == 2
    h_pts = np.hstack([pts, np.ones((len(pts), 1))])
    return (M @ h_pts.T).T


def umeyama_2d(src: np.ndarray, dst: np.ndarray):
    """Similarity transform (scale + rotation + translation) mapping src -> dst."""
    n = src.shape[0]
    mu_s = src.mean(0)
    mu_d = dst.mean(0)
    src_c = src - mu_s
    dst_c = dst - mu_d
    sigma_sq = np.mean(np.sum(src_c ** 2, axis=1))
    H = (src_c.T @ dst_c) / n
    U, S, Vt = np.linalg.svd(H)
    det_sign = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1, det_sign])
    R = Vt.T @ D @ U.T
    s = np.sum(S * np.diag(D)) / sigma_sq
    t = mu_d - s * R @ mu_s
    M = np.array([
        [s * R[0, 0], s * R[0, 1], t[0]],
        [s * R[1, 0], s * R[1, 1], t[1]],
    ], dtype=np.float64)
    return M, s, t


def build_translation_2x3(dx: float, dy: float) -> np.ndarray:
    return np.array([[1, 0, dx], [0, 1, dy]], dtype=np.float64)


def build_mirror_2x3(w: float) -> np.ndarray:
    return np.array([[-1, 0, w - 1], [0, 1, 0]], dtype=np.float64)


def build_scale_2x3(sx: float, sy: float) -> np.ndarray:
    return np.array([[sx, 0, 0], [0, sy, 0]], dtype=np.float64)


def to_3x3(M_2x3: np.ndarray) -> np.ndarray:
    r = np.vstack([M_2x3, [0, 0, 1]])
    return r


def inv_2x3(M_2x3: np.ndarray) -> np.ndarray:
    M3 = to_3x3(M_2x3)
    return np.linalg.inv(M3)[:2, :]


def compose_2x3(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Return 2x3 matrix for A @ B in homogeneous space."""
    return (to_3x3(A) @ to_3x3(B))[:2, :]


def predict_transformed_M(M_base: np.ndarray, T_src: np.ndarray, T_cand: np.ndarray) -> np.ndarray:
    """
    Given:
      M_base  maps candidate coords -> source coords (baseline)
      T_src   transforms source image pixels
      T_cand  transforms candidate image pixels

    The correct relationship is:
      new_src_px = T_src @ old_src_px
      new_cand_px = T_cand @ old_cand_px

    If we define M' mapping new_cand_px -> new_src_px:
      new_src_px = T_src @ old_src_px
                 = T_src @ M_base @ old_cand_px
                 = T_src @ M_base @ inv(T_cand) @ new_cand_px
    Therefore:
      M' = T_src @ M_base @ inv(T_cand)
    """
    return compose_2x3(compose_2x3(T_src, M_base), inv_2x3(T_cand))


def run_fixture(name: str, M_base: np.ndarray, T_src: np.ndarray, T_cand: np.ndarray,
                src_kps_base: np.ndarray, cand_kps_base: np.ndarray) -> dict:
    """
    Verify M' = T_src @ M_base @ inv(T_cand) against direct recomputation.
    """
    # Transformed keypoints
    src_kps_T = apply_affine(src_kps_base, T_src)
    cand_kps_T = apply_affine(cand_kps_base, T_cand)

    # Direct recomputation of M from transformed landmarks
    M_measured, s_m, t_m = umeyama_2d(cand_kps_T, src_kps_T)

    # Theoretical prediction
    M_predicted = predict_transformed_M(M_base, T_src, T_cand)

    # Decompose baseline for reference
    s_base = float(np.sqrt(M_base[0, 0] ** 2 + M_base[0, 1] ** 2))
    dx_base, dy_base = float(M_base[0, 2]), float(M_base[1, 2])

    # Decompose measured
    s_meas = float(np.sqrt(M_measured[0, 0] ** 2 + M_measured[0, 1] ** 2))
    dx_meas, dy_meas = float(M_measured[0, 2]), float(M_measured[1, 2])

    # Decompose predicted
    s_pred = float(np.sqrt(M_predicted[0, 0] ** 2 + M_predicted[0, 1] ** 2))
    dx_pred, dy_pred = float(M_predicted[0, 2]), float(M_predicted[1, 2])

    # Residual between predicted and measured
    residual = np.abs(M_predicted - M_measured)
    max_residual = float(np.max(residual))
    mean_residual = float(np.mean(residual))

    # Landmark mapping residual: apply M_measured to cand_kps_T and compare with src_kps_T
    cand_mapped = apply_affine(cand_kps_T, M_measured)
    landmark_rmse = float(np.sqrt(np.mean(np.sum((cand_mapped - src_kps_T) ** 2, axis=1))))

    # Apply M_predicted and compare
    cand_mapped_pred = apply_affine(cand_kps_T, M_predicted)
    landmark_rmse_pred = float(np.sqrt(np.mean(np.sum((cand_mapped_pred - src_kps_T) ** 2, axis=1))))

    result = {
        "name": name,
        "baseline": {"scale": round(s_base, 4), "dx": round(dx_base, 4), "dy": round(dy_base, 4)},
        "predicted": {"scale": round(s_pred, 4), "dx": round(dx_pred, 4), "dy": round(dy_pred, 4)},
        "measured": {"scale": round(s_meas, 4), "dx": round(dx_meas, 4), "dy": round(dy_meas, 4)},
        "matrix_residual": {
            "max": round(max_residual, 6),
            "mean": round(mean_residual, 6),
            "verdict": "PASS" if max_residual < 0.01 else "FAIL",
        },
        "landmark_rmse_measured": round(landmark_rmse, 6),
        "landmark_rmse_predicted": round(landmark_rmse_pred, 6),
        "T_src": T_src.tolist(),
        "T_cand": T_cand.tolist(),
        "M_base": M_base.tolist(),
        "M_predicted": M_predicted.tolist(),
        "M_measured": M_measured.tolist(),
    }

    print(f"\n--- {name} ---")
    print(f"  Baseline : scale={s_base:.4f}, dx={dx_base:.2f}, dy={dy_base:.2f}")
    print(f"  Predicted: scale={s_pred:.4f}, dx={dx_pred:.2f}, dy={dy_pred:.2f}")
    print(f"  Measured : scale={s_meas:.4f}, dx={dx_meas:.2f}, dy={dy_meas:.2f}")
    print(f"  Matrix residual max={max_residual:.6f} mean={mean_residual:.6f} -> {result['matrix_residual']['verdict']}")
    print(f"  Landmark RMSE (measured): {landmark_rmse:.6f}")
    print(f"  Landmark RMSE (predicted): {landmark_rmse_pred:.6f}")

    return result


def main():
    print("=== V13.3.12 Deterministic Coordinate System Verification ===")
    print("Verifying M' = T_src @ M_base @ inv(T_cand) for synthetic fixtures\n")

    # Synthetic fixture: canonical face landmarks in a 800x1024 frame
    # 5 points: left eye, right eye, nose, left mouth, right mouth
    src_kps_base = np.array([
        [310.0, 310.0],  # left eye
        [490.0, 310.0],  # right eye
        [400.0, 380.0],  # nose
        [340.0, 440.0],  # left mouth
        [460.0, 440.0],  # right mouth
    ], dtype=np.float64)

    # Candidate face in a slightly different scale/position
    cand_kps_base = np.array([
        [280.0, 280.0],
        [450.0, 280.0],
        [365.0, 345.0],
        [308.0, 400.0],
        [422.0, 400.0],
    ], dtype=np.float64)

    # Compute baseline M
    M_base, s_base, t_base = umeyama_2d(cand_kps_base, src_kps_base)
    s_base_v = float(np.sqrt(M_base[0, 0] ** 2 + M_base[0, 1] ** 2))
    print(f"Baseline M: scale={s_base_v:.4f}, dx={M_base[0,2]:.4f}, dy={M_base[1,2]:.4f}")
    W, H = 800.0, 1024.0

    results = []

    # Test 1: Identity (Baseline) - both transforms are identity
    T_id = np.eye(2, 3, dtype=np.float64)
    results.append(run_fixture(
        "Test 01 - Baseline (identity transform on both source and candidate)",
        M_base, T_id, T_id, src_kps_base, cand_kps_base,
    ))

    # Test 2: Horizontal mirroring of BOTH source and candidate
    T_flip = build_mirror_2x3(W)
    results.append(run_fixture(
        "Test 02 - Mirror (flip applied to BOTH source and candidate)",
        M_base, T_flip, T_flip, src_kps_base, cand_kps_base,
    ))

    # Test 3: Uniform scaling of BOTH source and candidate (600/800, 768/1024)
    sx, sy = 600.0 / 800.0, 768.0 / 1024.0
    T_scale = build_scale_2x3(sx, sy)
    results.append(run_fixture(
        "Test 03 - Scale (600x768, applied to BOTH source and candidate)",
        M_base, T_scale, T_scale, src_kps_base, cand_kps_base,
    ))

    # Test 4a: Translation of ONLY source (+25, +20), candidate unchanged
    # This is what the test script does: warpAffine applied to src, raw_candidate NOT translated
    # (the candidate is re-extracted from the RAW cached file, NOT from translated version)
    T_trans_src = build_translation_2x3(25.0, 20.0)
    T_cand_identity = T_id.copy()
    results.append(run_fixture(
        "Test 04a - Translation: SOURCE ONLY translated (+25,+20), candidate unchanged",
        M_base, T_trans_src, T_cand_identity, src_kps_base, cand_kps_base,
    ))

    # Test 4b: Translation of BOTH source and candidate (+25, +20) simultaneously
    # Mathematically M' = T @ M @ inv(T) but for pure translation T @ M @ inv(T) != M in general
    T_trans = build_translation_2x3(25.0, 20.0)
    expected_dx_both = M_base[0, 2] + (1 - s_base_v) * 25.0
    expected_dy_both = M_base[1, 2] + (1 - s_base_v) * 20.0
    print(f"\n--- Analytical prediction for Test 4b (BOTH translated) ---")
    print(f"  d' = d + (1-s)*t = ({M_base[0,2]:.3f} + {(1-s_base_v)*25:.3f}, {M_base[1,2]:.3f} + {(1-s_base_v)*20:.3f})")
    print(f"  Expected dx'={expected_dx_both:.3f}, dy'={expected_dy_both:.3f}")
    results.append(run_fixture(
        "Test 04b - Translation: BOTH source and candidate translated (+25,+20)",
        M_base, T_trans, T_trans, src_kps_base, cand_kps_base,
    ))

    # Test 5: Crop shift: source shifted up by 30px (top 30 rows lost), candidate unchanged
    T_crop_src = build_translation_2x3(0.0, -30.0)
    results.append(run_fixture(
        "Test 05 - Crop shift: SOURCE shifted up 30px, candidate unchanged",
        M_base, T_crop_src, T_cand_identity, src_kps_base, cand_kps_base,
    ))

    # ---
    # Now check what the V13.3.11 test script actually does:
    # Suite A: applies T to both source and candidate images, then uses
    #   the BASELINE identity layer with masks geometrically shifted
    # Suite B: applies T to source image ONLY, then runs full extraction on the transformed source
    #   The CANDIDATE is NOT transformed - it's always the fixed cached raw_candidate
    print("\n=== Pipeline Coordinate Frame Analysis ===")
    print("Suite A: T applied to src, raw, and all identity masks. Equivalent to Test 04b.")
    print("Suite B: T applied to src only. Candidate stays fixed = raw_candidate.png (from baseline debug).")
    print("  Therefore for Suite B, the correct prediction is T_src @ M_base @ inv(T_id) = T_src @ M_base.")
    print("  NOT M' = T @ M @ inv(T).")

    T_b = T_trans_src  # src only
    M_pred_b = predict_transformed_M(M_base, T_b, T_id)
    s_pred_b = float(np.sqrt(M_pred_b[0, 0] ** 2 + M_pred_b[0, 1] ** 2))
    print(f"\n  Predicted Suite B T04 M': scale={s_pred_b:.4f}, dx={M_pred_b[0,2]:.4f}, dy={M_pred_b[1,2]:.4f}")
    print(f"  (Report claimed: scale=1.261, dx=-72.3, dy=+0.9)")
    print(f"  Correct prediction scale=1.261, dx={M_base[0,2]+25*0*0:.4f}? No: dx = M_base[0,2] + T_src[0,2]*(1 - s)...")

    # For T_src = translation only (rotation=I, scale=1):
    # M_pred = T_src @ M_base = [[1,0,25],[0,1,20]] @ M_base
    # M_pred[0,2] = M_base[0,2] + 25 (since T_src has scale=1 for 2D)
    # Actually composing T_trans @ M_base in 3x3 space:
    M_pred_check = compose_2x3(T_trans_src, M_base)
    s_check = float(np.sqrt(M_pred_check[0, 0] ** 2 + M_pred_check[0, 1] ** 2))
    print(f"\n  T_src @ M_base: scale={s_check:.4f}, dx={M_pred_check[0,2]:.4f}, dy={M_pred_check[1,2]:.4f}")
    print(f"  = M_base with dx = M_base.dx + 25, dy = M_base.dy + 20")
    print(f"  = {M_base[0,2]:.4f} + 25 = {M_base[0,2]+25:.4f}, {M_base[1,2]:.4f} + 20 = {M_base[1,2]+20:.4f}")
    print(f"  But compositor recomputes M fresh from raw+src faces inside composite()!")
    print(f"  The compositor ALWAYS recomputes M regardless of suite.")

    output_path = OUT_DIR / "coordinate_verification_results.json"
    with open(output_path, "w") as f:
        json.dump({"results": results, "baseline_M": M_base.tolist(), "s_base": s_base_v}, f, indent=2)

    print(f"\nResults written to {output_path}")
    print("\n=== SUMMARY ===")
    for r in results:
        verdict = r["matrix_residual"]["verdict"]
        print(f"  {r['name']}: {verdict}")


if __name__ == "__main__":
    main()
