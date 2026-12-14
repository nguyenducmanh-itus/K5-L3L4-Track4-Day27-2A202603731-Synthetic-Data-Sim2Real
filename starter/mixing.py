"""CP5 · Trộn dữ liệu cùng ngân sách, ràng buộc bảo vệ F1, hiệu chuẩn ngưỡng và kiểm tra ECE."""
from __future__ import annotations

import numpy as np


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Tính sai số hiệu chuẩn kỳ vọng ECE (Expected Calibration Error — nối Buổi 05 & 09).

    Chia đoạn [0, 1] thành `n_bins` khoảng đều nhau. Với mỗi khoảng b có `n_b > 0` mẫu:
        `ECE = sum_b (n_b / N) * |acc(b) - conf(b)|`
    trong đó `acc(b)` là tỷ lệ nhãn thật y=1 trong khoảng b, `conf(b)` là xác suất dự đoán trung bình trong khoảng b.
    Lưu ý: phải nhân trọng số `n_b / N` cho từng khoảng, KHÔNG lấy trung bình cộng đều qua các khoảng!
    """
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    return _weighted_ece(y, p, edges)


def _weighted_ece(y: np.ndarray, p: np.ndarray, edges: np.ndarray) -> float:
    n_bins = len(edges) - 1; n = len(y); result = 0.0
    for i in range(n_bins):
        m = (p >= edges[i]) & (p <= edges[i + 1] if i == n_bins - 1 else p < edges[i + 1])
        if m.any(): result += float(m.sum() / n) * abs(float(y[m].mean()) - float(p[m].mean()))
    return result


def make_same_budget_mix(
    real_X: np.ndarray,
    real_y: np.ndarray,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo tập huấn luyện hỗn hợp có TỔNG TRỌNG SỐ cố định bằng đúng `B = len(real_y)`.

    Quy tắc (Slide 76 & 80 — so sánh cùng ngân sách cập nhật):
        - `alpha` phải nằm trong [0.0, 0.95] (ném `ValueError` nếu nằm ngoài đoạn).
        - Nếu `alpha <= 0.0` hoặc `len(synth_y) == 0`:
          trả về `(real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float))`.
        - Nếu `alpha > 0.0` và `len(synth_y) > 0`:
          ghép nối `[real_X, synth_X]` và `[real_y, synth_y]` với trọng số sao cho tổng trọng số thật bằng
          `(1 - alpha) * B` và tổng trọng số tổng hợp bằng `alpha * B` (phân đều trong mỗi nguồn).
    """
    if not 0.0 <= alpha <= 0.95: raise ValueError("alpha must be in [0, 0.95]")
    X = np.asarray(real_X); y = np.asarray(real_y).ravel(); SX = np.asarray(synth_X); sy = np.asarray(synth_y).ravel()
    if alpha <= 0.0 or len(sy) == 0: return X.copy(), y.copy(), np.ones(len(y), dtype=float)
    rw = np.full(len(y), (1.0 - alpha) * len(y) / len(y)) if len(y) else np.array([], dtype=float)
    sw = np.full(len(sy), alpha * len(y) / len(sy)) if len(sy) else np.array([], dtype=float)
    return np.vstack([X, SX]), np.concatenate([y, sy]), np.concatenate([rw, sw])


def select_mix_ratio(sweep_rows: list[dict], max_day_drop: float = 0.02) -> dict:
    """Chọn tỷ lệ trộn `alpha` tối ưu trên tập kiểm định thật với ràng buộc bảo vệ cả F1 lẫn Recall ban ngày.

    Mỗi phần tử trong `sweep_rows` là một dict có:
        `{"alpha": float, "day_clear_f1": float, "day_clear_recall": float, "night_rain_recall": float}`.
    (Nếu bản ghi không có `day_clear_f1`, dùng `day_clear_recall` làm chỉ số bảo vệ thay thế.)

    Quy tắc:
        1. Dòng gốc (baseline) là dòng có `alpha` nhỏ nhất (thường là `0.0`).
        2. Ngưỡng bảo vệ ban ngày: chỉ số bảo vệ `guard = day_clear_f1` không được tụt quá `max_day_drop`
           so với dòng gốc (`guard + 1e-12 >= base_guard - max_day_drop`), VÀ `day_clear_recall` cũng không tụt quá `max_day_drop`.
        3. Trong các dòng hợp lệ (`eligible`), chọn dòng có `night_rain_recall` lớn nhất; nếu hoà (chênh <= 1e-9),
           ưu tiên `alpha` nhỏ hơn.

    Trả về dict gồm:
        `selected_alpha`, `baseline_day_clear_f1`, `min_allowed_day_clear_f1`,
        `selected_night_rain_recall`, `selected_day_clear_f1`, `selected_day_clear_recall`,
        `eligible_alphas`, `rejected_alphas`.
    """
    if not sweep_rows: raise ValueError("sweep_rows must not be empty")
    rows = sorted(sweep_rows, key=lambda r: float(r["alpha"])); base = rows[0]
    bg = float(base.get("day_clear_f1", base["day_clear_recall"])); br = float(base["day_clear_recall"])
    min_g = bg - max_day_drop
    eligible = [r for r in rows if float(r.get("day_clear_f1", r["day_clear_recall"])) + 1e-12 >= min_g and float(r["day_clear_recall"]) + 1e-12 >= br - max_day_drop]
    if not eligible: eligible = [base]
    best = eligible[0]
    for r in eligible[1:]:
        nr, nb = float(r["night_rain_recall"]), float(best["night_rain_recall"])
        if nr > nb + 1e-9 or (abs(nr - nb) <= 1e-9 and float(r["alpha"]) < float(best["alpha"])): best = r
    return {"selected_alpha": float(best["alpha"]), "baseline_day_clear_f1": bg,
            "min_allowed_day_clear_f1": min_g, "selected_night_rain_recall": float(best["night_rain_recall"]),
            "selected_day_clear_f1": float(best.get("day_clear_f1", best["day_clear_recall"])),
            "selected_day_clear_recall": float(best["day_clear_recall"]),
            "eligible_alphas": [float(r["alpha"]) for r in eligible],
            "rejected_alphas": [float(r["alpha"]) for r in rows if r not in eligible]}


def calibrate_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    slice_ids: np.ndarray,
    max_day_fpr: float = 0.05,
) -> dict:
    """Tìm ngưỡng quyết định `threshold*` trong lưới [0.15, 0.85] (bước 0.05, tức 15 mốc) trên tập kiểm định thật.

    Mục tiêu: tối đa hoá F1 trên lát cắt `night_rain` (mã 3) với ràng buộc tỷ lệ báo động giả ban ngày
    (`FPR = FP / (FP + TN)` trên `day_clear`, mã 0) phải `<= max_day_fpr`.
    Nếu không ngưỡng nào thoả `max_day_fpr`, chọn ngưỡng có `day_clear_fpr` nhỏ nhất.
    Khi hoà F1 đêm mưa (chênh <= 1e-9), ưu tiên ngưỡng gần `0.50` hơn.

    Trả về dict: `{"threshold": float, "night_rain_f1": float, "night_rain_recall": float, "day_clear_fpr": float}`.
    """
    y = np.asarray(y_true).ravel(); p = np.asarray(y_prob, dtype=float).ravel(); s = np.asarray(slice_ids).ravel()
    if not (len(y) == len(p) == len(s)): raise ValueError("input lengths must match")
    thresholds = np.round(np.arange(0.15, 0.851, 0.05), 2); rows = []
    nr = s == 3; day = s == 0
    for t in thresholds:
        pred = p >= t
        tp = int(np.sum(nr & (y == 1) & pred)); fp = int(np.sum(nr & (y == 0) & pred)); fn = int(np.sum(nr & (y == 1) & ~pred))
        f1 = 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.0
        dneg = day & (y == 0); dfp = int(np.sum(dneg & pred)); fpr = dfp/int(dneg.sum()) if dneg.any() else 0.0
        recall = tp/int(np.sum(nr & (y == 1))) if np.any(nr & (y == 1)) else 0.0
        rows.append({"threshold": float(t), "night_rain_f1": f1, "night_rain_recall": recall, "day_clear_fpr": fpr})
    valid = [r for r in rows if r["day_clear_fpr"] <= max_day_fpr]
    if valid:
        best = valid[0]
        for r in valid[1:]:
            if r["night_rain_f1"] > best["night_rain_f1"] + 1e-9 or (abs(r["night_rain_f1"]-best["night_rain_f1"]) <= 1e-9 and abs(r["threshold"]-.5) < abs(best["threshold"]-.5)): best = r
    else: best = min(rows, key=lambda r: (r["day_clear_fpr"], abs(r["threshold"]-.5)))
    return best


def build_v2_recipe(
    real_train_X: np.ndarray,
    real_train_y: np.ndarray,
    real_train_slices: np.ndarray,
    real_val_X: np.ndarray,
    real_val_y: np.ndarray,
    real_val_slices: np.ndarray,
    real_unlabeled_nr: np.ndarray,
    gen_pack: dict,
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
) -> dict:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế trọn gói công thức huấn luyện `det-v2`.

    Bối cảnh thực chiến (không cho sẵn công thức hay tham số cứng):
        Cuối buổi, giảng viên sẽ phát hành gói dữ liệu ẩn (`t4d27-final-eval-pack.zip`) trên GitHub Releases
        chứa các tình huống vận hành khắc nghiệt hơn nhiều so với dữ liệu mẫu (có thể gặp tỷ lệ nhiễu nhãn
        ảo giác cao hơn, dữ liệu sim hỏng nặng hơn, lệch lớp cực đoan, độ rớt cảm biến cao hoặc nhóm ban ngày
        rất nhạy với báo động giả).

    Nhiệm vụ:
        Từ dữ liệu đầu vào (được phép dùng mọi hàm đã viết ở `starter/` và `lib.model.train_detector_head`),
        hãy tự thiết kế chiến lược làm sạch, cân bằng, thích nghi miền, trộn dữ liệu và hiệu chuẩn ngưỡng
        để trả về một bộ tham số mô hình tổng quát tốt trên tập kiểm tra ẩn chưa biết trước:
            `{"w": np.ndarray (D,), "b": float, "threshold": float}`

    Tiêu chí chấm phân bậc liên tục trên gói Release cuối buổi:
        - Tối đa hoá `night_rain` F1 trên tập kiểm tra ẩn,
        - Bảo vệ `day_clear` F1 không tụt quá ngưỡng,
        - Giữ sai số hiệu chuẩn `ECE` thấp (không đoán quá tự tin sai lệch).
    """
    from lib.model import train_detector_head
    from starter.label_trust import filter_label_trust
    from starter.curation import dedup_and_decontaminate
    from starter.sim_adapt import sanitize_sim_pool, estimate_real_gap, apply_targeted_dr
    # Trust-filter generated examples and remove near duplicates against validation and one another.
    gkeep, _ = filter_label_trust(gen_pack)
    gX = np.asarray(gen_pack.get("emb", gen_pack.get("embs", gen_pack.get("embeddings", np.empty((len(gkeep), real_train_X.shape[1]))))), dtype=float)
    gy = np.asarray(gen_pack.get("label", gen_pack.get("labels", np.ones(len(gkeep), dtype=int)))).ravel()
    if len(gX) != len(gkeep): gX = np.zeros((len(gkeep), real_train_X.shape[1]), dtype=float)
    gkeep, _ = dedup_and_decontaminate(gX, gkeep, real_val_X)
    sX, sy, _ = sanitize_sim_pool(sim_embs, sim_labels)
    if len(sX):
        gap = estimate_real_gap(sX, real_unlabeled_nr)
        sX = apply_targeted_dr(sX, gap, seed=17)
    # Use sim data as clean support and generated data only when its feature vectors are supplied.
    SX = np.vstack([sX, gX[gkeep]]) if len(sX) or np.any(gkeep) else np.empty((0, real_train_X.shape[1]))
    sy2 = np.concatenate([sy, gy[gkeep]]) if len(sy) else gy[gkeep]
    if len(SX) and len(sy2) == len(SX):
        best = None
        for alpha in (0.0, 0.15, 0.30, 0.45, 0.60):
            Xm, ym, wm = make_same_budget_mix(real_train_X, real_train_y, SX, sy2, alpha)
            model = train_detector_head(Xm, ym, wm); probs = model.predict_proba(real_val_X)
            from starter.audit import slice_metrics
            metrics = slice_metrics(real_val_y, probs, real_val_slices)
            dc = metrics["per_slice"]["day_clear"]; nr = metrics["per_slice"]["night_rain"]
            row = {"alpha": alpha, "day_clear_f1": dc["f1"], "day_clear_recall": dc["recall"], "night_rain_recall": nr["recall"]}
            if best is None: rows = [row]; best = row
            else: rows.append(row)
        choice = select_mix_ratio(rows, max_day_drop=0.04); alpha = choice["selected_alpha"]
    else: alpha = 0.0
    Xm, ym, wm = make_same_budget_mix(real_train_X, real_train_y, SX, sy2, alpha) if len(SX) and len(sy2)==len(SX) else (np.asarray(real_train_X), np.asarray(real_train_y), np.ones(len(real_train_y)))
    model = train_detector_head(Xm, ym, wm); valp = model.predict_proba(real_val_X)
    calibration = calibrate_decision_threshold(real_val_y, valp, real_val_slices)
    return {"w": model.w, "b": float(model.b), "threshold": float(calibration["threshold"])}
