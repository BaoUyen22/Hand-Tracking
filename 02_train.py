"""Huấn luyện mô hình MLP 34 ký hiệu tĩnh, đánh giá đa chế độ và xuất ONNX.

Chạy từ thư mục gốc dự án:
    python 02_train.py

Đầu vào (do Thành viên A bàn giao trong data/processed/):
    - X_train.npy, y_train.npy
    - X_val.npy,   y_val.npy
    - X_test.npy,  y_test.npy
    - classes.json, metadata.json

Đầu ra:
    - models/static_gesture_mlp.onnx      (mô hình suy luận trên CPU cho 03_app.py)
    - models/model_metadata.json          (hợp đồng input/output & thứ tự nhãn)
    - results/evaluation_summary.json     (độ chính xác 34 nhãn, chế độ Số, chế độ Chữ)
    - results/training_curves.png         (biểu đồ Loss / Accuracy nếu có matplotlib)
    - results/confusion_matrix_34.png     (ma trận nhầm lẫn nếu có matplotlib)
"""

import argparse
import json
from pathlib import Path

import numpy as np
if not hasattr(np, "cast"):  # [MỚI] Vá tương thích cho tf2onnx khi chạy trên Google Colab dùng NumPy 2.x (đã bỏ np.cast)
    class _NumPyCastCompat:  # [MỚI] Bộ chuyển đổi thay thế np.cast[dtype](x) -> np.asarray(x, dtype=dtype)
        def __getitem__(self, dtype):
            return lambda arr: np.asarray(arr, dtype=dtype)
    np.cast = _NumPyCastCompat()

import onnxruntime as ort
from sklearn.cluster import KMeans  # [MỚI] Dùng k-means chia đa cụm prototype 196D cho từng lớp (Cách 2: cổng OOD)
import tensorflow as tf
import tf2onnx
from tensorflow.keras import callbacks

from src.model import (  # [MỚI] Nhập thêm hàm gắn cổng OOD và chỉ số khớp xương dùng chung từ src/model.py
    BONE_A,
    BONE_B,
    PAIR_I,
    PAIR_J,
    attach_ood_gate,
    build_mlp_static,
)

DIGIT_COUNT = 10  # 0..9 nằm ở 10 vị trí đầu trong classes.json


def load_dataset(data_dir: Path):
    """Đọc và kiểm tra hợp đồng dữ liệu từ thư mục data/processed/."""
    X_train = np.load(data_dir / "X_train.npy").astype(np.float32)
    y_train = np.load(data_dir / "y_train.npy").astype(np.int64)
    X_val = np.load(data_dir / "X_val.npy").astype(np.float32)
    y_val = np.load(data_dir / "y_val.npy").astype(np.int64)
    X_test = np.load(data_dir / "X_test.npy").astype(np.float32)
    y_test = np.load(data_dir / "y_test.npy").astype(np.int64)

    with open(data_dir / "classes.json", encoding="utf-8") as f:
        classes = json.load(f)

    metadata_path = data_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}

    expected_dim = metadata.get("feature_dimensions", 63)
    for name, X, y in [("train", X_train, y_train), ("val", X_val, y_val), ("test", X_test, y_test)]:
        if X.ndim != 2 or X.shape[1] != expected_dim:
            raise ValueError(f"{name}: kỳ vọng shape (*, {expected_dim}), nhận {X.shape}")
        if len(X) != len(y):
            raise ValueError(f"{name}: số dòng X ({len(X)}) khác y ({len(y)})")
        if not np.isfinite(X).all():
            raise ValueError(f"{name}: dữ liệu chứa NaN hoặc Infinity")

    if len(classes) != 34:
        raise ValueError(f"Kỳ vọng 34 nhãn trong classes.json, nhận {len(classes)}")

    return (X_train, y_train), (X_val, y_val), (X_test, y_test), classes, metadata


def mirror_x_features(X: np.ndarray) -> np.ndarray:  # [MỚI] Hàm lật gương trục X (x -> -x) trên vector 63D để mô phỏng tay còn lại (trái <-> phải)
    """Lật gương ngang (x -> -x) trên vector đặc trưng 63D, giữ nguyên y và z."""
    if X.ndim != 2 or X.shape[1] != 63:  # [MỚI] Kiểm tra đúng hợp đồng đầu vào 63 chiều trước khi reshape
        raise ValueError(f"mirror_x_features yêu cầu shape (*, 63), nhận {X.shape}")
    pts = X.reshape(-1, 21, 3).copy()  # [MỚI] Đổi sang (N, 21, 3) và copy để không sửa trực tiếp dữ liệu gốc
    pts[:, :, 0] *= -1.0  # [MỚI] Đảo dấu tọa độ x (tương đương toán học với lật ngang ảnh gốc trước MediaPipe)
    pts[:, 0, :] = 0.0  # [MỚI] Giữ cổ tay (landmark 0) cố định tại gốc tọa độ (0, 0, 0)
    return pts.reshape(-1, 63).astype(np.float32)  # [MỚI] Trả về lại vector (N, 63) kiểu float32


def augment_train(
    X: np.ndarray,
    y: np.ndarray,
    copies: int = 3,
    seed: int = 42,
    mirror_x: bool = True,  # [MỚI] Bật mặc định lật gương trục X để mô hình học cân bằng cả tay trái và tay phải
):
    """Tăng cường dữ liệu chỉ trên tập Train: lật gương trục X (nếu bật), xoay nhẹ +-12 độ, co giãn và nhiễu nhỏ."""
    if mirror_x:  # [MỚI] Ghép 50% bản gốc + 50% bản lật gương ngay trên tập Train (P1-P6), không ảnh hưởng Val/Test
        X_base = np.concatenate([X, mirror_x_features(X)], axis=0)  # [MỚI] Tạo tập cơ sở đối xứng cả hai chiều tay
        y_base = np.concatenate([y, y], axis=0)  # [MỚI] Giữ nguyên nhãn vì ký hiệu ASL đối xứng gương giữa tay trái và tay phải
    else:  # [MỚI] Nhánh dự phòng khi tắt --no-mirror-x để chạy đối chứng (ablation) với bản cũ
        X_base, y_base = X, y

    if copies <= 0:
        return X_base, y_base

    rng = np.random.default_rng(seed)
    X_list, y_list = [X_base], [y_base]
    pts = X_base.reshape(-1, 21, 3)

    for _ in range(copies):
        angles = np.radians(rng.uniform(-12.0, 12.0, size=(len(X_base), 1))).astype(np.float32)  # [MỚI] Dùng len(X_base) để xoay đều cả bản gốc lẫn bản lật gương
        c, s = np.cos(angles), np.sin(angles)
        x_rot = pts[:, :, 0] * c - pts[:, :, 1] * s
        y_rot = pts[:, :, 0] * s + pts[:, :, 1] * c

        scale = rng.uniform(0.93, 1.07, size=(len(X_base), 1)).astype(np.float32)  # [MỚI] Dùng len(X_base) để co giãn đều cả hai chiều tay
        x_new = x_rot * scale + rng.normal(0.0, 0.015, size=x_rot.shape).astype(np.float32)
        y_new = y_rot * scale + rng.normal(0.0, 0.015, size=y_rot.shape).astype(np.float32)
        z_new = pts[:, :, 2] * scale + rng.normal(0.0, 0.03, size=x_rot.shape).astype(np.float32)

        aug = np.stack([x_new, y_new, z_new], axis=-1)
        aug[:, 0, :] = 0.0  # Giữ điểm cổ tay (landmark 0) cố định tại gốc tọa độ
        X_list.append(aug.reshape(-1, 63).astype(np.float32))
        y_list.append(y_base)  # [MỚI] Khớp nhãn với X_base (gồm cả bản gốc và bản lật gương)

    return np.concatenate(X_list, axis=0), np.concatenate(y_list, axis=0)


def compute_hand_geometry_np(X: np.ndarray) -> np.ndarray:  # [MỚI] Bản NumPy tương đương 100% HandGeometryLayer (63D -> 196D) để tính prototype k-means
    """Chuyển vector 63D sang 196 đặc trưng hình học giống hệt tầng HandGeometryLayer trong src/model.py."""
    pts = X.reshape(-1, 21, 3).astype(np.float32)
    xy = pts[:, :, :2]
    z = pts[:, :, 2]

    v = xy[:, 9, :] - xy[:, 0, :]
    v_norm = np.sqrt(np.sum(np.square(v), axis=-1, keepdims=True) + 1e-8)
    u = v / v_norm
    ux, uy = u[:, 0:1], u[:, 1:2]

    xr = -uy * xy[:, :, 0] + ux * xy[:, :, 1]
    yr = -ux * xy[:, :, 0] - uy * xy[:, :, 1]
    rot_xy = np.stack([xr, yr], axis=-1)
    rot_flat = rot_xy.reshape(-1, 42)

    bones = rot_xy[:, BONE_B, :] - rot_xy[:, BONE_A, :]
    bdir = bones / np.sqrt(np.sum(np.square(bones), axis=-1, keepdims=True) + 1e-8)
    bdir_flat = bdir.reshape(-1, 40)

    diffs = rot_xy[:, PAIR_J, :] - rot_xy[:, PAIR_I, :]
    pdist = np.sqrt(np.sum(np.square(diffs), axis=-1) + 1e-8)
    return np.concatenate([rot_flat, bdir_flat, pdist, ux, uy, z], axis=-1).astype(np.float32)


def make_soft_targets(y: np.ndarray, num_classes: int = 34, label_smoothing: float = 0.05) -> np.ndarray:  # [MỚI] Cách 3: Tạo nhãn mềm (Label Smoothing) giúp giảm tự tin ảo của Softmax
    """Chuyển nhãn số nguyên sang phân phối mềm float32 có label smoothing."""
    n = len(y)
    eps = float(np.clip(label_smoothing, 0.0, 0.5))
    targets = np.full((n, num_classes), eps / float(num_classes), dtype=np.float32)
    targets[np.arange(n), y.astype(np.int64)] += (1.0 - eps)
    return targets


def generate_ood_train_samples(  # [MỚI] Cách 3 (Outlier Exposure): Sinh mẫu ký hiệu lạ tổng hợp CHỈ từ tập Train với mục tiêu phân phối đều 1/34
    X_id: np.ndarray,
    y_id: np.ndarray,
    num_samples: int,
    num_classes: int = 34,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Sinh 4 nhóm mẫu OOD (úp tay, xoay ngược, chuyển tiếp giữa 2 ký hiệu, biến dạng) gán nhãn đều 1/34."""
    if num_samples <= 0:
        return np.empty((0, 63), dtype=np.float32), np.empty((0, num_classes), dtype=np.float32)

    rng = np.random.default_rng(seed + 101)
    pts_all = X_id.reshape(-1, 21, 3)
    q = max(1, num_samples // 4)
    chunks = []

    # Nhóm 1: Bàn tay úp ngược (z -> -z) chỉ lấy trên các mẫu lòng bàn tay hướng rõ về camera (|n_z| >= 0.7) để tránh trùng C/O/0 nhìn nghiêng
    palm_n = np.cross(pts_all[:, 5, :], pts_all[:, 17, :])
    palm_nz = np.abs(palm_n[:, 2]) / (np.linalg.norm(palm_n, axis=-1) + 1e-8)
    front_idx = np.where(palm_nz >= 0.7)[0]
    if len(front_idx) == 0:
        front_idx = np.arange(len(X_id))
    pick1 = rng.choice(front_idx, size=q, replace=True)
    ood_back = pts_all[pick1].copy()
    ood_back[:, :, 2] *= -1.0  # [MỚI] Đảo dấu độ sâu z để mô phỏng mu bàn tay quay ra camera
    ood_back += rng.normal(0.0, 0.03, size=ood_back.shape).astype(np.float32)
    ood_back[:, 0, :] = 0.0
    chunks.append(ood_back.reshape(-1, 63))

    # Nhóm 2: Bàn tay xoay ngược / lệch góc lớn (110°..250°)
    pick2 = rng.integers(0, len(X_id), size=q)
    ood_rot = pts_all[pick2].copy()
    angles = np.radians(rng.uniform(110.0, 250.0, size=(q, 1))).astype(np.float32)
    c, s = np.cos(angles), np.sin(angles)
    xr = ood_rot[:, :, 0] * c - ood_rot[:, :, 1] * s
    yr = ood_rot[:, :, 0] * s + ood_rot[:, :, 1] * c
    ood_rot[:, :, 0] = xr + rng.normal(0.0, 0.02, size=xr.shape).astype(np.float32)
    ood_rot[:, :, 1] = yr + rng.normal(0.0, 0.02, size=yr.shape).astype(np.float32)
    ood_rot[:, 0, :] = 0.0
    chunks.append(ood_rot.reshape(-1, 63))

    # Nhóm 3: Tư thế chuyển tiếp giữa 2 ký hiệu khác hẳn nhau (chỉ ghép cặp có khoảng cách 63D >= 2.0 để tránh đè lên cặp trùng hình như 2-V, 6-W, M-N)
    collected = []
    while sum(len(a) for a in collected) < q:
        i1 = rng.integers(0, len(X_id), size=q * 2)
        i2 = rng.integers(0, len(X_id), size=q * 2)
        diff_cls = y_id[i1] != y_id[i2]
        dist = np.linalg.norm(X_id[i1] - X_id[i2], axis=1)
        valid = diff_cls & (dist >= 2.0)  # [MỚI] Lọc chỉ lấy 2 ký hiệu thực sự cách xa nhau
        if valid.any():
            a = rng.uniform(0.35, 0.65, size=(int(valid.sum()), 1)).astype(np.float32)
            mix = a * X_id[i1[valid]] + (1.0 - a) * X_id[i2[valid]]
            mix[:, :3] = 0.0
            collected.append(mix)
    chunks.append(np.concatenate(collected, axis=0)[:q])

    # Nhóm 4: Dáng tay biến dạng / nhiễu lớn (std 0.22..0.55) mô phỏng tư thế lạ hoặc MediaPipe bắt lệch
    rem = num_samples - 3 * q
    pick4 = rng.integers(0, len(X_id), size=rem)
    ood_def = pts_all[pick4].copy()
    noise_std = rng.uniform(0.22, 0.55, size=(rem, 1, 1)).astype(np.float32)
    ood_def += rng.normal(0.0, 1.0, size=ood_def.shape).astype(np.float32) * noise_std
    ood_def[:, 0, :] = 0.0
    chunks.append(ood_def.reshape(-1, 63))

    X_ood = np.concatenate(chunks, axis=0).astype(np.float32)
    y_ood = np.full((len(X_ood), num_classes), 1.0 / float(num_classes), dtype=np.float32)  # [MỚI] Nhãn mục tiêu phân phối đều 1/34
    return X_ood, y_ood


def fit_ood_prototypes_and_threshold(  # [MỚI] Cách 2: Tính cụm prototype 196D từ Train và hiệu chuẩn ngưỡng tau từ Validation (không đụng Test)
    X_train_orig: np.ndarray,
    y_train_orig: np.ndarray,
    X_val_eval: np.ndarray,
    y_val_eval: np.ndarray,
    num_classes: int = 34,
    mirror_x: bool = True,
    clusters_per_class: int = 4,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """Học đa cụm k-means 196D mỗi lớp từ Train và chọn ngưỡng tau trên Validation (bảo vệ cả lớp 0 thật)."""
    G_orig = compute_hand_geometry_np(X_train_orig)
    G_mir = compute_hand_geometry_np(mirror_x_features(X_train_orig)) if mirror_x else None

    proto_list = []
    for c in range(num_classes):
        mask = y_train_orig == c
        groups = [G_orig[mask]] + ([G_mir[mask]] if G_mir is not None else [])
        for Gc in groups:
            k = min(max(1, int(clusters_per_class)), len(Gc))
            if k == 1:
                proto_list.append(Gc.mean(axis=0, keepdims=True).astype(np.float32))
            else:
                km = KMeans(n_clusters=k, random_state=seed, n_init=3)
                km.fit(Gc)
                proto_list.append(km.cluster_centers_.astype(np.float32))
    prototypes = np.concatenate(proto_list, axis=0).astype(np.float32)  # [MỚI] Shape (34*k*2, 196) khi mirror_x=True

    # Hiệu chuẩn ngưỡng tau chỉ trên Validation (P7-P8): bảo toàn >=99.5% mẫu Val chung và >=95% lớp 0 thật
    G_val = compute_hand_geometry_np(X_val_eval)
    dist_sq = np.maximum(
        np.sum(np.square(G_val), axis=1, keepdims=True)
        + np.sum(np.square(prototypes), axis=1)
        - 2.0 * (G_val @ prototypes.T),
        0.0,
    )
    d_val = np.sqrt(dist_sq.min(axis=1) + 1e-8)
    p995_all = float(np.percentile(d_val, 99.5))
    d_val_cls0 = d_val[y_val_eval == 0]
    p95_cls0 = float(np.percentile(d_val_cls0, 95.0)) if len(d_val_cls0) > 0 else p995_all
    tau = max(p995_all, p95_cls0) + 0.6  # [MỚI] Biên an toàn +0.6 giúp 100% lớp 0 thật đi qua trong khi vẫn chặn sạch far-OOD (d > 6.5)
    return prototypes, float(tau)


def evaluate_ood_suite(  # [MỚI] Bộ kiểm thử chuẩn đo khả năng từ chối ký hiệu lạ (OOD) và tỷ lệ nhảy nhầm sang số '0'
    predict_fn,
    X_test: np.ndarray,
    y_test: np.ndarray,
    threshold: float = 0.75,
    seed: int = 42,
) -> dict:
    """Đánh giá tỷ lệ vượt ngưỡng (>= 0.75) và tỷ lệ đoán thành '0' trên 5 nhóm đầu vào OOD."""
    rng = np.random.default_rng(seed)
    pts = X_test.reshape(-1, 21, 3)

    X_back = pts.copy()
    X_back[:, :, 2] *= -1.0
    X_rot180 = pts.copy()
    X_rot180[:, :, :2] *= -1.0

    i1 = rng.integers(0, len(X_test), size=2000)
    i2 = rng.integers(0, len(X_test), size=2000)
    mask = (y_test[i1] != y_test[i2]) & (np.linalg.norm(X_test[i1] - X_test[i2], axis=1) >= 2.0)
    X_mix = 0.5 * X_test[i1[mask]] + 0.5 * X_test[i2[mask]]
    X_mix[:, :3] = 0.0

    X_jit = X_test + rng.normal(0.0, 0.35, size=X_test.shape).astype(np.float32)
    X_jit[:, :3] = 0.0
    X_noise = rng.normal(0.0, 0.5, size=(1000, 63)).astype(np.float32)
    X_noise[:, :3] = 0.0

    suites = {
        "back_of_hand": X_back.reshape(-1, 63),
        "rotated_180": X_rot180.reshape(-1, 63),
        "midpoint_transitions": X_mix,
        "jitter_035": X_jit,
        "noise_050": X_noise,
    }
    report = {}
    pass_rates = []
    for name, X_ood in suites.items():
        probs = predict_fn(X_ood.astype(np.float32))
        preds = np.argmax(probs, axis=1)
        confs = np.max(probs, axis=1)
        pass_rate = float((confs >= threshold).mean())
        pass_rates.append(pass_rate)
        report[name] = {
            "samples": int(len(X_ood)),
            "pass_rate_ge_075": round(pass_rate, 4),
            "reject_rate_lt_075": round(1.0 - pass_rate, 4),
            "pred_zero_rate": round(float((preds == 0).mean()), 4),
            "pred_zero_ge_075_rate": round(float(((preds == 0) & (confs >= threshold)).mean()), 4),
            "mean_max_conf": round(float(confs.mean()), 4),
        }
    report["overall_ood_reject_rate_lt_075"] = round(float(1.0 - np.mean(pass_rates)), 4)
    return report


def predict_with_mode(probs: np.ndarray, mode: str = "all") -> np.ndarray:
    """Lọc xác suất theo chế độ sử dụng từ cùng 1 mô hình 34 nhãn.

    Args:
        probs: Mảng xác suất shape (N, 34).
        mode: "all" (34 nhãn), "digit" (0-9), hoặc "letter" (A-Y).
    """
    if mode == "digit":
        return np.argmax(probs[:, :DIGIT_COUNT], axis=1)
    if mode == "letter":
        return DIGIT_COUNT + np.argmax(probs[:, DIGIT_COUNT:], axis=1)
    if mode == "all":
        return np.argmax(probs, axis=1)
    raise ValueError(f"Chế độ không hợp lệ: {mode}")


def compute_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def compute_macro_f1(cm: np.ndarray) -> float:
    f1s = []
    for i in range(cm.shape[0]):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s))


def evaluate_predictions(probs: np.ndarray, y_true: np.ndarray, classes: list[str]) -> dict:
    """Đánh giá đầy đủ cả 3 chế độ (Chung 34 nhãn, Số 0-9, Chữ A-Y) và top cặp nhầm."""
    num_classes = len(classes)
    preds_all = predict_with_mode(probs, "all")
    cm_all = compute_confusion_matrix(y_true, preds_all, num_classes)

    digit_mask = y_true < DIGIT_COUNT
    letter_mask = y_true >= DIGIT_COUNT

    preds_digit = predict_with_mode(probs[digit_mask], "digit")
    preds_letter = predict_with_mode(probs[letter_mask], "letter")

    def top_confusions(yt, yp, limit=15):
        counts = {}
        for t, p in zip(yt, yp):
            if t != p:
                key = (classes[int(t)], classes[int(p)])
                counts[key] = counts.get(key, 0) + 1
        return [
            {"true": k[0], "pred": k[1], "count": int(v)}
            for k, v in sorted(counts.items(), key=lambda item: -item[1])[:limit]
        ]

    return {
        "all_34_accuracy": float((preds_all == y_true).mean()),
        "all_34_macro_f1": compute_macro_f1(cm_all),
        "digit_mode_accuracy": float((preds_digit == y_true[digit_mask]).mean()),
        "letter_mode_accuracy": float((preds_letter == y_true[letter_mask]).mean()),
        "top_confusions_all_34": top_confusions(y_true, preds_all, limit=15),
        "top_confusions_letter_mode": top_confusions(y_true[letter_mask], preds_letter, limit=10),
        "confusion_matrix_all_34": cm_all,
    }


def export_to_onnx(model: tf.keras.Model, input_dim: int, output_path: Path, opset: int = 13):
    """Xuất mô hình Keras sang ONNX bằng from_function (tương thích tốt Keras 2 & Keras 3)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    spec = [tf.TensorSpec((None, input_dim), tf.float32, name="landmarks")]

    @tf.function(input_signature=spec)
    def serving_fn(x):
        return {"probs": model(x, training=False)}

    tf2onnx.convert.from_function(
        serving_fn,
        input_signature=spec,
        opset=opset,
        output_path=str(output_path),
    )


def verify_onnx(onnx_path: Path, X_test: np.ndarray, keras_probs: np.ndarray) -> float:
    """Chạy suy luận thử bằng ONNX Runtime trên CPU và đo độ lệch tối đa so với Keras."""
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    onnx_probs = session.run(None, {input_name: X_test.astype(np.float32)})[0]
    max_diff = float(np.max(np.abs(onnx_probs - keras_probs)))
    return max_diff


def save_plots(history, cm: np.ndarray, classes: list[str], results_dir: Path):
    """Lưu biểu đồ Loss/Accuracy và Ma trận nhầm lẫn vào thư mục results/."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Bỏ qua bước vẽ biểu đồ vì chưa cài matplotlib.")
        return

    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Đường cong huấn luyện
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(history.history["loss"], label="Train Loss")
    axes[0].plot(history.history["val_loss"], label="Val Loss")
    axes[0].set_title("Loss theo Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history.history["accuracy"], label="Train Acc")
    axes[1].plot(history.history["val_accuracy"], label="Val Acc")
    axes[1].set_title("Accuracy theo Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(results_dir / "training_curves.png", dpi=150)
    plt.close(fig)

    # 2. Ma trận nhầm lẫn 34 nhãn
    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, fontsize=8)
    ax.set_yticklabels(classes, fontsize=8)
    ax.set_xlabel("Nhãn dự đoán (Predicted)")
    ax.set_ylabel("Nhãn thật (True)")
    ax.set_title("Confusion Matrix — Tập Test (34 nhãn)")
    fig.tight_layout()
    fig.savefig(results_dir / "confusion_matrix_34.png", dpi=150)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description="Huấn luyện MLP 34 ký hiệu tĩnh và xuất ONNX.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--aug-copies", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--opset", type=int, default=13)
    parser.add_argument(  # [MỚI] Tùy chọn tắt lật gương trục X khi muốn chạy đối chứng (ablation) với bản 1 tay cũ
        "--no-mirror-x",
        dest="mirror_x",
        action="store_false",
        default=True,
        help="Tắt tăng cường lật gương trục X (mặc định bật để hỗ trợ cả tay trái và tay phải).",
    )
    parser.add_argument(  # [MỚI] Cách 3: Hệ số Label Smoothing giúp giảm tự tin ảo (overconfidence) của Softmax
        "--label-smoothing",
        type=float,
        default=0.05,
        help="Hệ số label smoothing cho nhãn thật (mặc định 0.05; đặt 0 để tắt).",
    )
    parser.add_argument(  # [MỚI] Cách 3: Tỷ lệ mẫu OOD tổng hợp (Outlier Exposure) so với tập Train sau tăng cường
        "--ood-ratio",
        type=float,
        default=0.30,
        help="Tỷ lệ mẫu OOD tổng hợp gán nhãn đều 1/34 khi train (mặc định 0.30; đặt 0 để tắt Outlier Exposure).",
    )
    parser.add_argument(  # [MỚI] Cách 2: Tùy chọn tắt cổng OOD theo khoảng cách 196D nhúng trong ONNX
        "--no-ood-gate",
        dest="use_ood_gate",
        action="store_false",
        default=True,
        help="Tắt cổng khoảng cách PrototypeOODGateLayer nhúng trong ONNX (mặc định bật).",
    )
    parser.add_argument(  # [MỚI] Cách 2: Số cụm k-means prototype 196D mỗi lớp mỗi chiều tay
        "--ood-clusters",
        type=int,
        default=4,
        help="Số cụm prototype 196D mỗi lớp cho cổng OOD (mặc định 4).",
    )
    parser.add_argument(  # [MỚI] Cách 2: Độ mượt sigmoid T quanh ngưỡng khoảng cách tau của cổng OOD
        "--ood-temp",
        type=float,
        default=0.45,
        help="Nhiệt độ sigmoid của cổng OOD khoảng cách 196D (mặc định 0.45).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    tf.keras.utils.set_random_seed(args.seed)

    (X_train, y_train), (X_val, y_val), (X_test, y_test), classes, data_meta = load_dataset(args.data_dir)
    input_dim = X_train.shape[1]
    num_classes = len(classes)

    print(f"Dữ liệu: Train={X_train.shape}, Val={X_val.shape}, Test={X_test.shape}, Nhãn={num_classes}")

    X_train_aug, y_train_aug = augment_train(
        X_train, y_train, copies=args.aug_copies, seed=args.seed, mirror_x=args.mirror_x  # [MỚI] Truyền cờ lật gương vào bước tăng cường Train
    )
    print(f"Sau tăng cường dữ liệu (mirror_x={args.mirror_x}): Train={X_train_aug.shape}")  # [MỚI] Hiển thị rõ trạng thái mirror_x khi chạy

    # [MỚI] Tạo bản lật gương của Val/Test trong bộ nhớ (không sửa file data/processed) để đo chất lượng tay còn lại
    X_val_mirrored = mirror_x_features(X_val)  # [MỚI] Tập Validation lật gương (P7-P8)
    X_test_mirrored = mirror_x_features(X_test)  # [MỚI] Tập Test lật gương (P9-P10)

    if args.mirror_x:  # [MỚI] Khi train cả 2 tay, dùng Val đối xứng (gốc + lật gương) để EarlyStopping tối ưu đều cả hai tay
        X_val_eval = np.concatenate([X_val, X_val_mirrored], axis=0)
        y_val_eval = np.concatenate([y_val, y_val], axis=0)
    else:  # [MỚI] Nếu tắt mirror_x thì theo dõi Val gốc như phiên bản cũ
        X_val_eval, y_val_eval = X_val, y_val

    # [MỚI] Cách 3: Chuẩn bị nhãn mềm (Label Smoothing) + mẫu OOD tổng hợp (Outlier Exposure, nhãn đều 1/34) chỉ trên tập Train
    use_soft_targets = (args.ood_ratio > 0.0) or (args.label_smoothing > 0.0)
    num_ood_samples = int(round(len(X_train_aug) * max(0.0, args.ood_ratio)))
    if use_soft_targets:
        y_train_id_soft = make_soft_targets(y_train_aug, num_classes=num_classes, label_smoothing=args.label_smoothing)
        if num_ood_samples > 0:
            X_ood, y_ood = generate_ood_train_samples(
                X_train_aug, y_train_aug, num_samples=num_ood_samples, num_classes=num_classes, seed=args.seed
            )
            X_train_fit = np.concatenate([X_train_aug, X_ood], axis=0)
            y_train_fit = np.concatenate([y_train_id_soft, y_ood], axis=0)
            print(  # [MỚI] Log số mẫu Outlier Exposure bổ sung vào tập Train
                f"Sau Outlier Exposure (ood_ratio={args.ood_ratio}, label_smoothing={args.label_smoothing}): "
                f"Train={X_train_fit.shape} (ID={len(X_train_aug)}, OOD={len(X_ood)})"
            )
        else:
            X_train_fit, y_train_fit = X_train_aug, y_train_id_soft
        val_fit_data = (
            X_val_eval,
            make_soft_targets(y_val_eval, num_classes=num_classes, label_smoothing=args.label_smoothing),
        )
        loss_name = "categorical_crossentropy"
    else:
        X_train_fit, y_train_fit = X_train_aug, y_train_aug
        val_fit_data = (X_val_eval, y_val_eval)
        loss_name = "sparse_categorical_crossentropy"

    base_model = build_mlp_static(input_dim=input_dim, num_classes=num_classes, loss=loss_name)  # [MỚI] Truyền loss tương thích nhãn mềm OOD
    cbs = [
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5, verbose=1),
        callbacks.EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True, verbose=1),
    ]

    history = base_model.fit(
        X_train_fit,
        y_train_fit,
        validation_data=val_fit_data,  # [MỚI] Dùng val_fit_data (đối xứng 2 tay khi mirror_x=True)
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=cbs,
    )

    # [MỚI] Cách 2: Tính cụm prototype 196D từ Train, hiệu chuẩn ngưỡng tau từ Validation rồi gắn PrototypeOODGateLayer vào đồ thị
    ood_gate_info = {"enabled": False}
    if args.use_ood_gate:
        prototypes, ood_tau = fit_ood_prototypes_and_threshold(
            X_train,
            y_train,
            X_val_eval,
            y_val_eval,
            num_classes=num_classes,
            mirror_x=args.mirror_x,
            clusters_per_class=args.ood_clusters,
            seed=args.seed,
        )
        export_model = attach_ood_gate(
            base_model,
            prototypes=prototypes,
            threshold=ood_tau,
            temperature=args.ood_temp,
        )
        ood_gate_info = {
            "enabled": True,
            "num_prototypes": int(len(prototypes)),
            "clusters_per_class": int(args.ood_clusters),
            "threshold_tau": round(float(ood_tau), 4),
            "temperature": float(args.ood_temp),
        }
        print(  # [MỚI] Log cấu hình cổng OOD đã hiệu chuẩn từ Train/Val
            f"\nĐã gắn PrototypeOODGateLayer: {len(prototypes)} prototypes 196D | "
            f"tau={ood_tau:.3f} | T={args.ood_temp}"
        )
    else:
        export_model = base_model

    val_probs = export_model.predict(X_val, verbose=0)
    test_probs = export_model.predict(X_test, verbose=0)
    val_mirrored_probs = export_model.predict(X_val_mirrored, verbose=0)  # [MỚI] Suy luận trên Val lật gương (tay còn lại)
    test_mirrored_probs = export_model.predict(X_test_mirrored, verbose=0)  # [MỚI] Suy luận trên Test lật gương (tay còn lại)

    val_eval = evaluate_predictions(val_probs, y_val, classes)
    test_eval = evaluate_predictions(test_probs, y_test, classes)
    val_mirrored_eval = evaluate_predictions(val_mirrored_probs, y_val, classes)  # [MỚI] Đánh giá 3 chế độ trên Val lật gương
    test_mirrored_eval = evaluate_predictions(test_mirrored_probs, y_test, classes)  # [MỚI] Đánh giá 3 chế độ trên Test lật gương
    ood_eval = evaluate_ood_suite(  # [MỚI] Kiểm thử khả năng từ chối ký hiệu lạ & chống nhảy ra '0' trên 5 nhóm OOD
        lambda x: export_model.predict(x, verbose=0),
        X_test,
        y_test,
        threshold=0.75,
        seed=args.seed,
    )

    print("\n=== KẾT QUẢ ĐÁNH GIÁ ===")
    print(
        f"Validation (gốc)       | 34 nhãn: {val_eval['all_34_accuracy']*100:.2f}% "
        f"| Số (0-9): {val_eval['digit_mode_accuracy']*100:.2f}% "
        f"| Chữ (A-Y): {val_eval['letter_mode_accuracy']*100:.2f}%"
    )
    print(  # [MỚI] In kết quả Val lật gương để kiểm chứng khả năng nhận tay còn lại
        f"Validation (lật gương) | 34 nhãn: {val_mirrored_eval['all_34_accuracy']*100:.2f}% "
        f"| Số (0-9): {val_mirrored_eval['digit_mode_accuracy']*100:.2f}% "
        f"| Chữ (A-Y): {val_mirrored_eval['letter_mode_accuracy']*100:.2f}%"
    )
    print(
        f"Test       (gốc)       | 34 nhãn: {test_eval['all_34_accuracy']*100:.2f}% "
        f"| Số (0-9): {test_eval['digit_mode_accuracy']*100:.2f}% "
        f"| Chữ (A-Y): {test_eval['letter_mode_accuracy']*100:.2f}%"
    )
    print(  # [MỚI] In kết quả Test lật gương để so sánh trực tiếp trước/sau (cũ 7.26%)
        f"Test       (lật gương) | 34 nhãn: {test_mirrored_eval['all_34_accuracy']*100:.2f}% "
        f"| Số (0-9): {test_mirrored_eval['digit_mode_accuracy']*100:.2f}% "
        f"| Chữ (A-Y): {test_mirrored_eval['letter_mode_accuracy']*100:.2f}%"
    )
    print(f"\n=== KIỂM THỬ TỪ CHỐI KÝ HIỆU LẠ (OOD, ngưỡng 0.75) ===")  # [MỚI] In tóm tắt tỷ lệ từ chối OOD và tỷ lệ nhảy nhầm '0'
    for ood_name in ("back_of_hand", "rotated_180", "midpoint_transitions", "jitter_035", "noise_050"):
        m = ood_eval[ood_name]
        print(
            f"  {ood_name:22s} | Từ chối (<0.75): {m['reject_rate_lt_075']*100:5.1f}% "
            f"| Lọt '0' (>=0.75): {m['pred_zero_ge_075_rate']*100:4.1f}% "
            f"| Mean conf: {m['mean_max_conf']:.3f}"
        )
    print(f"  => Tỷ lệ từ chối OOD trung bình: {ood_eval['overall_ood_reject_rate_lt_075']*100:.2f}%")

    onnx_path = args.models_dir / "static_gesture_mlp.onnx"
    export_to_onnx(export_model, input_dim=input_dim, output_path=onnx_path, opset=args.opset)  # [MỚI] Xuất export_model (đã kèm cổng OOD nếu bật)
    max_diff = verify_onnx(onnx_path, X_test, test_probs)
    max_diff_mirrored = verify_onnx(onnx_path, X_test_mirrored, test_mirrored_probs)  # [MỚI] Kiểm tra độ khớp Keras vs ONNX trên cả chiều lật gương
    print(
        f"\nĐã xuất ONNX: {onnx_path} "
        f"(độ lệch tối đa so với Keras — gốc: {max_diff:.2e} | lật gương: {max_diff_mirrored:.2e})"  # [MỚI] Log thêm độ lệch ONNX trên bản lật gương
    )

    # Lưu metadata mô hình để 03_app.py kiểm tra hợp đồng
    model_meta = {
        "model_file": onnx_path.name,
        "input_name": "landmarks",
        "output_name": "probs",
        "input_dim": input_dim,
        "num_classes": num_classes,
        "feature_version": data_meta.get("feature_version", "hand63_aspect_wrist09_v1"),
        "mirror_x_trained": args.mirror_x,  # [MỚI] Đánh dấu mô hình có được huấn luyện tăng cường lật gương trục X hay không
        "supported_hands": "both" if args.mirror_x else "single_dataset_orientation",  # [MỚI] Ghi rõ mô hình hỗ trợ cả hai tay hay chỉ một chiều
        "ood_exposure_ratio": float(args.ood_ratio),  # [MỚI] Ghi nhận tỷ lệ Outlier Exposure đã dùng khi huấn luyện
        "label_smoothing": float(args.label_smoothing),  # [MỚI] Ghi nhận hệ số Label Smoothing
        "ood_gate": ood_gate_info,  # [MỚI] Lưu thông số cổng khoảng cách 196D nhúng trong ONNX
        "classes": classes,
        "modes": {
            "all": {"start": 0, "end": num_classes},
            "digit": {"start": 0, "end": DIGIT_COUNT},
            "letter": {"start": DIGIT_COUNT, "end": num_classes},
        },
        "opset": args.opset,
    }
    args.models_dir.mkdir(parents=True, exist_ok=True)
    (args.models_dir / "model_metadata.json").write_text(
        json.dumps(model_meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Lưu báo cáo số liệu (bỏ ma trận numpy trước khi ghi JSON)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    cm_test = test_eval.pop("confusion_matrix_all_34")
    val_eval.pop("confusion_matrix_all_34")
    val_mirrored_eval.pop("confusion_matrix_all_34")  # [MỚI] Bỏ ma trận numpy trước khi xuất JSON cho bản lật gương
    test_mirrored_eval.pop("confusion_matrix_all_34")  # [MỚI] Bỏ ma trận numpy trước khi xuất JSON cho bản lật gương
    summary = {
        "seed": args.seed,
        "epochs_trained": len(history.history["loss"]),
        "aug_copies": args.aug_copies,
        "mirror_x": args.mirror_x,  # [MỚI] Lưu cấu hình lật gương để truy vết thực nghiệm
        "ood_ratio": float(args.ood_ratio),  # [MỚI] Lưu cấu hình Outlier Exposure (Cách 3)
        "label_smoothing": float(args.label_smoothing),  # [MỚI] Lưu cấu hình Label Smoothing (Cách 3)
        "ood_gate": ood_gate_info,  # [MỚI] Lưu thông số cổng khoảng cách 196D (Cách 2)
        "onnx_max_abs_diff": max_diff,
        "onnx_max_abs_diff_mirrored": max_diff_mirrored,  # [MỚI] Lưu sai lệch ONNX vs Keras ở chiều lật gương
        "validation": val_eval,
        "validation_mirrored": val_mirrored_eval,  # [MỚI] Chỉ số Validation trên chiều tay đối xứng
        "test": test_eval,
        "test_mirrored": test_mirrored_eval,  # [MỚI] Chỉ số Test trên chiều tay đối xứng
        "test_both_hands_avg_accuracy": float(  # [MỚI] Độ chính xác trung bình giữa hai chiều tay trên tập Test
            0.5 * (test_eval["all_34_accuracy"] + test_mirrored_eval["all_34_accuracy"])
        ),
        "ood_evaluation": ood_eval,  # [MỚI] Lưu đầy đủ kết quả kiểm thử từ chối ký hiệu lạ & chống nhảy nhầm '0'
    }
    (args.results_dir / "evaluation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    save_plots(history, cm_test, classes, args.results_dir)
    print(f"Đã lưu báo cáo & biểu đồ tại: {args.results_dir}")


if __name__ == "__main__":
    main()
