"""Kiến trúc mô hình MLP phân loại 34 ký hiệu bàn tay tĩnh (Thành viên B).

Đầu vào tuân thủ hợp đồng 63 chiều từ ``src/features.py`` (21 landmarks x 3).
Tầng ``HandGeometryLayer`` được nhúng trực tiếp trong đồ thị TensorFlow/ONNX
để chuẩn hóa góc xoay bàn tay, tính vector đốt ngón và khoảng cách khớp mà
không làm thay đổi hợp đồng đầu vào 63 chiều.
"""

import numpy as np  # [MỚI] Dùng để chuẩn hóa mảng prototypes kiểu float32 cho cổng OOD
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers

# 20 đoạn xương nối 21 điểm mốc MediaPipe Hands
BONE_A = [0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19]
BONE_B = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]

# 14 điểm mốc trọng tâm (cổ tay, 5 đầu ngón, 4 gốc ngón, 4 khớp giữa) -> 91 cặp khoảng cách
KEY_PTS = [0, 4, 8, 12, 16, 20, 5, 9, 13, 17, 6, 10, 14, 18]
PAIR_I = [KEY_PTS[i] for i in range(len(KEY_PTS)) for j in range(i + 1, len(KEY_PTS))]
PAIR_J = [KEY_PTS[j] for i in range(len(KEY_PTS)) for j in range(i + 1, len(KEY_PTS))]

GEOMETRY_FEATURE_DIM = 42 + 40 + len(PAIR_I) + 2 + 21  # 196 đặc trưng


class HandGeometryLayer(layers.Layer):
    """Biến đổi vector 63D (21x3) thành 196 đặc trưng hình học bất biến góc nghiêng."""

    def call(self, x):
        pts = tf.reshape(x, (-1, 21, 3))
        xy = pts[:, :, :2]
        z = pts[:, :, 2]

        # 1. Trục chuẩn cổ tay (0) -> gốc ngón giữa (9) để xoay thẳng bàn tay
        v = xy[:, 9, :] - xy[:, 0, :]
        v_norm = tf.sqrt(tf.reduce_sum(tf.square(v), axis=-1, keepdims=True) + 1e-8)
        u = v / v_norm
        ux, uy = u[:, 0:1], u[:, 1:2]

        xr = -uy * xy[:, :, 0] + ux * xy[:, :, 1]
        yr = -ux * xy[:, :, 0] - uy * xy[:, :, 1]
        rot_xy = tf.stack([xr, yr], axis=-1)              # (batch, 21, 2)
        rot_flat = tf.reshape(rot_xy, (-1, 42))           # 42 chiều

        # 2. 20 vector hướng đơn vị của các đốt ngón tay (40 chiều)
        bones = tf.gather(rot_xy, BONE_B, axis=1) - tf.gather(rot_xy, BONE_A, axis=1)
        bdir = bones / tf.sqrt(tf.reduce_sum(tf.square(bones), axis=-1, keepdims=True) + 1e-8)
        bdir_flat = tf.reshape(bdir, (-1, 40))

        # 3. 91 khoảng cách 2D giữa các đầu ngón và khớp quan trọng
        diffs = tf.gather(rot_xy, PAIR_J, axis=1) - tf.gather(rot_xy, PAIR_I, axis=1)
        pdist = tf.sqrt(tf.reduce_sum(tf.square(diffs), axis=-1) + 1e-8)

        # Ghép tất cả: 42 + 40 + 91 + 1 + 1 + 21 = 196 đặc trưng
        return tf.concat([rot_flat, bdir_flat, pdist, ux, uy, z], axis=-1)

    def compute_output_shape(self, input_shape):
        return (input_shape[0], GEOMETRY_FEATURE_DIM)

    def get_config(self):
        return super().get_config()


class PrototypeOODGateLayer(layers.Layer):  # [MỚI] Cách 2: Cổng kiểm tra OOD theo khoảng cách 196D nhúng thẳng vào đồ thị ONNX
    """Kéo xác suất về phân phối đều 1/C khi vector 196D nằm xa mọi cụm prototype của 34 lớp thật.

    Tính chất toán học: vì w_id = sigmoid((tau - d_min) / T) > 0, phép trộn
    p_final = w_id * p + (1 - w_id) * (1 / C) bảo toàn 100% thứ tự argmax và tổng xác suất = 1,
    nhưng hạ mạnh độ tin cậy (< 0.75) khi gặp bàn tay biến dạng / ký hiệu lạ ở xa phân bố Train.
    """

    def __init__(
        self,
        prototypes,
        threshold: float,
        temperature: float = 0.45,
        num_classes: int = 34,
        **kwargs,
    ):
        super().__init__(**kwargs)
        proto = np.asarray(prototypes, dtype=np.float32)  # [MỚI] Mảng các tâm cụm prototype shape (K, 196) học từ Train
        if proto.ndim != 2 or proto.shape[1] != GEOMETRY_FEATURE_DIM:  # [MỚI] Kiểm tra đúng số chiều 196D của HandGeometryLayer
            raise ValueError(f"prototypes yêu cầu shape (K, {GEOMETRY_FEATURE_DIM}), nhận {proto.shape}")
        if temperature <= 0:  # [MỚI] Tránh chia 0 khi chuẩn hóa độ dốc sigmoid
            raise ValueError(f"temperature phải > 0, nhận {temperature}")
        self._prototypes_np = proto
        self._proto_t_np = np.ascontiguousarray(proto.T)  # [MỚI] Chuyển vị sẵn (196, K) để tính khoảng cách bằng MatMul siêu nhanh trên CPU
        self._proto_sq_np = np.sum(np.square(proto), axis=-1, keepdims=True).T  # [MỚI] Chuẩn bình phương ||p||^2 shape (1, K)
        self.threshold = float(threshold)  # [MỚI] Ngưỡng khoảng cách tau hiệu chuẩn từ Validation (P7-P8)
        self.temperature = float(temperature)  # [MỚI] Độ mượt chuyển tiếp sigmoid quanh ngưỡng tau
        self.num_classes = int(num_classes)  # [MỚI] Số lớp đầu ra (mặc định 34, giữ nguyên hợp đồng)

    def call(self, inputs):
        geom, probs = inputs  # [MỚI] Nhận song song vector hình học 196D và xác suất softmax 34 chiều
        proto_t = tf.constant(self._proto_t_np, dtype=tf.float32)  # [MỚI] Nhúng cứng prototypes thành hằng số trong đồ thị ONNX
        proto_sq = tf.constant(self._proto_sq_np, dtype=tf.float32)  # [MỚI] Nhúng cứng ||p||^2 thành hằng số
        g_sq = tf.reduce_sum(tf.square(geom), axis=-1, keepdims=True)  # [MỚI] Tính ||g||^2 shape (batch, 1)
        dist_sq = tf.maximum(g_sq + proto_sq - 2.0 * tf.matmul(geom, proto_t), 0.0)  # [MỚI] ||g - p||^2 = ||g||^2 + ||p||^2 - 2 g·p^T
        d_min = tf.sqrt(tf.reduce_min(dist_sq, axis=-1, keepdims=True) + 1e-8)  # [MỚI] Khoảng cách Euclidean nhỏ nhất tới 34 lớp thật
        w_id = tf.sigmoid((self.threshold - d_min) / self.temperature)  # [MỚI] Trọng số tin cậy trong phân bố (gần 1 nếu thật, gần 0 nếu OOD xa)
        uniform_val = 1.0 / float(self.num_classes)  # [MỚI] Xác suất phân phối đều 1/34 cho mẫu ngoài phân bố
        return w_id * probs + (1.0 - w_id) * uniform_val  # [MỚI] Trộn mượt về phân phối đều khi d_min vượt ngưỡng tau

    def compute_output_shape(self, input_shape):
        return input_shape[1]  # [MỚI] Giữ nguyên hoàn toàn shape đầu ra (batch, 34)

    def get_config(self):
        cfg = super().get_config()
        cfg.update(
            {
                "prototypes": self._prototypes_np.tolist(),
                "threshold": self.threshold,
                "temperature": self.temperature,
                "num_classes": self.num_classes,
            }
        )
        return cfg


def build_mlp_static(
    input_dim=63,
    num_classes=34,
    learning_rate=1e-3,
    l2_weight=1e-4,
    use_geometry_layer=True,
    loss="sparse_categorical_crossentropy",  # [MỚI] Cho phép dùng categorical_crossentropy khi bật Outlier Exposure + Label Smoothing
):
    """Xây dựng và biên dịch mô hình MLP cho nhận diện ký hiệu bàn tay tĩnh.

    Args:
        input_dim: Số chiều đặc trưng đầu vào (mặc định 63 theo hợp đồng).
        num_classes: Số nhãn phân loại (mặc định 34: 0-9 và A-Y trừ J, Z).
        learning_rate: Tốc độ học ban đầu cho bộ tối ưu Adam.
        l2_weight: Hệ số điều chuẩn L2 giúp hạn chế overfitting giữa các Participant.
        use_geometry_layer: Có bật tầng HandGeometryLayer (yêu cầu input_dim == 63) hay không.
        loss: Hàm mất mát khi biên dịch (mặc định sparse_categorical_crossentropy; dùng categorical_crossentropy với nhãn mềm OOD).
    """
    inp = layers.Input(shape=(input_dim,), dtype="float32", name="landmarks")
    if use_geometry_layer:
        if input_dim != 63:
            raise ValueError(f"HandGeometryLayer yêu cầu input_dim=63, nhận {input_dim}")
        x = HandGeometryLayer(name="hand_geometry")(inp)
    else:
        x = inp

    reg = regularizers.l2(l2_weight)

    x = layers.Dense(256, kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.35)(x)

    x = layers.Dense(128, kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Dense(64, kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.15)(x)

    out = layers.Dense(num_classes, activation="softmax", name="probs")(x)

    model = models.Model(inputs=inp, outputs=out, name="static_gesture_mlp_v2")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=loss,  # [MỚI] Hỗ trợ cả nhãn số nguyên (sparse) và nhãn mềm phân phối (categorical) cho Outlier Exposure
        metrics=["accuracy"],
    )
    return model


def attach_ood_gate(  # [MỚI] Gắn cổng PrototypeOODGateLayer vào mô hình MLP đã huấn luyện trước khi xuất ONNX
    base_model: tf.keras.Model,
    prototypes,
    threshold: float,
    temperature: float = 0.45,
) -> tf.keras.Model:
    """Tạo mô hình suy luận có gắn cổng OOD mà không cần tính lại HandGeometryLayer hai lần."""
    geom_tensor = base_model.get_layer("hand_geometry").output  # [MỚI] Tái sử dụng trực tiếp đầu ra 196D có sẵn trong đồ thị
    probs_tensor = base_model.output  # [MỚI] Đầu ra xác suất 34 lớp từ tầng softmax của MLP
    num_classes = int(probs_tensor.shape[-1])
    gated_probs = PrototypeOODGateLayer(  # [MỚI] Áp dụng cổng khoảng cách OOD ngay trước đầu ra cuối cùng
        prototypes=prototypes,
        threshold=threshold,
        temperature=temperature,
        num_classes=num_classes,
        name="ood_gate",
    )([geom_tensor, probs_tensor])
    return models.Model(
        inputs=base_model.input,
        outputs=gated_probs,
        name=f"{base_model.name}_ood",
    )
