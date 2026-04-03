# -*- coding: utf-8 -*-
import sys
import os
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import (
    QBrush, QPainter, QPen, QPixmap, QKeySequence, QColor, QImage
)
from PyQt5.QtWidgets import (
    QFileDialog, QApplication, QGraphicsScene, QGraphicsView,
    QHBoxLayout, QPushButton, QVBoxLayout, QWidget, QShortcut, QLabel, QMessageBox,
    QProgressBar
)
from skimage import transform, io

# IMPORT SAM
from segment_anything import sam_model_registry, SamPredictor

# ==========================================
# 配置区
# ==========================================
SAM_MODEL_TYPE = "vit_b"
# 确保这里指向你的 MedSAM 权重文件
SAM_CKPT_PATH = r'./medsam_vit_b.pth'

# 冻结随机种子
torch.manual_seed(2023)
torch.cuda.empty_cache()
torch.cuda.manual_seed(2023)
np.random.seed(2023)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# ==============================================================================
# 核心修改：专门为 MedSAM 定制的 Predictor
# ==============================================================================
class MedSamPredictor(SamPredictor):
    """
    强制使用 MedSAM 论文要求的 Min-Max 归一化 (0~1)
    """

    def set_image(self, image: np.ndarray, image_format: str = "RGB") -> None:
        if image_format != "RGB":
            raise ValueError("MedSAM expects RGB images.")

        # 1. 图像缩放 (保持长宽比，最长边变为 1024)
        input_image = self.transform.apply_image(image)
        input_image_torch = torch.as_tensor(input_image, device=self.device)
        input_image_torch = input_image_torch.permute(2, 0, 1).contiguous()[None, :, :, :]

        # 2. 核心：Min-Max 归一化到 [0, 1]
        img_min = torch.min(input_image_torch)
        img_max = torch.max(input_image_torch)
        if img_max > img_min:
            input_image_torch = (input_image_torch - img_min) / (img_max - img_min)
        else:
            input_image_torch = torch.zeros_like(input_image_torch)

        # 3. 填充 (Padding) 到 1024x1024
        h, w = input_image_torch.shape[-2:]
        padh = self.model.image_encoder.img_size - h
        padw = self.model.image_encoder.img_size - w
        input_image_torch = F.pad(input_image_torch, (0, padw, 0, padh))

        # 4. 计算图像特征 (Embedding)
        self.features = self.model.image_encoder(input_image_torch)
        self.is_image_set = True
        self.original_size = image.shape[:2]
        self.input_size = input_image.shape[:2]


# ==========================================
# 模型加载
# ==========================================
print("Loading MedSAM model...")
try:
    sam_model = sam_model_registry[SAM_MODEL_TYPE](checkpoint=SAM_CKPT_PATH)
    sam_model.to(device)
    # 这里强制使用了上面定义的 MedSamPredictor，不再用原生的 SamPredictor
    predictor = MedSamPredictor(sam_model)
    print("MedSAM loaded successfully.")
except Exception as e:
    print(f"CRITICAL ERROR: {e}")
    predictor = None


def np2pixmap(np_img):
    height, width, channel = np_img.shape
    bytesPerLine = 3 * width
    qImg = QImage(np_img.data, width, height, bytesPerLine, QImage.Format_RGB888)
    return QPixmap.fromImage(qImg)


# ==========================================
# 后台工作线程
# ==========================================
class EmbeddingWorker(QThread):
    finished_signal = pyqtSignal()
    error_signal = pyqtSignal(str)

    def __init__(self, image, predictor_instance):
        super().__init__()
        self.image = image
        self.predictor = predictor_instance

    def run(self):
        try:
            if self.predictor is None:
                raise ValueError("Predictor not initialized")
            self.predictor.set_image(self.image)
            self.finished_signal.emit()
        except Exception as e:
            self.error_signal.emit(str(e))


# ==========================================
# 主界面
# ==========================================
class Window(QWidget):
    def __init__(self):
        super().__init__()
        self.image_path = None
        self.img_3c = None
        self.committed_mask = None
        self.current_mask = None

        self.mode = "point"
        self.points_xy = []
        self.labels = []
        self.curr_box = None
        self.is_mouse_down = False
        self.start_pos = (None, None)
        self.rect_item = None
        self.worker = None

        self.setup_ui()
        self.setWindowTitle("MedSAM Dedicated Segmentor")

        self.scene = QGraphicsScene(0, 0, 1024, 1024)
        self.view.setScene(self.scene)
        self.bg_item = None

    def setup_ui(self):
        self.view = QGraphicsView()
        self.view.setRenderHint(QPainter.Antialiasing)

        vbox = QVBoxLayout(self)
        vbox.addWidget(self.view)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setVisible(False)
        vbox.addWidget(self.progress_bar)

        self.info_label = QLabel("Load an image to start.")
        vbox.addWidget(self.info_label)

        hbox = QHBoxLayout()
        self.btn_load = QPushButton("Load Image")
        self.btn_save = QPushButton("Save Result")
        self.btn_point = QPushButton("Point Mode")
        self.btn_box = QPushButton("Box Mode")
        self.btn_finish = QPushButton("Commit Object (Space)")
        self.btn_clear = QPushButton("Clear Current (Esc)")

        hbox.addWidget(self.btn_load)
        hbox.addWidget(self.btn_save)
        hbox.addWidget(self.btn_point)
        hbox.addWidget(self.btn_box)
        hbox.addWidget(self.btn_finish)
        hbox.addWidget(self.btn_clear)
        vbox.addLayout(hbox)
        self.setLayout(vbox)

        self.btn_load.clicked.connect(self.load_image_start)
        self.btn_save.clicked.connect(self.save_mask)
        self.btn_point.clicked.connect(lambda: self.set_mode("point"))
        self.btn_box.clicked.connect(lambda: self.set_mode("box"))
        self.btn_finish.clicked.connect(self.commit_object)
        self.btn_clear.clicked.connect(self.clear_current_interaction)

        QShortcut(QKeySequence("Space"), self).activated.connect(self.commit_object)
        QShortcut(QKeySequence("Esc"), self).activated.connect(self.clear_current_interaction)

    def set_mode(self, mode):
        self.mode = mode
        self.info_label.setText(f"Mode: {mode.upper()}")
        self.view.setDragMode(QGraphicsView.NoDrag)

    def load_image_start(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open", ".", "Images (*.jpg *.png *.tif *.bmp)")
        if not path: return

        try:
            img = io.imread(path)
            if img.ndim == 2: img = np.repeat(img[:, :, None], 3, axis=2)
            if img.shape[2] == 4: img = img[:, :, :3]

            self.img_3c = transform.resize(img, (1024, 1024), order=3, preserve_range=True, anti_aliasing=True).astype(
                np.uint8)
            self.image_path = path

            self.info_label.setText("Calculating MedSAM Embedding... Please wait.")
            self.progress_bar.setVisible(True)
            self.btn_load.setEnabled(False)
            self.view.setEnabled(False)

            self.worker = EmbeddingWorker(self.img_3c, predictor)
            self.worker.finished_signal.connect(self.on_embedding_finished)
            self.worker.error_signal.connect(self.on_embedding_error)
            self.worker.start()

        except Exception as e:
            self.info_label.setText(f"Error reading image: {e}")

    def on_embedding_finished(self):
        self.progress_bar.setVisible(False)
        self.btn_load.setEnabled(True)
        self.view.setEnabled(True)
        self.info_label.setText("Ready. Left Click=FG, Right Click=BG.")

        self.committed_mask = np.zeros((1024, 1024), dtype=np.uint8)
        self.current_mask = np.zeros((1024, 1024), dtype=np.uint8)
        self.clear_current_interaction()
        self._refresh_display()

        self.scene.mousePressEvent = self.mouse_press
        self.scene.mouseMoveEvent = self.mouse_move
        self.scene.mouseReleaseEvent = self.mouse_release

    def on_embedding_error(self, error_msg):
        self.progress_bar.setVisible(False)
        self.btn_load.setEnabled(True)
        self.view.setEnabled(True)
        QMessageBox.critical(self, "Error", f"Failed to calculate embedding:\n{error_msg}")

    def _get_xy(self, ev):
        pos = ev.scenePos()
        x, y = pos.x(), pos.y()
        return max(0, min(1023, x)), max(0, min(1023, y))

    def mouse_press(self, ev):
        try:
            x, y = self._get_xy(ev)
            if self.mode == "point":
                label = 0 if (ev.button() == Qt.RightButton) else 1
                self.points_xy.append([x, y])
                self.labels.append(label)

                color = QColor("green") if label == 1 else QColor("red")
                self.scene.addEllipse(x - 4, y - 4, 8, 8, QPen(color), QBrush(color))
                self.run_inference()

            elif self.mode == "box":
                self.is_mouse_down = True
                self.start_pos = (x, y)
        except Exception as e:
            print(f"Click Error: {e}")

    def mouse_move(self, ev):
        if self.mode == "box" and self.is_mouse_down:
            x, y = self._get_xy(ev)
            if self.rect_item: self.scene.removeItem(self.rect_item)

            sx, sy = self.start_pos
            self.curr_box = [min(sx, x), min(sy, y), max(sx, x), max(sy, y)]
            self.rect_item = self.scene.addRect(*self.curr_box[0:2],
                                                self.curr_box[2] - self.curr_box[0],
                                                self.curr_box[3] - self.curr_box[1],
                                                QPen(QColor("blue")))

    def mouse_release(self, ev):
        if self.mode == "box" and self.is_mouse_down:
            self.is_mouse_down = False
            self.run_inference()

    def run_inference(self):
        if self.img_3c is None: return

        points = np.array(self.points_xy) if self.points_xy else None
        labels = np.array(self.labels) if self.labels else None
        box = np.array(self.curr_box) if self.curr_box else None

        if points is None and box is None: return

        try:
            with torch.no_grad():
                masks, scores, _ = predictor.predict(
                    point_coords=points,
                    point_labels=labels,
                    box=box,
                    multimask_output=True
                )
        except Exception as e:
            print(f"Inference Error: {e}")
            return

        # 恢复到了你最原始的逻辑：
        # 只要是点，强制选最小掩码（防背景）；只要是框，强制选最高分掩码。
        if box is None:
            areas = np.sum(masks, axis=(1, 2))
            best_idx = np.argmin(areas)
            info = "Area (Smallest)"
        else:
            best_idx = np.argmax(scores)
            info = "Score (Highest)"

        self.current_mask = masks[best_idx].astype(np.uint8)
        self.info_label.setText(f"Inference: {info}, IoU: {scores[best_idx]:.3f}")
        self._refresh_display()

    def commit_object(self):
        if self.current_mask is None or np.max(self.current_mask) == 0:
            return
        self.committed_mask = np.maximum(self.committed_mask, self.current_mask * 255)
        self.info_label.setText("Object Committed. Ready for next.")
        self.clear_current_interaction()
        self._refresh_display()

    def clear_current_interaction(self):
        self.points_xy = []
        self.labels = []
        self.curr_box = None
        self.current_mask = np.zeros((1024, 1024), dtype=np.uint8)
        self.scene.clear()
        self.rect_item = None
        self._refresh_display()

    def _refresh_display(self):
        if self.img_3c is None: return
        display_img = self.img_3c.copy()

        if np.max(self.committed_mask) > 0:
            color_mask = np.zeros_like(display_img)
            color_mask[self.committed_mask > 0] = [0, 0, 255]
            display_img = cv2.addWeighted(display_img, 1.0, color_mask, 0.4, 0)

        if self.current_mask is not None and np.max(self.current_mask) > 0:
            color_mask = np.zeros_like(display_img)
            color_mask[self.current_mask > 0] = [255, 0, 0]
            display_img = cv2.addWeighted(display_img, 1.0, color_mask, 0.5, 0)

        pixmap = np2pixmap(display_img)
        self.scene.clear()
        self.bg_item = self.scene.addPixmap(pixmap)

        for pt, label in zip(self.points_xy, self.labels):
            c = QColor("green") if label == 1 else QColor("red")
            self.scene.addEllipse(pt[0] - 4, pt[1] - 4, 8, 8, QPen(c), QBrush(c))

        if self.curr_box:
            bx = self.curr_box
            self.rect_item = self.scene.addRect(bx[0], bx[1], bx[2] - bx[0], bx[3] - bx[1], QPen(QColor("blue")))

    def save_mask(self):
        if not self.image_path: return
        root, ext = os.path.splitext(self.image_path)
        out = f"{root}_medsam_result.png"
        try:
            final = np.maximum(self.committed_mask, self.current_mask * 255)
            io.imsave(out, final)
            QMessageBox.information(self, "Saved", f"Mask saved successfully to:\n{out}")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to save mask:\n{e}")


if __name__ == "__main__":
    # 强制 Linux 软件渲染（防远程崩溃）
    os.environ["LIBGL_ALWAYS_INDIRECT"] = "1"
    os.environ["QT_XCB_GL_INTEGRATION"] = "none"
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling)
    app = QApplication(sys.argv)
    w = Window()
    w.show()
    sys.exit(app.exec_())