"""Kinalive - aplikasi all-in-one Fullbody + Voice Changer.

Satu jendela untuk:
  - ubah bentuk tubuh realtime (MediaPipe pose + segmentasi + warp),
  - ganti wajah realtime (tracking MediaPipe + InSwapper async DirectML),
  - ubah suara realtime (VCClient/RVC via kinalive_realtime),
  - pratinjau langsung dan kirim live RTMP lewat FFmpeg tanpa OBS.

Jalankan dengan venv FaceLive:
    facelive\\venv\\Scripts\\python.exe tools\\kinalive_app.py
atau klik dua kali Mulai-Kinalive.cmd.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFileDialog, QFormLayout, QFrame,
    QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QPlainTextEdit,
    QPushButton, QScrollArea, QSizePolicy, QSlider, QSpinBox, QSplitter,
    QTabWidget, QVBoxLayout, QWidget,
)

TOOLS_DIR = Path(__file__).resolve().parent
ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from kinalive_face import DEFAULT_FACE, FACE_LANDMARKER_MODEL  # noqa: E402
from kinalive_stream import RtmpStreamer, find_ffmpeg  # noqa: E402
from kinalive_visual import VisualPipeline, list_camera_devices  # noqa: E402
from kinalive_voice import VoiceService  # noqa: E402

APP_NAME = "Kinalive"
DEFAULT_AUDIO_DEVICE = "CABLE Output (VB-Audio Virtual Cable)"
RESOLUTIONS = [
    ("640x480 (cepat)", 640, 480),
    ("1280x720 (seimbang)", 1280, 720),
    ("1920x1080 (berat)", 1920, 1080),
]
STREAM_SIZES = [
    ("Sesuai kamera", "camera"),
    ("720x1280 - 9:16 (disarankan)", (720, 1280)),
    ("1080x1920 - 9:16", (1080, 1920)),
]

DEFAULT_SETTINGS = {
    "camera_index": 0,
    "camera_name": "",
    "capture_width": 640,
    "capture_height": 480,
    "mirror": True,
    "enhance": True,
    "face_swap": True,
    "face_path": str(DEFAULT_FACE) if DEFAULT_FACE.is_file() else "",
    "hair_swap": True,
    "hair_strength": 100,
    "reshape_enabled": True,
    "waist": 30,
    "arms": 15,
    "legs": 12,
    "leg_length": 5,
    "voice_backend": "cpu",
    "voice_chunk_ms": 80,
    "voice_threads": 8,
    "voice_model": "",
    "stream_url": "",
    "stream_size": "720x1280",
    "stream_audio": True,
    "audio_device": DEFAULT_AUDIO_DEVICE,
    "stream_bitrate": 4500,
}

QSS = """
QMainWindow, QWidget { background: #12151c; color: #e6e9ef; font-family: 'Segoe UI'; font-size: 10pt; }
QGroupBox { border: 1px solid #2a3140; border-radius: 8px; margin-top: 12px; padding: 12px 10px 8px 10px; font-weight: 600; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; color: #8ab4ff; }
QPushButton { background: #243044; border: 1px solid #35455f; border-radius: 6px; padding: 7px 12px; }
QPushButton:hover { background: #2d3c54; }
QPushButton:pressed { background: #1c2738; }
QPushButton:disabled { color: #667085; background: #1a2130; border-color: #222b3a; }
QPushButton#primary { background: #2563eb; border-color: #3b82f6; font-weight: 600; }
QPushButton#primary:hover { background: #1d4ed8; }
QPushButton#primary:disabled { background: #1e2a44; color: #667085; border-color: #26324a; }
QPushButton#danger { background: #7f1d1d; border-color: #991b1b; }
QPushButton#danger:hover { background: #991b1b; }
QPushButton#danger:disabled { background: #2a1a1e; color: #667085; border-color: #33232a; }
QLineEdit, QComboBox, QSpinBox, QPlainTextEdit { background: #0e131b; border: 1px solid #2a3140; border-radius: 6px; padding: 5px; color: #e6e9ef; selection-background-color: #2563eb; }
QComboBox QAbstractItemView { background: #0e131b; color: #e6e9ef; selection-background-color: #2563eb; }
QCheckBox { spacing: 7px; }
QSlider::groove:horizontal { height: 6px; background: #222b3a; border-radius: 3px; }
QSlider::sub-page:horizontal { background: #2563eb; border-radius: 3px; }
QSlider::handle:horizontal { width: 16px; margin: -6px 0; border-radius: 8px; background: #8ab4ff; }
QTabWidget::pane { border: 1px solid #2a3140; border-radius: 8px; top: -1px; }
QTabBar::tab { background: #1a2130; padding: 9px 14px; border-top-left-radius: 6px; border-top-right-radius: 6px; margin-right: 3px; }
QTabBar::tab:selected { background: #243044; color: #8ab4ff; font-weight: 600; }
QScrollArea { border: none; background: transparent; }
QScrollArea > QWidget > QWidget { background: transparent; }
QLabel#hint { color: #93a0b4; font-size: 9pt; }
QLabel#status { color: #c7d2e5; }
QLabel#header { font-size: 18pt; font-weight: 700; color: #ffffff; }
QLabel#subheader { color: #93a0b4; font-size: 9pt; }
"""


def _settings_path() -> Path:
    env = os.environ.get("KINALIVE_APP_SETTINGS")
    return Path(env) if env else ROOT / ".cache" / "kinalive-app.json"


class Bridge(QObject):
    preview = Signal(object, int)
    stats = Signal(dict)
    camera_ready = Signal(int, int)
    log = Signal(str)
    worker_error = Signal(str)
    worker_done = Signal(int)
    voice_status = Signal(dict)
    task_done = Signal(str, bool, object)
    stream_failed = Signal(str)


def _sanitize_stream_url(url: str) -> str:
    """Simpan hanya skema + host agar stream key di path/query tidak tersimpan."""
    url = (url or "").strip()
    if not url:
        return ""
    try:
        parts = urlsplit(url)
        if parts.scheme in ("rtmp", "rtmps", "rtmpt", "http", "https") and parts.netloc:
            return f"{parts.scheme}://{parts.netloc}"
    except Exception:
        pass
    return ""


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} - Fullbody + Voice Changer")
        self.resize(1280, 780)
        self.setMinimumSize(1120, 680)
        self.setStyleSheet(QSS)

        self._bridge = Bridge(self)
        self._bridge.preview.connect(self._on_preview)
        self._bridge.stats.connect(self._on_stats)
        self._bridge.camera_ready.connect(self._on_camera_ready)
        self._bridge.log.connect(self._append_log)
        self._bridge.worker_error.connect(self._on_worker_error)
        self._bridge.worker_done.connect(self._on_worker_done)
        self._bridge.voice_status.connect(self._on_voice_status)
        self._bridge.task_done.connect(self._on_task_event)
        self._bridge.stream_failed.connect(self._on_stream_failed)

        self.settings = self._load_settings()
        self.voice = VoiceService(log=self._bridge.log.emit)
        self.pipeline: VisualPipeline | None = None
        self._pipeline_gen = 0
        self.camera_size: tuple[int, int] | None = None
        self.streamer: RtmpStreamer | None = None
        self._live_stopping = False
        self._live_last_error: str | None = None
        self._face_path = ""
        self._face_gen = 0
        self._camera_error: str | None = None
        self._voice_busy = False
        self._polling_voice = False
        self._voice_touched = False
        self._voice_note: str | None = None
        self._closing = False
        self._preview_lock = threading.Lock()
        self._preview_pending: tuple[np.ndarray, int] | None = None

        self._build_ui()
        self._apply_settings()

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(1200)
        self._poll_timer.timeout.connect(self._poll_voice)
        self._poll_timer.start()

        self._live_timer = QTimer(self)
        self._live_timer.setInterval(500)
        self._live_timer.timeout.connect(self._update_live_status)
        self._live_timer.start()

        self._preview_timer = QTimer(self)
        self._preview_timer.setInterval(30)
        self._preview_timer.timeout.connect(self._render_pending_preview)

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(14, 10, 14, 10)
        root_layout.setSpacing(8)

        header = QHBoxLayout()
        title_box = QVBoxLayout()
        title_box.setSpacing(0)
        title = QLabel(APP_NAME)
        title.setObjectName("header")
        subtitle = QLabel("Fullbody + Voice Changer  |  live tanpa OBS")
        subtitle.setObjectName("subheader")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        header.addLayout(title_box)
        header.addStretch(1)
        self.header_state = QLabel("Siap")
        self.header_state.setObjectName("status")
        header.addWidget(self.header_state)
        root_layout.addLayout(header)

        splitter = QSplitter(Qt.Horizontal)
        root_layout.addWidget(splitter, 1)

        # ---------------- kiri: pratinjau + kamera
        left = QWidget()
        left.setMinimumWidth(460)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 6, 0)
        left_layout.setSpacing(8)

        self.preview_label = QLabel("Pratinjau kamera belum aktif\nTekan Mulai Kamera")
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setMinimumSize(460, 340)
        self.preview_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.preview_label.setStyleSheet(
            "background:#080b10; border:1px solid #2a3140; border-radius:8px; color:#7c8798;"
        )
        left_layout.addWidget(self.preview_label, 1)

        cam_group = QGroupBox("Kamera")
        cam_layout = QVBoxLayout(cam_group)
        cam_layout.setSpacing(6)
        cam_pick_row = QHBoxLayout()
        cam_pick_row.setSpacing(8)
        cam_pick_row.addWidget(QLabel("Kamera"))
        self.camera_combo = QComboBox()
        self.camera_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.camera_combo.setToolTip("Pilih kamera yang dipakai untuk pratinjau dan live")
        cam_pick_row.addWidget(self.camera_combo, 1)
        self.cam_refresh_btn = QPushButton("Segarkan")
        self.cam_refresh_btn.setToolTip("Cari ulang kamera yang terpasang")
        self.cam_refresh_btn.clicked.connect(self._refresh_cameras)
        cam_pick_row.addWidget(self.cam_refresh_btn)
        cam_layout.addLayout(cam_pick_row)

        cam_row = QHBoxLayout()
        cam_row.setSpacing(8)
        self.res_combo = QComboBox()
        for label, w, h in RESOLUTIONS:
            self.res_combo.addItem(label, (w, h))
        cam_row.addWidget(self.res_combo, 1)
        self.enhance_cb = QCheckBox("Cahaya")
        self.enhance_cb.setToolTip("Angkat bayangan gelap dan kurangi bising kamera sebelum tracking dan ganti wajah")
        self.enhance_cb.toggled.connect(self._on_enhance_toggled)
        cam_row.addWidget(self.enhance_cb)
        self.mirror_cb = QCheckBox("Cermin")
        self.mirror_cb.toggled.connect(self._on_mirror_toggled)
        cam_row.addWidget(self.mirror_cb)
        self.cam_start_btn = QPushButton("Mulai Kamera")
        self.cam_start_btn.setObjectName("primary")
        self.cam_start_btn.clicked.connect(self._start_camera)
        cam_row.addWidget(self.cam_start_btn)
        self.cam_stop_btn = QPushButton("Stop Kamera")
        self.cam_stop_btn.setObjectName("danger")
        self.cam_stop_btn.setEnabled(False)
        self.cam_stop_btn.clicked.connect(self._stop_camera)
        cam_row.addWidget(self.cam_stop_btn)
        cam_layout.addLayout(cam_row)
        left_layout.addWidget(cam_group)

        self.visual_status_label = QLabel("Visual: kamera belum aktif")
        self.visual_status_label.setObjectName("status")
        self.visual_status_label.setWordWrap(True)
        left_layout.addWidget(self.visual_status_label)

        splitter.addWidget(left)

        # ---------------- kanan: tab kontrol + log
        right = QWidget()
        right.setMinimumWidth(440)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(6, 0, 0, 0)
        right_layout.setSpacing(8)
        self.tabs = QTabWidget()
        right_layout.addWidget(self.tabs, 1)

        self.tabs.addTab(self._build_visual_tab(), "Tubuh && Wajah")
        self.tabs.addTab(self._build_voice_tab(), "Suara")
        self.tabs.addTab(self._build_live_tab(), "Live")

        log_title = QLabel("Log")
        log_title.setObjectName("subheader")
        right_layout.addWidget(log_title)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(600)
        self.log_view.setFixedHeight(112)
        right_layout.addWidget(self.log_view)

        splitter.addWidget(right)
        splitter.setChildrenCollapsible(False)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([730, 470])

    def _scroll_tab(self, inner: QWidget) -> QScrollArea:
        inner.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.NoFrame)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        area.setWidget(inner)
        return area

    def _build_visual_tab(self) -> QScrollArea:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        body_group = QGroupBox("Ubah bentuk tubuh (Fullbody)")
        body_layout = QVBoxLayout(body_group)
        self.reshape_cb = QCheckBox("Aktifkan ubah bentuk tubuh")
        self.reshape_cb.toggled.connect(self._on_reshape_toggled)
        body_layout.addWidget(self.reshape_cb)

        self.waist_slider = self._add_slider_row(
            body_layout, "Pinggang", self.settings.get("waist", 30), "waist")
        self.arms_slider = self._add_slider_row(
            body_layout, "Lengan", self.settings.get("arms", 15), "arms")
        self.legs_slider = self._add_slider_row(
            body_layout, "Paha & betis", self.settings.get("legs", 12), "legs")
        self.leg_length_slider = self._add_slider_row(
            body_layout, "Panjang kaki", self.settings.get("leg_length", 5), "leg_length")
        reset_row = QHBoxLayout()
        self.reset_body_btn = QPushButton("Reset bentuk")
        self.reset_body_btn.clicked.connect(self._reset_body)
        reset_row.addWidget(self.reset_body_btn)
        reset_row.addStretch(1)
        body_layout.addLayout(reset_row)
        hint = QLabel(
            "Tracking pose + segmentasi berjalan di CPU; wajah dan benda di sekitar tubuh ikut terpengaruh "
            "bila efek terlalu kuat. Gunakan tubuh yang terlihat penuh dan gerakan tenang."
        )
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        body_layout.addWidget(hint)
        layout.addWidget(body_group)

        face_group = QGroupBox("Wajah (Face Swap)")
        face_layout = QVBoxLayout(face_group)
        self.face_swap_cb = QCheckBox("Ganti wajah realtime")
        self.face_swap_cb.toggled.connect(self._on_face_toggled)
        face_layout.addWidget(self.face_swap_cb)
        self.face_path_label = QLabel("-")
        self.face_path_label.setObjectName("hint")
        self.face_path_label.setWordWrap(True)
        face_layout.addWidget(self.face_path_label)
        face_row = QHBoxLayout()
        pick_btn = QPushButton("Pilih foto...")
        pick_btn.clicked.connect(self._pick_face)
        face_row.addWidget(pick_btn)
        kina_btn = QPushButton("Pakai Kina")
        kina_btn.clicked.connect(self._use_kina_face)
        face_row.addWidget(kina_btn)
        face_row.addStretch(1)
        face_layout.addLayout(face_row)
        self.hair_swap_cb = QCheckBox("Ubah rambut ikut foto (poni)")
        self.hair_swap_cb.toggled.connect(self._on_hair_toggled)
        face_layout.addWidget(self.hair_swap_cb)
        self.hair_slider = self._add_slider_row(
            face_layout, "Kepekatan rambut", self.settings.get("hair_strength", 100),
            "hair_strength", scale=0.01)
        face_hint = QLabel(
            "Wajah dideteksi dengan MediaPipe (~10 ms) dan swap berjalan async di GPU DirectML. "
            "Rambut depan/poni diambil dari foto sumber memakai segmentasi MediaPipe lalu mengikuti "
            "gerakan wajah. Pakai wajah milik sendiri atau yang sudah diizinkan."
        )
        face_hint.setObjectName("hint")
        face_hint.setWordWrap(True)
        face_layout.addWidget(face_hint)
        layout.addWidget(face_group)
        layout.addStretch(1)
        return self._scroll_tab(page)

    def _add_slider_row(self, layout: QVBoxLayout, label_text: str, value: int, key: str,
                        scale: float = 1.0) -> QSlider:
        row_widget = QWidget()
        row = QHBoxLayout(row_widget)
        row.setContentsMargins(0, 0, 0, 0)
        label = QLabel(label_text)
        label.setMinimumWidth(110)
        slider = QSlider(Qt.Horizontal)
        slider.setRange(0, 100)
        slider.setValue(int(np.clip(int(value), 0, 100)))
        value_label = QLabel(f"{slider.value()}%")
        value_label.setMinimumWidth(42)
        value_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        slider.valueChanged.connect(lambda v, lbl=value_label: lbl.setText(f"{int(v)}%"))
        slider.valueChanged.connect(
            lambda v, k=key, s=scale: self._push_slider(k, int(v) if s == 1.0 else float(v) * s))
        row.addWidget(label)
        row.addWidget(slider, 1)
        row.addWidget(value_label)
        layout.addWidget(row_widget)
        return slider

    def _push_slider(self, key: str, value) -> None:
        if self.pipeline is not None:
            self.pipeline.set_config(**{key: value})

    def _build_voice_tab(self) -> QScrollArea:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        group = QGroupBox("Voice Changer (RVC / VCClient)")
        form = QFormLayout(group)
        form.setLabelAlignment(Qt.AlignLeft)
        form.setSpacing(8)

        self.model_combo = QComboBox()
        self.model_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        form.addRow("Model suara", self.model_combo)
        model_buttons = QHBoxLayout()
        self.refresh_models_btn = QPushButton("Segarkan")
        self.refresh_models_btn.clicked.connect(self._refresh_models)
        model_buttons.addWidget(self.refresh_models_btn)
        self.import_model_btn = QPushButton("Impor .pth...")
        self.import_model_btn.clicked.connect(self._import_model)
        model_buttons.addWidget(self.import_model_btn)
        model_buttons.addStretch(1)
        form.addRow("", model_buttons)

        self.backend_combo = QComboBox()
        self.backend_combo.addItem("CPU (disarankan, hemat GPU)", "cpu")
        self.backend_combo.addItem("DirectML (GPU)", "directml")
        form.addRow("Backend", self.backend_combo)

        self.chunk_combo = QComboBox()
        for ms, note in ((80, " (disarankan)"), (60, " (tercepat)")):
            self.chunk_combo.addItem(f"{ms} ms{note}", ms)
        self.chunk_combo.setToolTip(
            "80 ms paling mulus saat kamera, efek wajah, dan live aktif bersamaan. "
            "60 ms hanya untuk CPU yang longgar; bila kewalahan otomatis restart sekali ke 80 ms."
        )
        form.addRow("Chunk suara", self.chunk_combo)

        self.threads_spin = QSpinBox()
        self.threads_spin.setRange(0, 16)
        self.threads_spin.setValue(8)
        self.threads_spin.setToolTip("0 = otomatis")
        form.addRow("Thread CPU", self.threads_spin)

        buttons = QHBoxLayout()
        self.voice_start_btn = QPushButton("Mulai Suara")
        self.voice_start_btn.setObjectName("primary")
        self.voice_start_btn.clicked.connect(self._start_voice)
        buttons.addWidget(self.voice_start_btn)
        self.voice_stop_btn = QPushButton("Stop Suara")
        self.voice_stop_btn.setObjectName("danger")
        self.voice_stop_btn.clicked.connect(self._stop_voice)
        buttons.addWidget(self.voice_stop_btn)
        buttons.addStretch(1)
        form.addRow("", buttons)
        layout.addWidget(group)

        status_group = QGroupBox("Status suara")
        status_layout = QVBoxLayout(status_group)
        self.voice_status_label = QLabel("Belum aktif. Tekan Segarkan untuk melihat model, lalu Mulai Suara.")
        self.voice_status_label.setWordWrap(True)
        self.voice_status_label.setObjectName("status")
        self.voice_status_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        status_layout.addWidget(self.voice_status_label)
        layout.addWidget(status_group)

        hint_group = QGroupBox("Rute audio")
        hint_layout = QVBoxLayout(hint_group)
        hint = QLabel(
            "Tanpa VB-Cable, suara hasil konversi keluar ke speaker. Untuk live, pasang VB-Cable "
            "(installer ada di voicelive\\drivers) lalu aplikasi ini otomatis mengarahkan output ke "
            "CABLE Input; tab Live mengambil suaranya dari CABLE Output."
        )
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        hint_layout.addWidget(hint)
        layout.addWidget(hint_group)
        layout.addStretch(1)
        return self._scroll_tab(page)

    def _build_live_tab(self) -> QScrollArea:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        dest_group = QGroupBox("Tujuan siaran (RTMP)")
        form = QFormLayout(dest_group)
        form.setSpacing(8)
        self.url_edit = QLineEdit()
        self.url_edit.setPlaceholderText("rtmp://server-aplikasi/live  atau tempel URL lengkap")
        form.addRow("URL RTMP", self.url_edit)
        self.key_edit = QLineEdit()
        self.key_edit.setEchoMode(QLineEdit.Password)
        self.key_edit.setPlaceholderText("stream key (tidak disimpan)")
        form.addRow("Stream key", self.key_edit)
        self.size_combo = QComboBox()
        for label, value in STREAM_SIZES:
            self.size_combo.addItem(label, value)
        form.addRow("Ukuran video", self.size_combo)
        self.bitrate_spin = QSpinBox()
        self.bitrate_spin.setRange(1500, 8000)
        self.bitrate_spin.setSingleStep(500)
        self.bitrate_spin.setSuffix(" kbps")
        form.addRow("Bitrate video", self.bitrate_spin)
        self.audio_check = QCheckBox("Sertakan audio dari perangkat")
        form.addRow("", self.audio_check)
        self.audio_device_edit = QLineEdit()
        self.audio_device_edit.setPlaceholderText(DEFAULT_AUDIO_DEVICE)
        form.addRow("Perangkat audio", self.audio_device_edit)

        buttons = QHBoxLayout()
        self.live_start_btn = QPushButton("Mulai Live")
        self.live_start_btn.setObjectName("primary")
        self.live_start_btn.clicked.connect(self._start_live)
        buttons.addWidget(self.live_start_btn)
        self.live_stop_btn = QPushButton("Stop Live")
        self.live_stop_btn.setObjectName("danger")
        self.live_stop_btn.setEnabled(False)
        self.live_stop_btn.clicked.connect(lambda: self._stop_live())
        buttons.addWidget(self.live_stop_btn)
        buttons.addStretch(1)
        form.addRow("", buttons)
        layout.addWidget(dest_group)

        self.live_status_label = QLabel("Live: berhenti")
        self.live_status_label.setObjectName("status")
        self.live_status_label.setWordWrap(True)
        self.live_status_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.live_status_label)

        hint = QLabel(
            "Stream key hanya disimpan di memori dan tidak ditulis ke pengaturan. Aktifkan kamera lebih dulu; "
            "suara hasil konversi diambil dari CABLE Output (VB-Audio Virtual Cable). Bila VB-Cable belum "
            "terpasang, matikan 'Sertakan audio' agar live tetap jalan tanpa audio. Pastikan mematuhi aturan "
            "platform: tandai konten AI, jangan menyamar sebagai orang lain, dan punya izin atas wajah/suara."
        )
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        layout.addStretch(1)
        return self._scroll_tab(page)

    # ------------------------------------------------------------ settings
    def _load_settings(self) -> dict:
        data = dict(DEFAULT_SETTINGS)
        loaded: dict = {}
        try:
            path = _settings_path()
            if path.is_file():
                parsed = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(parsed, dict):
                    loaded = parsed
                    data.update(loaded)
        except Exception:
            pass
        if "settings_version" not in loaded and int(data.get("voice_chunk_ms", 80)) <= 60:
            data["voice_chunk_ms"] = 80
        default_face = DEFAULT_SETTINGS["face_path"]
        face_path = str(data.get("face_path") or "")
        if not face_path or not Path(face_path).is_file():
            data["face_path"] = default_face if default_face and Path(default_face).is_file() else ""
        return data

    def _apply_settings(self) -> None:
        s = self.settings
        self._populate_cameras(
            list_camera_devices(),
            int(s.get("camera_index", 0)),
            str(s.get("camera_name") or ""),
        )
        res = (int(s.get("capture_width", 640)), int(s.get("capture_height", 480)))
        idx = self.res_combo.findData(res)
        self.res_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.mirror_cb.setChecked(bool(s.get("mirror", True)))
        self.enhance_cb.setChecked(bool(s.get("enhance", True)))
        self.reshape_cb.setChecked(bool(s.get("reshape_enabled", True)))
        self.waist_slider.setValue(int(np.clip(int(s.get("waist", 30)), 0, 100)))
        self.arms_slider.setValue(int(np.clip(int(s.get("arms", 15)), 0, 100)))
        self.legs_slider.setValue(int(np.clip(int(s.get("legs", 12)), 0, 100)))
        self.leg_length_slider.setValue(int(np.clip(int(s.get("leg_length", 5)), 0, 100)))
        backend = str(s.get("voice_backend", "cpu"))
        idx = self.backend_combo.findData(backend)
        self.backend_combo.setCurrentIndex(idx if idx >= 0 else 0)
        chunk = int(s.get("voice_chunk_ms", 80))
        idx = self.chunk_combo.findData(chunk)
        self.chunk_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.threads_spin.setValue(int(np.clip(int(s.get("voice_threads", 8)), 0, 16)))
        self._saved_voice_model = str(s.get("voice_model") or "")
        self.url_edit.setText(_sanitize_stream_url(str(s.get("stream_url") or "")))
        size = str(s.get("stream_size") or "720x1280")
        idx = self.size_combo.findData(size)
        if idx < 0 and "x" in size:
            try:
                w_str, h_str = size.split("x", 1)
                idx = self.size_combo.findData((int(w_str), int(h_str)))
            except Exception:
                idx = -1
        if idx < 0:
            idx = self.size_combo.findData((720, 1280))
        self.size_combo.setCurrentIndex(max(0, idx))
        self.bitrate_spin.setValue(int(np.clip(int(s.get("stream_bitrate", 4500)), 1500, 8000)))
        self.audio_check.setChecked(bool(s.get("stream_audio", True)))
        self.audio_device_edit.setText(str(s.get("audio_device") or DEFAULT_AUDIO_DEVICE))
        self._set_face_path(str(s.get("face_path") or ""), bump_gen=False)
        self.hair_swap_cb.setChecked(bool(s.get("hair_swap", True)))
        self.hair_slider.setValue(int(np.clip(int(s.get("hair_strength", 100)), 0, 100)))
        self.face_swap_cb.setChecked(bool(s.get("face_swap", True)) and bool(self._face_path))
        self._update_face_controls()
        self._update_voice_controls()

    def _save_settings(self) -> None:
        try:
            res = self.res_combo.currentData() or (640, 480)
            data = {
                "settings_version": 2,
                "camera_index": self._current_camera_index(),
                "camera_name": self._current_camera_name(),
                "capture_width": int(res[0]),
                "capture_height": int(res[1]),
                "mirror": bool(self.mirror_cb.isChecked()),
                "enhance": bool(self.enhance_cb.isChecked()),
                "face_swap": bool(self.face_swap_cb.isChecked()),
                "face_path": self._face_path,
                "hair_swap": bool(self.hair_swap_cb.isChecked()),
                "hair_strength": int(self.hair_slider.value()),
                "reshape_enabled": bool(self.reshape_cb.isChecked()),
                "waist": int(self.waist_slider.value()),
                "arms": int(self.arms_slider.value()),
                "legs": int(self.legs_slider.value()),
                "leg_length": int(self.leg_length_slider.value()),
                "voice_backend": str(self.backend_combo.currentData() or "cpu"),
                "voice_chunk_ms": int(self.chunk_combo.currentData() or 80),
                "voice_threads": int(self.threads_spin.value()),
                "voice_model": str(self.model_combo.currentData() or self._saved_voice_model or ""),
                "stream_url": _sanitize_stream_url(self.url_edit.text()),
                "stream_size": self._stream_size_key(),
                "stream_audio": bool(self.audio_check.isChecked()),
                "audio_device": self.audio_device_edit.text().strip() or DEFAULT_AUDIO_DEVICE,
                "stream_bitrate": int(self.bitrate_spin.value()),
            }
            path = _settings_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
            tmp.replace(path)
        except Exception:
            pass

    # --------------------------------------------------------------- kamera
    def _populate_cameras(self, devices: list[tuple[int, str]], preferred_index: int = 0,
                          preferred_name: str = "") -> None:
        cleaned: list[tuple[int, str]] = []
        seen: set[int] = set()
        for item in devices or []:
            try:
                idx = int(item[0])
                name = str(item[1]).strip()
            except Exception:
                continue
            if idx < 0 or idx in seen:
                continue
            seen.add(idx)
            cleaned.append((idx, name or f"Kamera {idx}"))
        if not cleaned:
            cleaned = [(i, f"Kamera {i}") for i in range(4)]
        name_known = bool(preferred_name) and any(name == preferred_name for _, name in cleaned)
        if preferred_index not in seen and not name_known:
            cleaned.append((preferred_index, f"Kamera {preferred_index}"))
            cleaned.sort(key=lambda pair: pair[0])
        self.camera_combo.blockSignals(True)
        self.camera_combo.clear()
        chosen = -1
        for idx, name in cleaned:
            label = name if name.lower().startswith("kamera") else f"{idx} - {name}"
            self.camera_combo.addItem(label, (idx, name))
            if preferred_name and name == preferred_name:
                chosen = self.camera_combo.count() - 1
            elif chosen < 0 and idx == preferred_index:
                chosen = self.camera_combo.count() - 1
        if chosen < 0:
            chosen = 0
        self.camera_combo.setCurrentIndex(chosen)
        self.camera_combo.blockSignals(False)

    def _current_camera_index(self) -> int:
        data = self.camera_combo.currentData()
        if isinstance(data, (tuple, list)) and data:
            try:
                return int(data[0])
            except Exception:
                return 0
        try:
            return int(data)
        except Exception:
            return 0

    def _current_camera_name(self) -> str:
        data = self.camera_combo.currentData()
        if isinstance(data, (tuple, list)) and len(data) >= 2:
            return str(data[1])
        return ""

    def _refresh_cameras(self) -> None:
        if self.pipeline is not None:
            self._append_log("Hentikan kamera dulu sebelum menyegarkan daftar kamera.")
            return
        index = self._current_camera_index()
        name = self._current_camera_name()
        devices = list_camera_devices()
        self._populate_cameras(devices, index, name)
        self._append_log(
            f"Daftar kamera diperbarui: {self.camera_combo.count()} perangkat. "
            f"Terpilih: {self._current_camera_index()} - {self._current_camera_name()}."
        )

    def _stream_size_key(self) -> str:
        value = self.size_combo.currentData()
        if value == "camera":
            return "camera"
        if isinstance(value, (tuple, list)) and len(value) == 2:
            return f"{int(value[0])}x{int(value[1])}"
        return "720x1280"

    # -------------------------------------------------------------- logging
    def _append_log(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        self.log_view.appendPlainText(line)
        try:
            print(line, flush=True)
        except Exception:
            pass

    # ---------------------------------------------------------------- visual
    def _visual_config(self) -> dict:
        res = self.res_combo.currentData() or (640, 480)
        return {
            "camera_index": self._current_camera_index(),
            "camera_name": self._current_camera_name(),
            "capture_width": int(res[0]),
            "capture_height": int(res[1]),
            "mirror": bool(self.mirror_cb.isChecked()),
            "enhance": bool(self.enhance_cb.isChecked()),
            "face_swap": bool(self.face_swap_cb.isChecked()),
            "face_path": self._face_path,
            "face_gen": self._face_gen,
            "hair_swap": bool(self.hair_swap_cb.isChecked()),
            "hair_strength": float(self.hair_slider.value()) / 100.0,
            "reshape_enabled": bool(self.reshape_cb.isChecked()),
            "waist": int(self.waist_slider.value()),
            "arms": int(self.arms_slider.value()),
            "legs": int(self.legs_slider.value()),
            "leg_length": int(self.leg_length_slider.value()),
        }

    def _push_visual_config(self) -> None:
        if self.pipeline is not None:
            self.pipeline.set_config(**self._visual_config())

    def _set_camera_running(self, running: bool) -> None:
        self.cam_start_btn.setEnabled(not running)
        self.cam_stop_btn.setEnabled(running)
        self.camera_combo.setEnabled(not running)
        self.cam_refresh_btn.setEnabled(not running)
        self.res_combo.setEnabled(not running)
        self.header_state.setText("Kamera aktif" if running else ("Live" if self.streamer else "Siap"))

    def _start_camera(self) -> None:
        if self.pipeline is not None:
            return
        self._pipeline_gen += 1
        gen = self._pipeline_gen
        cfg = self._visual_config()
        self.preview_label.clear()
        self.preview_label.setText("Menyalakan kamera...")
        with self._preview_lock:
            self._preview_pending = None
        pipeline = VisualPipeline(
            gen, cfg,
            on_preview=self._queue_preview,
            on_stats=self._bridge.stats.emit,
            on_log=self._bridge.log.emit,
            on_camera_ready=self._bridge.camera_ready.emit,
            on_error=self._bridge.worker_error.emit,
            on_done=self._bridge.worker_done.emit,
        )
        self.pipeline = pipeline
        self.camera_size = None
        self._camera_error = None
        self._preview_timer.start()
        pipeline.start()
        self._set_camera_running(True)

    def _stop_camera(self) -> None:
        pipeline = self.pipeline
        if pipeline is None:
            return
        self.pipeline = None
        self._preview_timer.stop()
        with self._preview_lock:
            self._preview_pending = None
        pipeline.set_frame_sink(None)
        self._camera_error = None
        self._append_log("Menghentikan kamera...")
        stopped = pipeline.stop(timeout=8.0)
        self._set_camera_running(False)
        if not stopped:
            self._append_log("Kamera masih menutup di latar belakang.")
        self.preview_label.clear()
        self.preview_label.setText("Kamera tidak aktif\nTekan Mulai Kamera")
        self.visual_status_label.setText("Visual: kamera belum aktif")
        if self.streamer is not None:
            self._stop_live("Kamera dihentikan; live dihentikan.")

    def _queue_preview(self, rgb: np.ndarray, gen: int) -> None:
        if rgb is None:
            return
        with self._preview_lock:
            self._preview_pending = (rgb, gen)

    def _render_pending_preview(self) -> None:
        with self._preview_lock:
            pending = self._preview_pending
            self._preview_pending = None
        if pending is None:
            return
        rgb, gen = pending
        self._on_preview(rgb, gen)

    def _on_preview(self, rgb: np.ndarray, gen: int) -> None:
        if self.pipeline is None or self.pipeline.gen != gen:
            return
        if rgb is None or rgb.ndim != 3:
            return
        h, w = rgb.shape[:2]
        if not rgb.flags.c_contiguous:
            rgb = np.ascontiguousarray(rgb)
        image = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        pixmap = QPixmap.fromImage(image)
        target = self.preview_label.size()
        if target.width() > 10 and target.height() > 10:
            pixmap = pixmap.scaled(target, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.preview_label.setPixmap(pixmap)

    def _on_stats(self, data: dict) -> None:
        if self.pipeline is None or data.get("gen") != self.pipeline.gen:
            return
        self.camera_size = (int(data.get("width", 640)), int(data.get("height", 480)))
        parts = [f"{data.get('fps', 0):.1f} fps", f"{data.get('width')}x{data.get('height')}"]
        if data.get("body_on"):
            pose = "pose OK" if data.get("pose") else "mencari pose"
            parts.append(f"Tubuh: {pose} ({data.get('body_ms', 0):.0f} ms)")
        else:
            parts.append("Tubuh: nonaktif")
        if data.get("face_on"):
            if data.get("face_ready"):
                if data.get("face"):
                    state = "terdeteksi"
                elif data.get("face_tracked"):
                    state = "menyiapkan swap..."
                else:
                    state = "tidak terdeteksi"
                parts.append(f"Wajah: {state} ({data.get('face_ms', 0):.0f} ms)")
            else:
                parts.append("Wajah: memuat model swap...")
        elif data.get("face_loading"):
            parts.append("Wajah: memuat model...")
        else:
            parts.append("Wajah: nonaktif")
        self.visual_status_label.setText("  |  ".join(parts))

    def _on_camera_ready(self, width: int, height: int) -> None:
        self.camera_size = (int(width), int(height))

    def _on_worker_error(self, message: str) -> None:
        self._append_log(f"[Kamera] {message}")
        if self.pipeline is None:
            return
        self._preview_timer.stop()
        with self._preview_lock:
            self._preview_pending = None
        self._camera_error = message
        self.preview_label.clear()
        self.preview_label.setText(f"Kamera tidak aktif\n{message}")
        self.visual_status_label.setText(f"Visual: {message}")
        self.header_state.setText("Kamera gagal")

    def _on_worker_done(self, gen: int) -> None:
        if self.pipeline is None or self.pipeline.gen != gen:
            return
        self._preview_timer.stop()
        with self._preview_lock:
            self._preview_pending = None
        error = self._camera_error
        self._camera_error = None
        self.pipeline = None
        self._set_camera_running(False)
        self.preview_label.clear()
        if error:
            self.preview_label.setText(f"Kamera tidak aktif\n{error}")
            self.visual_status_label.setText(f"Visual: {error}")
            self.header_state.setText("Kamera gagal")
        else:
            self.preview_label.setText("Kamera tidak aktif\nTekan Mulai Kamera")
            self.visual_status_label.setText("Visual: kamera belum aktif")
        if self.streamer is not None:
            self._stop_live("Kamera berhenti; live dihentikan.")

    def _on_mirror_toggled(self, _checked: bool) -> None:
        self._push_visual_config()

    def _on_enhance_toggled(self, _checked: bool) -> None:
        self._push_visual_config()

    def _on_reshape_toggled(self, _checked: bool) -> None:
        self._push_visual_config()

    def _reset_body(self) -> None:
        for slider in (self.waist_slider, self.arms_slider, self.legs_slider, self.leg_length_slider):
            slider.setValue(0)
        self._push_visual_config()

    def _set_face_path(self, path: str, bump_gen: bool = True) -> None:
        self._face_path = str(path or "")
        if bump_gen:
            self._face_gen += 1
        if self._face_path:
            name = Path(self._face_path).name
            self.face_path_label.setText(f"Foto: {name}")
            self.face_path_label.setToolTip(self._face_path)
        else:
            self.face_path_label.setText("Foto wajah belum dipilih.")
            self.face_path_label.setToolTip("")
        if bump_gen:
            self._push_visual_config()

    def _pick_face(self) -> None:
        folder = ROOT / "assets" / "local" / "face"
        start = str(folder if folder.is_dir() else ROOT)
        path, _ = QFileDialog.getOpenFileName(
            self, "Pilih foto wajah", start, "Gambar (*.png *.jpg *.jpeg *.webp *.bmp)")
        if path:
            try:
                same = bool(self._face_path) and Path(self._face_path).resolve() == Path(path).resolve()
            except Exception:
                same = self._face_path == path
            if same:
                if not self.face_swap_cb.isChecked():
                    self.face_swap_cb.setChecked(True)
                self._append_log("Foto wajah sama dengan yang aktif; tidak perlu dimuat ulang.")
                return
            self._set_face_path(path)
            if not self.face_swap_cb.isChecked():
                self.face_swap_cb.setChecked(True)
            else:
                self._push_visual_config()
            self._append_log(f"Foto wajah dipilih: {Path(path).name}")

    def _use_kina_face(self) -> None:
        if not DEFAULT_FACE.is_file():
            self._append_log(f"Foto wajah Kina tidak ditemukan: {DEFAULT_FACE}")
            return
        try:
            same = bool(self._face_path) and Path(self._face_path).resolve() == DEFAULT_FACE.resolve()
        except Exception:
            same = self._face_path == str(DEFAULT_FACE)
        if same:
            if not self.face_swap_cb.isChecked():
                self.face_swap_cb.setChecked(True)
            self._append_log("Wajah referensi Kina sudah aktif; tidak perlu memuat ulang.")
            return
        self._set_face_path(str(DEFAULT_FACE))
        if not self.face_swap_cb.isChecked():
            self.face_swap_cb.setChecked(True)
        else:
            self._push_visual_config()
        self._append_log("Memakai wajah referensi Kina.")

    def _update_face_controls(self) -> None:
        face_on = self.face_swap_cb.isChecked()
        self.hair_swap_cb.setEnabled(face_on)
        self.hair_slider.setEnabled(face_on and self.hair_swap_cb.isChecked())

    def _on_face_toggled(self, checked: bool) -> None:
        if checked and not self._face_path:
            if DEFAULT_FACE.is_file():
                self._set_face_path(str(DEFAULT_FACE))
            else:
                self._append_log("Face swap membutuhkan foto wajah. Pilih foto terlebih dahulu.")
                self.face_swap_cb.blockSignals(True)
                self.face_swap_cb.setChecked(False)
                self.face_swap_cb.blockSignals(False)
                self._update_face_controls()
                self._push_visual_config()
                return
        self._update_face_controls()
        self._push_visual_config()
        self._append_log("Face swap diaktifkan." if checked else "Face swap dimatikan.")

    def _on_hair_toggled(self, checked: bool) -> None:
        self._update_face_controls()
        self._push_visual_config()
        self._append_log("Ubah rambut aktif." if checked else "Ubah rambut nonaktif.")

    # ----------------------------------------------------------------- voice
    def _update_voice_controls(self) -> None:
        idle = not self._voice_busy
        for widget in (self.refresh_models_btn, self.import_model_btn, self.voice_start_btn, self.voice_stop_btn):
            widget.setEnabled(idle)
        for widget in (self.model_combo, self.backend_combo, self.chunk_combo, self.threads_spin):
            widget.setEnabled(idle)

    def _set_voice_busy(self, busy: bool, note: str | None = None) -> None:
        self._voice_busy = busy
        self._voice_note = note
        self._update_voice_controls()
        if note:
            self.voice_status_label.setText(note)

    def _populate_models(self, models: list[dict], selected: str | None) -> None:
        current = self.model_combo.currentData()
        wanted = current or selected or self._saved_voice_model
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        chosen_index = -1
        for m in models:
            mid = str(m.get("id") or "")
            if not mid:
                continue
            label = str(m.get("name") or mid)
            if label != mid:
                label = f"{label} ({mid})"
            self.model_combo.addItem(label, mid)
            if mid == wanted:
                chosen_index = self.model_combo.count() - 1
        if chosen_index < 0 and self.model_combo.count() > 0:
            chosen_index = 0
        if chosen_index >= 0:
            self.model_combo.setCurrentIndex(chosen_index)
            self._saved_voice_model = str(self.model_combo.currentData() or "")
        self.model_combo.blockSignals(False)

    def _refresh_models(self) -> None:
        if self._voice_busy:
            return
        self._voice_touched = True
        self._set_voice_busy(True, "Menyegarkan daftar model suara...")

        def work():
            models, selected = self.voice.list_models()
            return {"models": models, "selected": selected}

        self._run_task("refresh_models", work)

    def _import_model(self) -> None:
        if self._voice_busy:
            return
        start = str(ROOT / "assets" / "local" / "voice")
        path, _ = QFileDialog.getOpenFileName(self, "Pilih model suara RVC", start, "Model RVC (*.pth)")
        if not path:
            return
        self._voice_touched = True
        self._set_voice_busy(True, f"Mengunggah {Path(path).name}...")
        self._run_task("import_model", lambda: self.voice.upload_model(path))

    def _start_voice(self) -> None:
        if self._voice_busy:
            return
        self._voice_touched = True
        model = self.model_combo.currentData() or self._saved_voice_model or None
        backend = str(self.backend_combo.currentData() or "cpu")
        chunk = float(self.chunk_combo.currentData() or 80) / 1000.0
        threads = int(self.threads_spin.value())
        self._set_voice_busy(True, "Menyiapkan suara realtime (server, model, tuning latensi)...")

        def work():
            return self.voice.start_conversion(model=model, backend=backend, chunk=chunk, threads=threads)

        self._run_task("start_voice", work)

    def _stop_voice(self) -> None:
        if self._voice_busy:
            return
        self._voice_touched = True
        self._set_voice_busy(True, "Menghentikan konversi suara...")
        self._run_task("stop_voice", lambda: self.voice.stop_conversion())

    def _run_task(self, tag: str, fn) -> None:
        def work():
            try:
                result = fn()
                self._bridge.task_done.emit(tag, True, result)
            except Exception as exc:
                self._bridge.task_done.emit(tag, False, str(exc))

        threading.Thread(target=work, name=f"Kinalive.{tag}", daemon=True).start()

    def _on_task_event(self, tag: str, ok: bool, payload) -> None:
        if self._closing:
            if tag in ("refresh_models", "start_voice", "stop_voice", "import_model"):
                self._voice_busy = False
            elif tag == "stop_live":
                self._live_stopping = False
            return
        if tag == "refresh_models":
            self._set_voice_busy(False)
            if ok:
                self._populate_models(payload.get("models", []), payload.get("selected"))
                count = len(payload.get("models", []))
                self._append_log(f"Daftar model suara diperbarui ({count} model).")
                self.voice_status_label.setText(
                    "Model siap dipilih. Tekan Mulai Suara untuk mengaktifkan konversi.")
                self._poll_voice()
            else:
                self._append_log(f"Gagal menyegarkan model suara: {payload}")
                self.voice_status_label.setText(f"Gagal menyegarkan model: {payload}")
        elif tag == "start_voice":
            self._set_voice_busy(False)
            if ok:
                res = payload or {}
                total = float(res.get("total_ms") or 0.0)
                self._append_log(
                    f"Suara aktif: model {res.get('model')} ({res.get('backend')}), "
                    f"~{total:.0f} ms, rute {res.get('mic')} -> {res.get('out')}.")
                lines = [
                    f"Suara aktif - model {res.get('model')} ({res.get('backend')})",
                    f"Latensi total ~{total:.0f} ms (chunk {float(res.get('chunk_sec') or 0) * 1000:.0f} ms)",
                    f"Rute: {res.get('mic')} -> {res.get('out')}",
                ]
                if not res.get("cable"):
                    lines.append("Catatan: VB-Cable belum terpasang; suara keluar ke speaker. "
                                 "Untuk live, pasang VB-Cable.")
                self.voice_status_label.setText("\n".join(lines))
                self._poll_voice()
            else:
                self._append_log(f"Suara gagal dimulai: {payload}")
                self.voice_status_label.setText(f"Suara gagal dimulai: {payload}")
        elif tag == "stop_voice":
            self._set_voice_busy(False)
            if ok:
                self.voice_status_label.setText("Konversi suara dihentikan. Server tetap siap untuk mulai lagi.")
                self._poll_voice()
            else:
                self._append_log(f"Gagal menghentikan suara: {payload}")
                self.voice_status_label.setText(f"Gagal menghentikan suara: {payload}")
        elif tag == "import_model":
            self._set_voice_busy(False)
            if ok:
                self._saved_voice_model = str(payload or "")
                self._append_log(f"Model suara diunggah dan dipilih: {payload}")
                self._refresh_models()
            else:
                self._append_log(f"Impor model gagal: {payload}")
                self.voice_status_label.setText(f"Impor model gagal: {payload}")
        elif tag == "stop_live":
            self._live_stopping = False
            self._set_live_controls(stopping=False, running=False)
            if self._live_last_error:
                self.live_status_label.setText(f"Live: berhenti - {self._live_last_error[:100]}")
                self._live_last_error = None
            else:
                self.live_status_label.setText("Live: berhenti.")
            self.header_state.setText("Kamera aktif" if self.pipeline is not None else "Siap")

    def _poll_voice(self) -> None:
        if (self._closing or self._polling_voice or self._voice_busy
                or not self._voice_touched):
            return
        self._polling_voice = True

        def work():
            try:
                status = self.voice.poll_status()
            except Exception as exc:
                status = {"server": False, "error": str(exc)}
            self._bridge.voice_status.emit(status)

        threading.Thread(target=work, name="Kinalive.VoiceStatus", daemon=True).start()

    def _on_voice_status(self, status: dict) -> None:
        self._polling_voice = False
        if self._closing or self._voice_busy:
            return
        if not status.get("server"):
            if self._voice_touched:
                self.voice_status_label.setText("Server suara belum aktif. Tekan Mulai Suara atau Segarkan.")
            return
        if status.get("error"):
            self.voice_status_label.setText(f"Status suara tidak tersedia: {status.get('error')}")
            return
        state = status.get("state")
        if state == "running":
            lines = [
                f"Suara aktif - model {status.get('model')} ({status.get('backend')})",
                f"Latensi total ~{float(status.get('total_ms') or 0):.0f} ms | "
                f"chunk {float(status.get('chunk_ms') or 0):.0f} ms | proses {float(status.get('proc_ms') or 0):.0f} ms",
                f"Rute: {status.get('input_device')} -> {status.get('output_device')}",
            ]
            out = str(status.get("output_device") or "").lower()
            if "cable input" not in out:
                lines.append("Catatan: VB-Cable belum terpasang; output ke speaker.")
            if int(status.get("overruns") or 0) > 0 or float(status.get("dropped_ms") or 0) > 0:
                if status.get("overloaded"):
                    lines.append(
                        f"Peringatan: overrun {int(status.get('overruns') or 0)}, "
                        f"drop {float(status.get('dropped_ms') or 0):.0f} ms. "
                        "CPU sibuk; kurangi beban aplikasi lain agar suara mulus."
                    )
                else:
                    lines.append(
                        f"Peringatan: overrun {int(status.get('overruns') or 0)}, "
                        f"drop {float(status.get('dropped_ms') or 0):.0f} ms. "
                        "Chunk dinaikkan otomatis bila perlu."
                    )
            adapted = status.get("adapted_chunk_ms")
            if adapted:
                idx = self.chunk_combo.findData(int(adapted))
                if idx >= 0 and self.chunk_combo.currentIndex() != idx:
                    self.chunk_combo.setCurrentIndex(idx)
                lines.append(
                    f"Chunk dinaikkan otomatis ke {int(adapted)} ms agar tetap lancar."
                )
            if status.get("last_error"):
                lines.append(f"Error terakhir: {status.get('last_error')}")
            self.voice_status_label.setText("\n".join(lines))
        elif state == "loading":
            self.voice_status_label.setText("Memuat model suara...")
        else:
            self.voice_status_label.setText(f"Server siap; konversi berhenti (state: {state}).")

    # ------------------------------------------------------------------ live
    def _set_live_controls(self, stopping: bool, running: bool) -> None:
        self.live_start_btn.setEnabled(not stopping and not running)
        self.live_stop_btn.setEnabled(not stopping and running)
        for widget in (self.url_edit, self.key_edit, self.size_combo, self.bitrate_spin,
                       self.audio_check, self.audio_device_edit):
            widget.setEnabled(not running and not stopping)

    def _resolve_stream_size(self) -> tuple[int, int]:
        value = self.size_combo.currentData()
        if value == "camera":
            if self.camera_size:
                return int(self.camera_size[0]), int(self.camera_size[1])
            res = self.res_combo.currentData() or (640, 480)
            return int(res[0]), int(res[1])
        if isinstance(value, (tuple, list)) and len(value) == 2:
            return int(value[0]), int(value[1])
        return 720, 1280

    def _start_live(self) -> None:
        if self.streamer is not None or self._live_stopping:
            return
        if self.pipeline is None:
            self._append_log("Nyalakan kamera dulu sebelum memulai live.")
            self.live_status_label.setText("Live: kamera belum aktif.")
            return
        url = self.url_edit.text().strip()
        key = self.key_edit.text().strip()
        if not url:
            self._append_log("URL RTMP belum diisi.")
            self.live_status_label.setText("Live: URL RTMP belum diisi.")
            return
        target = url.rstrip("/") + "/" + key if key else url
        size = self._resolve_stream_size()
        audio_device = None
        if self.audio_check.isChecked():
            audio_device = self.audio_device_edit.text().strip() or None
            if audio_device is None:
                self._append_log("Perangkat audio kosong; live berjalan tanpa audio.")
        self._live_last_error = None
        streamer = RtmpStreamer(
            target, size, fps=30, audio_device=audio_device,
            bitrate_kbps=int(self.bitrate_spin.value()),
            log=self._bridge.log.emit,
            on_error=self._bridge.stream_failed.emit,
        )
        try:
            streamer.start()
        except Exception as exc:
            self._append_log(f"Live gagal dimulai: {exc}")
            self.live_status_label.setText(f"Live: gagal - {exc}")
            return
        self.streamer = streamer
        self.pipeline.set_frame_sink(streamer.offer)
        self._set_live_controls(stopping=False, running=True)
        self.live_status_label.setText(
            f"Live: mengirim ke {size[0]}x{size[1]} @ 30 fps"
            + (" + audio" if audio_device else " (tanpa audio)"))
        self._append_log(f"Live dimulai ({size[0]}x{size[1]} @ 30 fps, bitrate {self.bitrate_spin.value()} kbps).")
        self.header_state.setText("Live")

    def _stop_live(self, reason: str | None = None) -> None:
        streamer = self.streamer
        if streamer is None or self._live_stopping:
            return
        self._live_stopping = True
        self.streamer = None
        if self.pipeline is not None:
            self.pipeline.set_frame_sink(None)
        if reason:
            self._append_log(reason)
        self.live_status_label.setText("Live: menghentikan...")
        self._set_live_controls(stopping=True, running=False)
        self._run_task("stop_live", lambda: streamer.stop())

    def _on_stream_failed(self, message: str) -> None:
        self._live_last_error = message
        self._append_log(f"[Live] Gagal: {message}")
        self.live_status_label.setText(f"Live: GAGAL - {message[:120]}")
        if self.streamer is not None:
            self._stop_live()

    def _update_live_status(self) -> None:
        if self.streamer is None or self._live_stopping:
            return
        status = self.streamer.status()
        if status.get("running"):
            size = self._resolve_stream_size()
            self.live_status_label.setText(
                f"Live: mengirim ({status.get('frames', 0)} frame, {size[0]}x{size[1]} @ 30 fps)")
        elif status.get("error"):
            self.live_status_label.setText(f"Live: GAGAL - {str(status.get('error'))[:120]}")

    # ----------------------------------------------------------------- close
    def closeEvent(self, event) -> None:
        self._closing = True
        self._poll_timer.stop()
        self._live_timer.stop()
        self._preview_timer.stop()
        with self._preview_lock:
            self._preview_pending = None
        self._save_settings()

        pipeline = self.pipeline
        if pipeline is not None:
            self.pipeline = None
            pipeline.set_frame_sink(None)
            pipeline.stop(timeout=3.0)

        streamer = self.streamer
        if streamer is not None:
            self.streamer = None
            try:
                streamer.stop()
            except Exception:
                pass

        deadline = time.time() + 8.0
        while self._voice_busy and time.time() < deadline:
            QApplication.processEvents()
            time.sleep(0.05)
        try:
            if self._voice_touched or self.voice.server_pid:
                self.voice.shutdown()
        except Exception:
            pass
        event.accept()


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv if argv is None else argv
    app = QApplication.instance() or QApplication(argv)
    app.setApplicationName(APP_NAME)
    window = MainWindow()
    window.show()
    autoclose = os.environ.get("KINALIVE_APP_AUTOCLOSE_MS")
    if autoclose:
        QTimer.singleShot(int(autoclose), window.close)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
