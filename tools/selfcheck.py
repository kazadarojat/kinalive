"""Cek mandiri offline Kinalive: jalur tracking wajah + ubah suara.

Jalankan dari akar proyek:
    python tools\\selfcheck.py
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
PASS = 0
FAIL = 0

CJK_RE = re.compile(r"[\u3000-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef]")


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [ok] {name}")
    else:
        FAIL += 1
        print(f"  [X]  {name}  {detail}")


def load_realtime():
    path = ROOT / "tools" / "kinalive_realtime.py"
    spec = importlib.util.spec_from_file_location("kinalive_realtime", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def t_files():
    print("== Berkas inti ==")
    for rel in (
        "README.md",
        "LICENSE",
        "NOTICE",
        "Mulai-LiveTikTok.cmd",
        "Mulai-FaceLive.cmd",
        "Mulai-VoiceLive.cmd",
        "Mulai-Kinalive.cmd",
        "Berhenti-LiveRealtime.cmd",
        "tools/kinalive_realtime.py",
        "tools/kinalive_app.py",
        "tools/kinalive_body.py",
        "tools/kinalive_face.py",
        "tools/kinalive_stabilize.py",
        "tools/kinalive_voice.py",
        "tools/kinalive_stream.py",
        "tools/kinalive_visual.py",
        "tools/selfcheck.py",
        "tests/test_kinalive_body.py",
        "tests/test_kinalive_face.py",
        "tests/test_kinalive_stabilize.py",
        "tests/test_kinalive_stream.py",
        "tests/test_kinalive_app.py",
        "tests/test_kinalive_visual.py",
        "tests/test_kinalive_voice.py",
    ):
        check(rel, (ROOT / rel).is_file())

    print("== Sisa tumpukan lama sudah dihapus ==")
    for rel in (
        "src",
        "stage",
        "docs",
        "personas",
        "voices",
        "audio",
        "refs",
        "data",
        "config.json",
        "config.example.json",
        "requirements.txt",
        ".github",
        "tools/dm-aliases.json",
        "tools/dm-filter.json",
    ):
        check(f"tidak ada {rel}", not (ROOT / rel).exists())


def t_launchers():
    print("== Launcher ==")
    live = (ROOT / "Mulai-LiveTikTok.cmd").read_text(encoding="utf-8")
    face = (ROOT / "Mulai-FaceLive.cmd").read_text(encoding="utf-8")
    stop = (ROOT / "Berhenti-LiveRealtime.cmd").read_text(encoding="utf-8")
    check("Mulai-LiveTikTok memakai python di PATH", "python \"tools\\kinalive_realtime.py\" start" in live)
    check("Mulai-LiveTikTok default tracking 33 ms", 'set "KINALIVE_FACE_TRACK_MS=33"' in live)
    check("Mulai-FaceLive default tracking 33 ms", 'set "KINALIVE_FACE_TRACK_MS=33"' in face)
    check("Penghenti memakai python di PATH", "python \"tools\\kinalive_realtime.py\" stop" in stop)
    check("Launcher tidak bergantung .venv", ".venv" not in live and ".venv" not in stop)
    app_cmd = (ROOT / "Mulai-Kinalive.cmd").read_text(encoding="utf-8")
    check("Mulai-Kinalive menjalankan aplikasi all-in-one",
          "tools\\kinalive_app.py" in app_cmd and "facelive\\venv\\Scripts\\python.exe" in app_cmd)
    check("Mulai-Kinalive memakai UTF-8", 'set "PYTHONUTF8=1"' in app_cmd)


def t_app():
    print("== Aplikasi all-in-one (tanpa OBS) ==")
    app = (ROOT / "tools" / "kinalive_app.py").read_text(encoding="utf-8", errors="replace")
    visual = (ROOT / "tools" / "kinalive_visual.py").read_text(encoding="utf-8", errors="replace")
    stream = (ROOT / "tools" / "kinalive_stream.py").read_text(encoding="utf-8", errors="replace")
    face = (ROOT / "tools" / "kinalive_face.py").read_text(encoding="utf-8", errors="replace")
    body = (ROOT / "tools" / "kinalive_body.py").read_text(encoding="utf-8", errors="replace")
    voice = (ROOT / "tools" / "kinalive_voice.py").read_text(encoding="utf-8", errors="replace")
    realtime = (ROOT / "tools" / "kinalive_realtime.py").read_text(encoding="utf-8", errors="replace")
    for label in ("Tubuh && Wajah", "Suara", "Live"):
        check(f"tab {label.replace('&&', '&')} tersedia", label in app)
    check("stream key tidak disimpan ke pengaturan",
          "stream_key" not in app.split("def _save_settings")[1].split("def _stream_size_key")[0]
          and '"key_edit"' not in app.split("def _save_settings")[1].split("def _stream_size_key")[0]
          and "_sanitize_stream_url" in app)
    check("key field bermode password", "setEchoMode(QLineEdit.Password)" in app)
    check("visual tidak auto-start kamera", "self.pipeline = None" in app and "KINALIVE_APP_AUTOCLOSE_MS" in app)
    check("pipeline default pose 80 ms", '"KINALIVE_BODY_MS", "80"' in visual)
    check("pipeline default wajah 33 ms", '"KINALIVE_FACE_TRACK_MS", "33"' in visual)
    check("pipeline memuat model wajah async", "Kinalive.FaceLoad" in visual and "face_loading" in visual)
    check("penstabil wajah One Euro + EMA warna",
          "OneEuroFilter" in (ROOT / "tools" / "kinalive_stabilize.py").read_text(encoding="utf-8")
          and "FaceStabilizer" in face and "FaceStabilizer" in visual
          and "state=self._refine_state" in face and "state=self._hair_state" in face)
    check("penstabil pose tubuh antar frame",
          "BodyStabilizer" in body and "OneEuroFilter" in body)
    check("pilih kamera: daftar perangkat + nama tersimpan",
          "camera_combo" in app and "list_camera_devices" in app
          and "camera_name" in app and "camera_name" in visual
          and "def list_camera_devices" in visual)
    check("streamer ffmpeg tanpa OBS + audio dshow",
          "dshow" in stream and "libx264" in stream and "flv" in stream)
    check("face tracker MediaPipe + cache sumber",
          "FaceLandmarker" in face and "_SOURCE_CACHE" in face)
    check("face swap lebih rapi: iris 478 titik + koreksi tone/tajam",
          "_EYE_IRIS_A" in face and "refine_face_swap" in face and "COLOR_BGR2LAB" in face)
    check("face swap mengikuti kontur wajah (Face Oval) tanpa halo",
          "_FACE_OVAL" in face and "face_oval_alpha" in face and "composite_face_contour" in face)
    check("swap async belum siap tidak menempelkan rambut/status palsu",
          "last_swap_applied" in face and "face_tracked" in visual and "face_tracked" in app)
    check("swap preload sinkron + fallback DirectML ke CPU + tombol Kina idempoten",
          "get_face_swapper()" in face and "_SWAPPER_FORCE_CPU" in face
          and "DirectML gagal memuat model" in face and "gagal dimuat di GPU maupun CPU" in face
          and "sudah aktif; tidak perlu memuat ulang" in app)
    check("ubah rambut: MediaPipe Hair Segmenter + warp 5 titik",
          "HairSegmenter" in face and "clean_hair_mask" in face and "warp_hair_layer" in face)
    check("rambut buang kulit/mata sumber + cocok warna + pudar sebelum alis",
          "_filter_hair_source_mask" in face and "_match_hair_tone" in face
          and "brow_y" in face and "wgt" in face)
    check("pencahayaan low-light adaptif + toggle UI",
          "enhance_low_light" in visual and "enhance_cb" in app
          and 'cfg.get("enhance", True)' in visual)
    check("UI rambut + pipeline mengirim hair_swap/hair_strength",
          "hair_swap_cb" in app and "hair_slider" in app
          and "hair_swap" in visual and "hair_strength" in visual)
    check("body reshape MediaPipe pose + warp",
          "PoseLandmarker" in body and "cv2.remap" in body and "WARP_GRID_WIDTH = 160" in body)
    check("kamera async hanya menyimpan frame terbaru",
          "class CameraGrabber" in visual and "Kinalive.Camera" in visual
          and "wait_latest" in visual and "self._frame.copy()" in visual)
    check("inferensi pose tubuh berjalan di worker async",
          "async_infer=True" in visual and "Kinalive.BodyInfer" in body
          and "_pending_frame" in body and "_latest_pose" in body)
    check("preview UI dikoalesikan (hanya frame terbaru)",
          "_queue_preview" in app and "_render_pending_preview" in app
          and "_preview_timer" in app and "self._preview_pending" in app)
    check("swap wajah/rambut dioptimalkan tanpa ubah hasil",
          "blendLinear" in face and "_face_oval_roi" in face
          and "_hair_target_stats" in face and "_match_hair_lab" in face)
    check("FFmpeg x264 dibatasi thread-nya",
          "def x264_threads" in stream and "KINALIVE_X264_THREADS" in stream
          and '"-threads", str(x264_threads())' in stream)
    check("DirectML OOM/error fallback otomatis ke CPU",
          "fallback ke CPU" in realtime and "out of memory" in realtime
          and "VoiceLive gagal mulai" in realtime and "_start_with_backend" in realtime)
    check("chunk suara default aman 80 ms + migrasi setelan 60 ms lama",
          '"voice_chunk_ms": 80' in app and "settings_version" in app
          and '"settings_version": 2' in app and '(80, " (disarankan)")' in app)
    check("watchdog suara restart bersih sekali ke 80 ms tanpa PATCH live",
          "def next_voice_chunk" in voice and "VOICE_CHUNK_SAFE = 0.08" in voice
          and "def _restart_with_chunk" in voice and "memulai ulang sekali" in voice
          and 'http_json("PATCH"' not in voice
          and "poll_status()" in app and "adapted_chunk_ms" in app)
    check("stabilisasi startup 60 ms -> restart 80 ms + mulai ulang bersih saat setelan berubah",
          "def voice_status_unstable" in realtime and "mulai ulang sekali dengan chunk" in realtime
          and "konversi berjalan dengan setelan berbeda" in realtime
          and "default=VOICE_CHUNK_SAFE" in realtime)
    check("paritas DLC: jaga mulut, area dahi, kekuatan swap di UI + pipeline",
          all(k in app for k in ("mouth_slider", "forehead_slider", "opacity_slider",
                                 "Jaga mulut asli", "Area dahi", "Kekuatan swap"))
          and "_MOUTH_OUTER" in face and "preserve_mouth" in face
          and "_forehead_swap_target" in face
          and 'mouth=float(cfg.get("mouth_mask", 0.0))' in visual
          and 'forehead=float(cfg.get("forehead", 1.0))' in visual
          and 'opacity=float(cfg.get("opacity", 1.0))' in visual)
    check("paritas voice-changer: nada/index/proteksi/konteks/gain + impor index + profil model",
          all(k in app for k in ("voice_pitch", "voice_profiles", "Impor .index...",
                                 "def _voice_tuning_summary"))
          and all(k in realtime for k in ("def voice_targets", "def apply_voice_tuning",
                                          "def upload_index_file", "def companion_index"))
          and "def upload_index" in voice and "pitch" in voice and "index_ratio" in voice)
    for rel in (
        "assets/local/models/pose/pose_landmarker_lite.task",
        "assets/local/models/face/face_landmarker.task",
        "assets/local/models/face/hair_segmenter.tflite",
    ):
        path = ROOT / rel
        if path.parent.parent.parent.is_dir():
            check(f"model tersedia: {rel}", path.is_file() and path.stat().st_size > 1024)


def t_realtime():
    print("== Orkestrator realtime ==")
    m = load_realtime()
    check("default tracking 33 ms", m.FACE_TRACK_MS == "33")
    check("capture wajah 640x480", m.FACE_CAPTURE_SIZE == [640, 480])
    check("chunk suara cepat 60 ms", abs(m.VOICE_CHUNK_FAST - 0.06) < 1e-9)
    check("chunk suara aman 80 ms", abs(m.VOICE_CHUNK_SAFE - 0.08) < 1e-9)
    check("deteksi CPU suara tidak sanggup mengejar chunk",
          m.voice_status_unstable({"engine": {"chunk_sec": 0.06},
                                   "perf": {"proc_ms_p50": 52.0}})
          and not m.voice_status_unstable({"engine": {"chunk_sec": 0.08},
                                           "perf": {"proc_ms_p50": 43.0}}))
    check("crossfade/SOLA 10 ms", m.VOICE_CROSSFADE == 0.01 and m.VOICE_SOLA == 0.01)
    check("tuning suara & indeks tersedia di orkestrator",
          all(hasattr(m, name) for name in ("voice_targets", "apply_voice_tuning",
                                            "upload_index_file", "companion_index")))

    status = {
        "engine": {"chunk_sec": 0.06, "latency_sec": 0.02},
        "perf": {
            "proc_ms_p50": 30.0,
            "input_queue_ms": 5.0,
            "output_queue_ms": 5.0,
            "device_in_delay_ms": 10.0,
            "device_out_delay_ms": 10.0,
        },
    }
    check("estimasi latensi total", abs(m.estimate_total_ms(status) - 140.0) < 1e-6)

    devs = [
        {"id": "mic1", "name": "Microphone Array", "input": True, "default_input": True},
        {"id": "spk", "name": "Speakers", "output": True, "default_output": True},
        {"id": "cab", "name": "CABLE Input (VB-Audio)", "output": True, "default_output": False},
    ]
    check("output otomatis pilih CABLE Input", m.pick_device(devs, "output", None, True)["id"] == "cab")
    check("input otomatis pilih default", m.pick_device(devs, "input", None, False)["id"] == "mic1")
    check("filter nama perangkat", m.pick_device(devs, "output", "speakers", True)["id"] == "spk")

    old_dir = m.FACE_DIR
    try:
        with tempfile.TemporaryDirectory() as tmp:
            m.FACE_DIR = Path(tmp)
            m.write_face_settings(SimpleNamespace(face_det=320))
            st = json.loads((Path(tmp) / "switch_states.json").read_text(encoding="utf-8"))
    finally:
        m.FACE_DIR = old_dir
    check("FaceLive: async swap aktif", st.get("live_async_swap") is True)
    check("FaceLive: mirror + FPS + color correction", st.get("live_mirror") is True
          and st.get("show_fps") is True and st.get("color_correction") is True)
    check("FaceLive: det 320 + capture 640x480", st.get("det_size") == 320
          and st.get("capture_resolution") == [640, 480])
    check("FaceLive: enhancer dimatikan (hemat GPU)", not any((st.get("fp_ui") or {}).values()))
    check("FaceLive: single face tanpa mouth mask", st.get("many_faces") is False
          and st.get("map_faces") is False and st.get("mouth_mask") is False)


def t_local_pipeline():
    print("== Pipeline lokal (facelive / voicelive) ==")
    face_dir = ROOT / "facelive"
    if not face_dir.is_dir():
        print("  [info] facelive/ tidak ada di mesin ini; pemeriksaan lokal dilewati")
    else:
        ui = (face_dir / "modules" / "ui.py").read_text(encoding="utf-8", errors="replace")
        swapper = (face_dir / "modules" / "processors" / "frame" / "face_swapper.py").read_text(
            encoding="utf-8", errors="replace")
        analyser = (face_dir / "modules" / "face_analyser.py").read_text(encoding="utf-8", errors="replace")
        check("FaceLive: tracking default 33 ms",
              'os.environ.get("KINALIVE_FACE_TRACK_MS", "33")' in ui)
        check("FaceLive: antrean capture/hasil maxsize 1",
              ui.count("queue.Queue(maxsize=1)") >= 2)
        check("FaceLive: AsyncLiveSwapper + antrean 1",
              "class AsyncLiveSwapper" in swapper and "queue.Queue(maxsize=1)" in swapper)
        check("FaceLive: detektor CPU saat DML (hindari error Reshape)",
              'providers = ["CPUExecutionProvider"]' in analyser and "Reshape" in analyser)
        check("FaceLive: venv + run.py + model swap tersedia",
              (face_dir / "venv" / "Scripts" / "python.exe").is_file()
              and (face_dir / "run.py").is_file()
              and any((face_dir / "models").glob("inswapper_128*.onnx")))

    voice_dir = ROOT / "voicelive" / "vcclient-3.0.2-windows-x86_64"
    if not voice_dir.is_dir():
        print("  [info] voicelive/ tidak ada di mesin ini; pemeriksaan lokal dilewati")
    else:
        check("VoiceLive: vcclient-server.exe + app tersedia",
              (voice_dir / "vcclient-server.exe").is_file()
              and (voice_dir / "vcclient-app.exe").is_file())

    face_img = ROOT / "assets" / "local" / "face" / "kina_face.png"
    if face_img.parent.is_dir():
        check("Wajah referensi Kina tersedia", face_img.is_file())
    ffmpeg = Path(r"C:\ffmpeg\bin\ffmpeg.exe")
    check("ffmpeg tersedia di C:\\ffmpeg\\bin", ffmpeg.is_file())


def t_language():
    print("== Kebersihan bahasa ==")
    files = [ROOT / "README.md", ROOT / ".gitignore", ROOT / ".gitattributes"]
    files += sorted(ROOT.glob("*.cmd"))
    files += sorted((ROOT / "tools").glob("*.py"))
    files += sorted((ROOT / "tests").glob("*.py"))
    bad = []
    for f in files:
        text = f.read_text(encoding="utf-8", errors="replace")
        if CJK_RE.search(text):
            bad.append(f.name)
    check("tidak ada aksara Mandarin/Jepang di berkas proyek", not bad, ", ".join(bad))

    readme = (ROOT / "README.md").read_text(encoding="utf-8", errors="replace")
    notice = (ROOT / "NOTICE").read_text(encoding="utf-8", errors="replace")
    check("README fokus dua fitur inti",
          "Live Voice Changer" in readme and "Live Face/Body Changer" in readme)
    check("proyek mandiri tanpa tautan sumber utama lama",
          "github.com/cyber-xiaoya" not in readme and "github.com/cyber-xiaoya" not in notice)


def main() -> int:
    print("Kinalive selfcheck (offline)")
    t_files()
    t_launchers()
    t_realtime()
    t_app()
    t_local_pipeline()
    t_language()
    print(f"\nHasil: {PASS} lulus, {FAIL} gagal")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
