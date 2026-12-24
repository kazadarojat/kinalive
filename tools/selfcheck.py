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
        "Berhenti-LiveRealtime.cmd",
        "tools/kinalive_realtime.py",
        "tools/selfcheck.py",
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
        "Mulai-Kinalive.cmd",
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


def t_realtime():
    print("== Orkestrator realtime ==")
    m = load_realtime()
    check("default tracking 33 ms", m.FACE_TRACK_MS == "33")
    check("capture wajah 640x480", m.FACE_CAPTURE_SIZE == [640, 480])
    check("chunk suara cepat 60 ms", abs(m.VOICE_CHUNK_FAST - 0.06) < 1e-9)
    check("fallback chunk suara 80 ms", abs(m.VOICE_CHUNK_SAFE - 0.08) < 1e-9)
    check("crossfade/SOLA 10 ms", m.VOICE_CROSSFADE == 0.01 and m.VOICE_SOLA == 0.01)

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
    t_local_pipeline()
    t_language()
    print(f"\nHasil: {PASS} lulus, {FAIL} gagal")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
