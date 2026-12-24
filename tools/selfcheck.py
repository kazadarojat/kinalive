"""Tes mandiri offline (tidak terhubung ke Internet, tidak memerlukan uang): konfigurasi / tanda tangan token / klausa / matematika PCM / isi permintaan sesi / garis besar sintaksis halaman.

Metode yang berjalan (direktori root proyek): .venv\\Scripts\\python.exe tools\\selfcheck.py
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import io
import json
import pathlib
import subprocess
import sys
import tempfile
import wave
import zlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import config as appconf                 # noqa: E402
from src import rtc_tokens                        # noqa: E402
from src.llm import SentenceStream, clean_for_speech, strip_think  # noqa: E402
from src.tts import audio                         # noqa: E402
from src.vidu import signaling                    # noqa: E402
from src.engine import Engine                     # noqa: E402

PASS = 0
FAIL = 0


def check(name: str, cond: bool, detail: str = ""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [ok] {name}")
    else:
        FAIL += 1
        print(f"  [X]  {name}  {detail}")


def t_config():
    print("== Konfigurasi ==")
    c = appconf.load()
    ak = str((c.get("vidu") or {}).get("api_key") or "")
    check("config.json dapat dibaca dan merupakan dict", isinstance(c, dict))
    v = c.get("vidu") or {}
    check("vidu.api_key format vda_ atau kosong", ak == "" or ak.startswith("vda_"), ak[:12])
    check("vidu.host diisi", bool(v.get("host")))
    check("Endpoint sesi default = /live/s_avatar/component",
          (v.get("create_path") or "/live/s_avatar/component") == "/live/s_avatar/component")
    check("Jalur WS default berisi external-lives", "external-lives" in (v.get("ws_path") or "/live/external-lives"))
    check("tts.voices_dir dikonfigurasi", bool((c.get("tts") or {}).get("voices_dir")))
    av = c.get("avatar") or {}
    check("avatar memiliki field avatar_id dan image_uri",
          isinstance(av, dict) and "avatar_id" in av and "image_uri" in av)


def t_tokens():
    print("== Tanda tangan token RTC ==")
    tok = rtc_tokens.artc_token("app", "key", "ch", "uid", 123)
    expect = hashlib.sha256(b"appkeychuid123").hexdigest()
    check("Vektor ARTC concat-sha256", tok == expect, tok)
    env = rtc_tokens.build_artc_join_envelope("app", "ch", "uid", tok, 123)
    obj = json.loads(env)
    check("bidang amplop authinfo", set(obj) == {"appid", "channelid", "userid", "timestamp", "token", "gslb"})
    sig = rtc_tokens.sign_artc("app", "key", "ch", "uid", 60, "concat_json")
    check("sign_artc concat_json mengembalikan string amplop", json.loads(sig["token"])["token"] ==
          hashlib.sha256(f"appkeychuid{sig['timestamp']}".encode()).hexdigest())
    raw = rtc_tokens.sign_artc("app", "key", "ch", "uid", 60, "raw")
    check("sign_artc mentah mengembalikan hex mentah", len(raw["token"]) == 64)
    b64 = rtc_tokens.sign_artc("app", "key", "ch", "uid", 60)
    obj = json.loads(base64.b64decode(b64["token"]))
    check("Token ARTC defaultnya adalah Base64", b64["shape"] == "authinfo_b64")
    check("kolom authinfo_b64 sudah selesai", set(obj) == {"appid", "channelid", "nonce", "timestamp", "token", "userid"})
    check("authinfo_b64 menggunakan tanda tangan SHA-256 yang disambung",
          obj["token"] == hashlib.sha256(f"appkeychuid{obj['timestamp']}".encode()).hexdigest())
    with_nonce = rtc_tokens.artc_authinfo_b64("app", "key", "ch", "uid", 60, nonce="fixture")
    obj = json.loads(base64.b64decode(with_nonce["token"]))
    check("Tanda tangan ARTC mengandung nonce",
          obj["token"] == hashlib.sha256(f"appkeychuidfixture{obj['timestamp']}".encode()).hexdigest())
    legacy = rtc_tokens.sign_artc("app", "key", "ch", "uid", 60, "hmac_b64")
    fields = json.loads(base64.b64decode(legacy["token"]))
    signature = fields.pop("token")
    want = hmac.new(b"key", json.dumps(fields).encode(), hashlib.sha256).hexdigest()
    check("Hmac_b64 secara eksplisit mempertahankan tanda tangan lama", signature == want)
    usig = rtc_tokens.trtc_usersig("1600161190", "secret", "uid1", 3600)
    # Varian pemulihan base64 → zlib → json → hitung ulang hmac
    b = usig.replace("*", "+").replace("-", "/").replace("_", "=")
    payload = json.loads(zlib.decompress(base64.b64decode(b)))
    content = (f"TLS.identifier:{payload['TLS.identifier']}\nTLS.sdkappid:{payload['TLS.sdkappid']}\n"
               f"TLS.time:{payload['TLS.time']}\nTLS.expire:{payload['TLS.expire']}\n")
    want = base64.b64encode(hmac.new(b"secret", content.encode(), hashlib.sha256).digest()).decode()
    check("Ulasan hmac TRTC UserSig TLS2.0", payload["TLS.sig"] == want)
    multi = rtc_tokens.sign_viewers("trtc", {"trtc": {"sdk_app_id": "1600161190", "secret_key": "secret"}},
                                    "chx", ["a", "b"])
    check("sign_viewers banyak pengguna", set(multi) == {"a", "b"})
    try:
        rtc_tokens.sign_viewers("agora", {}, "c", ["u"])
        check("agora dengan jelas melaporkan bahwa itu tidak mendukung", False)
    except RuntimeError:
        check("agora dengan jelas melaporkan bahwa itu tidak mendukung", True)


def t_sentences():
    print("== Klausul / Pembersihan ==")
    s = SentenceStream()
    out = []
    out += s.feed("Halo. ini ")
    out += s.feed("hari yang menyenangkan!")
    out += s.feed(" benar")
    tail = s.flush()
    check("klausa jeda yang kuat", out == ["Halo.", "ini hari yang menyenangkan!"], str(out + [tail]))
    check("finishing rata", tail == "benar")
    s2 = SentenceStream(soft_min=24, hard_max=80)
    check("Jeda lemah terlalu pendek dan tidak merusak kalimat", s2.feed("pendek, kalimat") == [])
    prefix = "kalimat panjang tanpa tanda baca" * 5                       # 25 kata tanpa tanda baca
    out2 = s2.feed(prefix + ", paruh kedua kalimat")
    check("Jeda yang lemah cukup lama untuk membentuk sebuah kalimat", out2 == ["pendek, kalimat" + prefix + ","], str(out2))
    out2b = s2.feed(".")
    check("Residual terus menguat setelah jeda lemah", out2b == ["paruh kedua kalimat."], str(out2b))
    s3 = SentenceStream()
    long_run = "kata" * 90
    out3 = s3.feed(long_run)
    check("Pelepasan wajib item ekstra panjang tanpa tanda baca",
          len(out3) == 7 and all(len(x) == 45 for x in out3), str([len(x) for x in out3]))
    check("strip_think", strip_think("<think>abc</think>Halo") == "Halo")
    check("clean_for_speech", clean_for_speech("*Bagus* #bar`x`") == "Bagus barx")


def t_audio():
    print("== PCM / ffmpeg ==")
    check("48 byte/mdtk", audio.BYTES_PER_MS == 48)
    check("100ms bisu = 4800B", len(audio.silence_pcm(100)) == 4800)
    chunks = list(audio.chunk_pcm(b"\x00" * 12000, 100))
    sizes = [len(c) for c, _ in chunks]
    check("potongan terbelah 4800/4800/2400", sizes == [4800, 4800, 2400], str(sizes))
    # Buat wav 440Hz 0,3 detik → decoding ffmpeg → panjang ≈ 0,3 detik (±80 md)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(44100)
        import math
        frames = b"".join(int(12000 * math.sin(2 * math.pi * 440 * i / 44100)).to_bytes(2, "little", signed=True)
                          for i in range(13230))
        w.writeframes(frames)
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.write(buf.getvalue()); tmp.close()
    pcm = audio.decode_to_pcm(src_path=tmp.name)
    sec = audio.pcm_seconds(pcm)
    check("ffmpeg memecahkan kode 44.1k→24k", abs(sec - 0.3) < 0.08, f"{sec:.3f}s")
    wav2 = audio.wav_bytes(b"\x00" * 9600)
    check("wav_bytes dapat dibaca kembali oleh modul wave", wave.open(io.BytesIO(wav2)).getframerate() == 24000)
    pathlib.Path(tmp.name).unlink(missing_ok=True)


def t_body():
    print("== Isi permintaan sesi ==")
    eng = Engine.__new__(Engine)   # Jangan jalankan __init__, pinjam saja _build_body
    conf = json.loads(json.dumps(appconf.load()))
    conf["rtc"] = {
        "mode": "customer", "managed_provider": "", "managed_recording": False,
        "customer_provider": "artc",
        "artc": {"app_id": "demo-app", "app_key": "demo-key"},
        "trtc": {"sdk_app_id": "1600161190", "secret_key": "demo-secret"},
    }
    orig_load = appconf.load
    appconf.load = lambda: conf
    try:
        body, extra = eng._build_body({"mode": "managed", "avatar_id": "demo-avatar"})
        check("dikelola: bidang model/gambar/avatar/aksi selesai",
              body.get("model") in ("vidu-s2", "vidu-s1") and "managed_rtc" in body
              and ("image_uri" in body or "avatar_id" in body), json.dumps(body, ensure_ascii=False)[:120])
        check("dikelola tanpa customer_rtc", "customer_rtc" not in body)
        body2, extra2 = eng._build_body({"mode": "customer", "avatar_id": "demo-avatar"})
        cr = body2.get("customer_rtc") or {}
        check("pelanggan: penyedia/saluran/pengguna/token",
              cr.get("provider") in ("artc", "trtc") and cr.get("channel_id") and cr.get("user_id") and cr.get("token"),
              json.dumps({k: (v[:16] + "…" if isinstance(v, str) and len(v) > 16 else v) for k, v in cr.items()}))
        check("Pelanggan memiliki tanda tangan di sisi audiens", bool(extra2.get("viewer_sign", {}).get("token")))
        if cr.get("provider") == "artc":
            check("seni pelanggan dengan app_id", bool(cr.get("app_id")))
    finally:
        appconf.load = orig_load


def t_signaling():
    print("== Enkapsulasi sinyal ==")
    env = signaling.envelope(9, "123", {"text_msg": {}}, "c1", 3)
    check("bidang amplop", set(env) == {"type", "live_id", "conn_id", "seq_id", "payload"})
    check("protokol penyelarasan konstan", (signaling.TYPE_CONN_INIT, signaling.TYPE_CONN_INIT_ACK,
                           signaling.TYPE_HANGUP, signaling.TYPE_FORCE_HANGUP,
                           signaling.TYPE_INTERRUPT, signaling.TYPE_INPUT_TEXT,
                           signaling.TYPE_OUTPUT_TEXT) == (1, 2, 5, 6, 7, 9, 10))


def t_voices():
    print("== Perpustakaan Preset Suara ==")
    eng = Engine.__new__(Engine)
    voices = eng._voices()
    names = sorted(voices)
    print(f"      Pindai ke {len(names)} Suara OmniVoice yang tersedia: {names}")
    check("voices_dir memindai setidaknya 1 suara", len(names) >= 1)
    cur = (appconf.load().get("tts") or {}).get("voice")
    if cur:
        check(f"Nada default yang dikonfigurasi {cur} ada", cur in voices)


def t_page():
    print("== Halaman Panggung ==")
    html = (ROOT / "stage" / "index.html").read_text(encoding="utf-8")
    check("Halaman tersebut ada dan tidak kosong", len(html) > 5000)
    for probe in ("/api/live/start", "/api/chat", "/api/tts/voice", "joinChannel", "enterRoom",
                  "songGrid", "/api/tts/import-folder", "/api/tts/upload", "/api/tts/delete"):
        check(f"Referensi halaman {probe}", probe in html)
    try:
        node = shutil_which("node")
        if node:
            import os
            js = ("import {readFileSync} from 'fs';"
                  "const h=readFileSync(process.env.PAGE,'utf8');"
                  "const m=h.match(/<script>([\\s\\S]*?)<\\/script>/);"
                  "if(!m) throw new Error('no inline script');"
                  "new Function(m[1]); console.log('js-ok')")
            env = dict(os.environ)
            env["PAGE"] = str(ROOT / "stage" / "index.html")
            r = subprocess.run([node, "--input-type=module", "-e", js],
                               capture_output=True, timeout=30, env=env)
            check("Sintaks JS sebaris (Fungsi baru)", r.returncode == 0,
                  r.stderr.decode("utf-8", "ignore")[:200])
        else:
            print("      (simpul tidak ada di PATH, lewati pemeriksaan sintaksis JS)")
    except Exception as e:  # noqa: BLE001
        print(f"      (Pemeriksaan sintaksis JS dilewati: {e})")


def t_action_sched():
    """Penjadwal tindakan: antrean FIFO berprioritas, jeda per jenis sumber, dan callback aksi manual."""
    print("== Penjadwal tindakan (antrean berprioritas · jeda jendela bernyanyi) ==")
    import asyncio
    import collections

    class FakeSig:
        def __init__(self):
            self.sent: list[str] = []
            self.interrupts = 0

        async def send_input_text(self, content): self.sent.append(content)
        async def interrupt(self): self.interrupts += 1

    def mk(different=0.0, same=0.0, song=0.0, manual=0.0, manual_same=0.0, qmax=3):
        eng = Engine.__new__(Engine)
        eng.phase, eng.sig = "live", FakeSig()
        eng._song_playing = False
        eng._act_last = 0.0
        eng._act_last_text = ""
        eng._act_q = collections.deque()
        eng._act_task = None
        eng._act_merged = 0
        eng._act_dropped = 0
        eng.on_action_fire = None
        eng._choreo_enabled = False
        eng._choreo_pause_until = 0.0
        eng._BLOCK_CACHE = {"mtime": -1, "words": [], "auto": []}
        eng.transcripts = collections.deque(maxlen=50)
        eng.tr_total = 0
        eng._vip_users = {}
        eng._vip_cooldown = {}
        eng.manual_sends = []
        eng._manual_log_write = lambda text: None
        eng.live_id = "test"
        cfg = {"manual_speaking_guard": False, "different": different, "same": same,
               "song": song, "manual": manual, "manual_same": manual_same, "qmax": qmax}
        eng._act_cfg = lambda: dict(cfg)
        return eng

    async def run():
        # ① Tanpa jeda → semua perintah langsung dikirim, tidak ada yang ditangguhkan
        e = mk(0.0, 0.0, 0.0)
        rs = [await e.cmd(t) for t in ("Hati-hati dengan lensanya", "meniupkan ciuman", "makan es krim")]
        check("Semburan tanpa jeda: semua langsung dikirim",
              e.sig.sent == ["Hati-hati dengan lensanya", "meniupkan ciuman", "makan es krim"]
              and not any(r["deferred"] for r in rs), str(e.sig.sent))
        # ② Jendela bernyanyi dengan jeda → yang pertama langsung, sisanya masuk antrean FIFO lalu terkirim berurutan
        e = mk(0.0, 0.0, 0.3, qmax=3)
        e._song_playing = True
        r1 = await e.cmd("A")
        r2 = await e.cmd("B")
        r3 = await e.cmd("C")
        check("Bernyanyi: perintah pertama langsung dikirim",
              e.sig.sent == ["A"] and r1["deferred"] is False, str(e.sig.sent))
        check("Bernyanyi: perintah berikutnya masuk antrean (deferred)",
              bool(r2["deferred"]) and bool(r3["deferred"]) and len(e._act_q) == 2,
              f"{r2} {r3} q={list(e._act_q)}")
        ok = False
        for _ in range(30):
            await asyncio.sleep(0.05)
            if e.sig.sent == ["A", "B", "C"]:
                ok = True
                break
        check("Antrean terkirim berurutan FIFO setelah jeda selesai", ok, str(e.sig.sent))
        # ③ Duplikat dalam antrean tidak ditambahkan dua kali; antrean penuh membuang item paling tidak penting
        e2 = mk(0.0, 0.0, 0.4, qmax=2)
        e2._song_playing = True
        await e2.cmd("A")
        await e2.cmd("B")
        await e2.cmd("B")
        await e2.cmd("C")
        await e2.cmd("D")
        texts = [t for _p, t, _s in e2._act_q]
        check("Antrean: duplikat diabaikan dan antrean penuh dibatasi qmax",
              texts == ["B", "D"] and e2._act_dropped >= 1, f"{texts} dropped={e2._act_dropped}")
        # ④ Callback manual hanya dipicu saat benar-benar terkirim
        e3 = mk(0.0, 0.0, 0.4, qmax=3)
        e3._song_playing = True
        seen: list[str] = []
        e3.on_action_fire = seen.append
        await e3.cmd("Manual-1", source="manual")
        await e3.cmd("Manual-2", source="manual")
        check("Callback manual dipanggil untuk setiap perintah manual terkirim", seen == ["Manual-1", "Manual-2"], str(seen))
        # ⑤ Nilai konfigurasi nyata
        g_all = Engine.__new__(Engine)
        g_all._song_playing, g_all._act_last_text = False, ""
        g_song = Engine.__new__(Engine)
        g_song._song_playing, g_song._act_last_text = True, ""
        ga, gs = g_all._act_gap_for("aksi-a", "auto"), g_song._act_gap_for("aksi-a", "auto")
        print(f"      Konfigurasi action.song_action_gap_s={gs}s / action_gap_s={ga}s")
        check("Jeda konfigurasi legal (0 = mati)", 0 <= gs <= 30 and 0 <= ga <= 30, f"{gs}s / {ga}s")

    asyncio.run(run())


def shutil_which(name):
    import shutil
    return shutil.which(name)


def main() -> int:
    print("Versi komponen CloudDH S2 · Uji mandiri offline \n")
    t_config(); t_tokens(); t_sentences(); t_audio(); t_body(); t_signaling(); t_voices()
    t_action_sched(); t_page()
    print(f"Hasil: {PASS} lulus / {FAIL} gagal")
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
