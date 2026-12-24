"""Klien LLM (kompatibel dengan OpenAI /chat/completions, streaming) + pemecah kalimat.

Default menunjuk ke resmi DeepSeek (api.deepseek.com + deepseek-chat); base_url/model/key_file
Semuanya ada di config.json. Jika Anda mengubah API di masa mendatang, Anda hanya akan mengubah konfigurasi dan bukan kodenya. urutan penguraian kunci:
 1. File teks yang ditunjuk oleh llm.key_file (seperti E:\\deepseek-works\\vidu-dh\\deepseek-key.txt)
 2. Variabel lingkungan DEEPSEEK_API_KEY
Output streaming kalimat edge-to-edge: setiap kali sebuah kalimat selesai, kalimat tersebut diserahkan untuk sintesis. Keterlambatan kata pertama ≈ LLM waktu kalimat pertama + satu TTS.
"""
from __future__ import annotations

import asyncio
import collections
import json
import os
import pathlib
import re

import httpx

try:
    import certifi
    _VERIFY = certifi.where()
except Exception:
    _VERIFY = True

_THINK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)
_MD_NOISE_RE = re.compile(r"[*_#`>\[\]~|]")

# Jeda kuat (harus terbagi menjadi beberapa kalimat) dan jeda lemah (bila kalimat cukup panjang)
STRONG_ENDS = ".!?;"
SOFT_ENDS = ","


def strip_think(text: str) -> str:
    return _THINK_RE.sub("", text).strip()


def clean_for_speech(text: str) -> str:
    """Bersihkan noise penurunan harga dan spasi berlebih sebelum dimasukkan ke TTS."""
    t = _MD_NOISE_RE.sub("", text)
    # 29-10-2026: Jeda baris/tab harus selalu diperlakukan sebagai spasi, jika tidak, jeda baris yang digunakan dalam penyusunan huruf model akan menjadi "akhir kalimat" dan memotong kata menjadi dua
    t = re.sub(r"[\r\n\t]+", " ", t)
    t = re.sub(r"[ ]{2,}", " ", t)
    return t.strip()


class SentenceStream:
    """Klausa tambahan: feed (teks tambahan) → daftar kalimat lengkap yang disusun dalam babak ini; siram() berakhir.

 Aturan (diperketat pada 13-10-2026, keputusan pengguna: dipotong sesuai tanda baca, ≤30 kata, waktu sintesis terpendek di setiap putaran):
 Jeda yang kuat segera dibagi menjadi kalimat; jeda lemah hanya dibagi ketika ≥ soft_min(10) kata telah terakumulasi (koma yang terlalu pendek terpotong
 Iramanya akan rusak); jika buffer melebihi hard_max(30), karakter akan dipaksa untuk dilepaskan (string panjang tanpa tanda baca).
    """

    def __init__(self, soft_min: int = 10, hard_max: int = 45):   # 29-10-2026: 30→45, menyisakan interval mundur untuk titik tanda baca
        self.buf = ""
        self.soft_min = soft_min
        self.hard_max = hard_max

    def feed(self, delta: str) -> list[str]:
        self.buf += delta or ""
        out: list[str] = []
        while True:
            cut = -1
            soft = False
            for i, ch in enumerate(self.buf):
                if ch in STRONG_ENDS:
                    cut, soft = i, False
                    break
                if ch in SOFT_ENDS and i + 1 >= self.soft_min:
                    cut, soft = i, True
                    break
            if cut < 0:
                if len(self.buf) > self.hard_max:   # Intinya: pelepasan paksa
                    # 29-10-2026: Jangan tekan kata ke-N untuk memotong (kata itu akan terpecah dalam kalimat) → kembali ke tanda baca/spasi terdekat
                    n = self.hard_max
                    cut_at = max(self.buf.rfind(c, 0, n) for c in SOFT_ENDS)
                    sp = self.buf.rfind(" ", 0, n)
                    if cut_at < 6:
                        cut_at = sp if sp >= 6 else n - 1
                    out.append(self.buf[:cut_at + 1].strip())
                    self.buf = self.buf[cut_at + 1:]
                    continue
                break
            piece = self.buf[:cut + 1].strip()
            self.buf = self.buf[cut + 1:]
            if piece:
                out.append(piece)
            if soft:
                continue
        return out

    def flush(self) -> str:
        tail = self.buf.strip()
        self.buf = ""
        return tail


def merge_for_tts(pieces: list[str], min_chars: int = 30, first_min: int = 14) -> list[str]:
    """Gabungkan hasil klausa** menjadi unit sintesis yang lebih panjang** (Paket Pengguna B 17-10-2026).

 Latar Belakang: Setiap paragraf perlu menjalankan sintesis GPU lengkap (pengukuran sebenarnya adalah 1,9~3,5 detik), dan kalimat pendek sekitar 10 kata hanya menghasilkan audio ~2 detik.
 Selama sintesis serial, antrian tidak dapat diisi → Ada spasi pendek di antara setiap klausa pendek, dan pengalaman mendengarkan adalah "satu jam demi satu".
 Gabungkan menjadi beberapa bagian yang lebih besar: panggilan GPU 2~3 kali lebih sedikit, setiap bagian audio lebih panjang, dan jarak antar kalimat pada dasarnya hilang.

 Ambang batas dua tingkat (dengan mempertimbangkan kecepatan pembukaan):
 · **Blok pertama** akan dilepaskan ketika mencapai `first_min` (default 14 karakter) - jangan memperlambat pembukaan Anda hanya untuk menghemat panjang;
 · Setelah itu, setiap blok disimpan ke `min_chars` (default 30 karakter) sebelum dirilis.
    """
    out: list[str] = []
    buf = ""
    for s in (pieces or []):
        s = s or ""
        if not s.strip():
            continue
        buf += s
        target = first_min if not out else min_chars
        if len(buf) >= max(6, target):
            out.append(buf)
            buf = ""
    if buf:
        out.append(buf)
    return out or [""][:0]


def split_for_tts(text: str, soft_min: int = 10, hard_max: int = 30) -> list[str]:
    """Segmentasi batch: Seluruh teks dipotong menjadi unit sintesis TTS sekaligus (aturan yang sama seperti streaming SentenceStream).
 Digunakan untuk membaca ulang komentar live/membuka langsung jalur "dapatkan semuanya" semacam ini - ternyata seluruh jalur diumpankan ke synth,
 Paket pertama teks panjang lambat dan fragmentasi kalimat tidak terkendali (masukan pengguna 13-10-2026)."""
    t = clean_for_speech(text or "")
    if not t:
        return []
    ss = SentenceStream(soft_min, hard_max)
    out = [s for s in ss.feed(t) if s.strip()]
    tail = ss.flush()
    if tail.strip():
        out.append(tail)
    return out or [t]


class LLMClient:
    def __init__(self, conf_get):
        self._conf_get = conf_get          # () -> bagian konfigurasi llm (konfigurasi perubahan panas segera berlaku)
        # 30-10-2026: Ternyata maxlen=32 (16 putaran), dan history_turns hampir mati setelah disesuaikan menjadi 15 - menyisakan margin dua kali lipat
        self.history: collections.deque = collections.deque(maxlen=48)
        # Statistik game ini (01-11-2026 Pengguna meminta "Tampilkan berapa banyak token yang dikonsumsi dalam game ini")
        self.usage = {"prompt": 0, "completion": 0, "total": 0, "calls": 0}
        self.turn_count = 0          # Ingat berapa putaran yang telah digunakan (setel ulang ke nol saat memberi hadiah, buat "hitung mundur palsu")

    # ---- konfigurasi / kunci ----

    def conf(self) -> dict:
        return self._conf_get() or {}

    def api_key(self) -> str:
        c = self.conf()
        kf = (c.get("key_file") or "").strip()
        if kf:
            try:
                k = pathlib.Path(kf).read_text(encoding="utf-8").strip()
                if k:
                    return k
            except Exception:
                pass
        return (os.environ.get("DEEPSEEK_API_KEY") or "").strip()

    def system_prompt(self) -> str:
        """Prioritas persona: personas/<id>.json ditunjuk oleh config.llm.persona > llm.system_prompt.
 (29-10-2026 Pustaka karakter: Mendukung koeksistensi beberapa set karakter, beralih dalam pengaturan)"""
        from . import personas as _per
        conf = self.conf()
        p = _per.active_prompt(conf)
        if p:
            return p
        return conf.get("system_prompt") or "Kamu adalah asisten avatar digital berbahasa Indonesia."

    def _messages(self, user_text: str) -> list[dict]:
        msgs = [{"role": "system", "content": self.system_prompt()}]
        msgs.extend(self.history)
        msgs.append({"role": "user", "content": user_text})
        return msgs

    # ---- Panggilan streaming ----

    async def stream(self, user_text: str, record: bool = True):
        """menghasilkan teks tambahan; secara otomatis menulis soal dan jawaban ke dalam riwayat setelah selesai (tidak ditulis jika catatan=Salah). Pengecualian dilemparkan ke atas.

 record=False digunakan untuk panggilan yang dimulai oleh sistem itu sendiri (mengobrol aktif saat idle, dll.) - prompt semacam itu bukan untuk audiens
 Jika dikatakan demikian, menuliskannya ke dalam sejarah akan mencemari konteksnya (ditemukan pada 29-10-2026)."""
        c = self.conf()
        key = self.api_key()
        if not key:
            raise RuntimeError(f"Kunci LLM tidak ditemukan (key_file={c.get('key_file')!r} dan tidak ada DEEPSEEK_API_KEY)")
        base = (c.get("base_url") or "https://api.deepseek.com").rstrip("/")
        body = {
            "model": c.get("model") or "deepseek-chat",
            "messages": self._messages(user_text),
            "stream": True,
            "temperature": float(c.get("temperature", 0.7)),
            "max_tokens": int(c.get("max_tokens", 300)),
            # 01-11-2026: Biarkan respons streaming membawa penggunaan (jika tidak, Anda tidak akan mendapatkan penggunaan token)
            "stream_options": {"include_usage": True},
        }
        # Sakelar mode berpikir (10-10-2026): Model baru resmi (deepseek-flash) mengaktifkan pemikiran secara default dan upaya=tinggi,
        # Rantai pemikiran akan memakan max_tokens kecil dan mengembalikan konten kosong → Balasan singkat komentar live harus dinonaktifkan secara eksplisit.
        _think = (c.get("thinking") or "").strip().lower()
        if _think in ("enabled", "disabled"):
            body["thinking"] = {"type": _think}
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        url = base + "/chat/completions"
        full: list[str] = []
        timeout = httpx.Timeout(30.0, read=300.0)

        # ── Coba Lagi + Ubah model (30-10-2026) ────────────────────────────────
        # Kesalahan online nyata: DeepSeek intermiten 503 "Layanan terlalu sibuk" / batas waktu baca habis,
        # Ternyata jika gagal sekali, seluruh balasan akan dibuang → Yang akan dilihat penonton adalah "Dia terjebak dan berhenti bicara."
        # Sekarang: Coba lagi model yang sama 2 kali → tekan llm.fallback_models lagi untuk mengubah model → buang setelah gagal.
        _primary = body.get("model") or "deepseek-chat"
        _fb = [m for m in ((c.get("fallback_models") or ["deepseek-v4-pro"])) if m and m != _primary]
        _models = [_primary] + _fb
        _retry_codes = {429, 500, 502, 503, 504}
        _last_err: Exception | None = None

        async def _run_once(model: str):
            body["model"] = model
            async with client.stream("POST", url, headers=headers, json=body) as r:
                if r.status_code >= 400:
                    text = (await r.aread()).decode("utf-8", "ignore")
                    e = RuntimeError(f"LLM HTTP {r.status_code}: {text[:300]}")
                    e.status = r.status_code          # type: ignore[attr-defined]
                    raise e
                async for line in r.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        obj = json.loads(payload)
                    except Exception:
                        continue
                    _u = obj.get("usage")
                    if isinstance(_u, dict):
                        self.usage["prompt"] += int(_u.get("prompt_tokens") or 0)
                        self.usage["completion"] += int(_u.get("completion_tokens") or 0)
                        self.usage["total"] += int(_u.get("total_tokens") or 0)
                        self.usage["calls"] += 1
                    delta = ((obj.get("choices") or [{}])[0].get("delta") or {})
                    piece = delta.get("content") or ""
                    if piece:
                        yield piece

        async with httpx.AsyncClient(verify=_VERIFY, timeout=timeout) as client:
            _done = False
            for _mi, _model in enumerate(_models):
                for _attempt in range(2):
                    _got = False
                    try:
                        async for _piece in _run_once(_model):
                            _got = True
                            full.append(_piece)
                            yield _piece
                        _done = True
                        break
                    except Exception as _e:            # noqa: BLE001
                        _code = getattr(_e, "status", None)
                        _retryable = (_code in _retry_codes) or isinstance(
                            _e, (httpx.TimeoutException, httpx.ConnectError, httpx.ReadError))
                        if _got or not _retryable:
                            raise                     # Kesalahan sudah diucapkan / tidak dapat dicoba lagi → jangan coba lagi
                        _last_err = _e
                        print(f"[llm] ⚠ {_model} Tidak.{_attempt+1}gagal ({type(_e).__name__}"
                              f"{' ' + str(_code) if _code else ''}) → "
                              f"{'Coba lagi' if _attempt == 0 else 'Ubah ke model berikutnya'}", flush=True)
                        await asyncio.sleep(0.45 if _attempt == 0 else 0.9)
                if _done:
                    break
            if not _done and _last_err is not None:
                raise _last_err
        reply = strip_think("".join(full))
        if reply:
            if record:
                self.turn_count += 1
                self.history.append({"role": "user", "content": user_text})
                self.history.append({"role": "assistant", "content": reply})

    def trim_history(self):
        """Dipotong oleh history_turns (2 entri/putaran)."""
        turns = int(self.conf().get("history_turns", 15))
        while len(self.history) > turns * 2:
            self.history.popleft()

    def reset_stats(self) -> None:
        """Di awal permainan ini: penggunaan token dan jumlah putaran memori diatur ulang ke nol."""
        self.usage = {"prompt": 0, "completion": 0, "total": 0, "calls": 0}
        self.turn_count = 0

    def reset_turns(self) -> None:
        """Seseorang memberi hadiah → memori "hitung mundur palsu" kembali ke jaringan penuh (sejarah sebenarnya tidak bergerak)."""
        self.turn_count = 0

    def reset_history(self):
        self.history.clear()
