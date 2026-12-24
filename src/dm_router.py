"""dm_router.py — komentar live → perintah secara otomatis memicu perutean (Tahap B, keputusan pengguna 12-10-2026).

Corong:
 Normalisasi pencocokan lokal T0 (hapus judul/permintaan shell/quantifier/modal partikel) + tabel alias → nama tindakan tercapai, nol token nol penundaan
 Penilaian heuristik pra-penyaringan komentar live "Apakah itu terlihat seperti sebuah instruksi", tetapi tidak memerlukan biaya T2
 Panggilan LLM mandiri kompiler T2 (tidak ada riwayat, flash+pemikiran dinonaktifkan, JSON murni): daftar putih slot
 (makan X/minum X/mengambil X + penampilan set tertutup) + intersepsi ganda reguler garis merah → api|tidak ada|tolak
 Mode (diselesaikan oleh pengguna) off=Pilihan murni | konfirmasi=T0 dikirim langsung + Hasil T2 dikirim langsung ke bilah konfirmasi | auto=T2 hasilnya juga langsung dikirim
 Pendinginan global pagar pembatas (cooldown_s, hanya dipicu secara otomatis), garis merah, dugaan antrian (bilah konfirmasi, kedaluwarsa 180 detik)
 10 teratas dihitung saat dipicu, dimasukkan ke dalam tools/dm-stats.json berdasarkan hari, diurutkan berdasarkan 1 hari terakhir (1 hari bergulir)

Aturan besinya: perintahnya diam dan tidak masuk ke memori dialog; obrolan utama LLM tidak akan pernah melihat panggilan apa pun ke modul ini;
 T2 dan obrolan adalah dua panggilan independen. Cache prompt menyimpan salinan terpisah berdasarkan awalan tanpa mengganggu satu sama lain.
"""
from __future__ import annotations

import asyncio
import collections
import json
import pathlib
import re
import time
from datetime import date, timedelta

import httpx

try:
    import certifi
    _VERIFY = certifi.where()
except Exception:                                    # pragma: no cover
    _VERIFY = True

ROOT = pathlib.Path(__file__).resolve().parent.parent
ALIAS_PATH = ROOT / "tools" / "dm-aliases.json"
STATS_PATH = ROOT / "tools" / "dm-stats.json"
# Filter daftar kata (eksternal 2026-10-19): kata-kata yang telah disaring sebelumnya/awalan/akhiran/garis merah/kemasan prop/batasan substring T0 semuanya ada di sini,
# Tidak perlu memulai ulang jembatan saat mengubah kata (tekan mtime hot reading), dan item yang hilang akan kembali ke nilai default bawaan dalam file ini.
FILTER_PATH = ROOT / "tools" / "dm-filter.json"

# Set tertutup penampilan/gaya rambut (keputusan pengguna: hanya ini yang diperbolehkan, tidak terbuka untuk permainan bebas)
STATIC_NAMES = ["rambut kuncir dua", "rambut kuncir tinggi", "rambut sanggul", "rambut kepang",
                "topi baseball terbalik", "jepit pita rambut", "kenakan kacamata hitam", "oleskan lipstik"]

# Garis merah (dinamai berdasarkan pengguna: kategori membuka baju/berpakaian/pakaian renang tidak akan dimasukkan ke ruang live; selebihnya akan mengikuti garis merah ulasan karakter)
REDLINE_RES = [
    r"(?i)\b(?:lepas|buka|tanggal|ganti|pakai)\b.*\b(?:baju|celana|kaus kaki|rok|kostum|baju renang|bikini|pakaian dalam|bra|stoking|sepatu)\b",
    r"(?i)\b(?:baju renang|bikini|telanjang|bugil|porno|pornografi|vulgar|buka kaki|bra|pakaian dalam|prostitusi|jual diri)\b",
    r"(?i)\b(?:politik|presiden|pemerintah|menteri|partai|pemilu|judi|perjudian|kasino|narkoba|narkotika|senjata|bunuh diri|menyakiti diri|menyilet)\b",
]

# Shell permintaan (untuk pra-penyaringan) + tabel pengupasan awalan (coba satu per satu, pengupasan hingga tidak ada lagi) + tabel kata ekor (pengukur/suasana hati/ekor pertanyaan)
SHELL_RE = re.compile(
    r"(?:\b(?:bisa|boleh|mau|ingin|pengen|tolong|bantu|ayo|minta|coba)\b.*\b(?:lihat|tunjukkan|tampilkan|lakuin|peragakan|nyanyi|nari)\b|"
    r"\b(?:aku|saya)\s+(?:mau|ingin|pengen)\b|\b(?:bisa|boleh)\s+tidak\b)", re.I)
PREFIXES = ["aku mau lihat", "aku ingin lihat", "aku mau", "aku ingin", "saya mau lihat", "saya mau", "saya ingin",
            "pengen lihat", "pengen", "mau lihat", "mau", "ingin lihat", "ingin", "tolong dong", "tolong", "coba",
            "boleh", "bisa", "bisakah", "minta", "beri", "berikan", "kasih", "tunjukkan", "tunjukan", "perlihatkan",
            "peragakan", "lakukan", "tampilkan", "buatkan", "keluarkan", "ambil"]
TAIL_WORDS = ["dong", "deh", "sih", "nih", "tuh", "ya", "yah", "kok", "kan", "lho", "loh", "kak", "kakak", "kina",
              "sayang", "please", "tolong", "makasih", "terima kasih", "sekali", "sebentar", "liat", "lihat"]
CALL_RE = re.compile(r"^(kina|kin|kak kina|host|kak|kakak|sayang|cantik)[,\s!?~]*", re.I)

# "Penghubung berurutan" dari instruksi gabungan (diperkenalkan pada 19-10-2026, diperketat setelah diputar pada 20-10-2026):
#   Hanya kata-kata yang benar-benar merangkai dua tindakan yang dipertimbangkan. "Pertama/kemudian/selesai/akhirnya" tidak akan dihitung——
#   Mereka ada di mana-mana dalam obrolan sehari-hari ("Jangan posting dulu", "Kembangkan nanti", "Apakah kamu sudah selesai bernyanyi?"), dan mereka salah menilai pada pandangan pertama.
SEQ_RE = re.compile(r"\b(lalu|kemudian|setelah itu|sesudah itu|selanjutnya|terus|lanjutan)\b", re.I)

# Pra-penyaringan: Hanya jika Anda menekan petunjuk kata kerja/kata benda apa pun Anda akan memasuki T2 (biaya perlindungan), jika Anda tidak menekannya, Anda akan mengobrol.
PREFILTER_WORDS = [
    "makan", "minum", "ambil", "keluarkan", "pakai", "kenakan", "lepas", "ganti", "tampil", "tunjukkan",
    "tunjukan", "perlihatkan", "peragakan", "lakukan", "coba", "minta", "lihat", "tonton", "hati", "cium",
    "peluk", "menari", "tari", "nyanyi", "lagu", "angguk", "geleng", "lambaikan", "putar", "balik",
    "hormat", "semangat", "ikut", "follow", "jentik", "jari", "manja", "lucu", "marah", "kesal",
    "tangis", "sedih", "senyum", "tertawa", "tawa", "julur", "lidah", "malu", "tepuk", "kedip",
    "wink", "regang", "gosok", "usap", "ketuk", "angkat", "plakat", "pinggul", "menyerah", "mengeluh",
    "bosan", "puji", "dukung", "hadiah", "kuncir", "sanggul", "kepang", "topi", "pita", "kucing",
    "anjing", "kura", "hamster", "burung", "ikan", "bunga", "kopi", "teh", "soda", "semangka",
    "lolipop", "es", "burger", "ponsel", "jam", "cermin", "lipstik", "kacamata", "jaket", "mahkota",
    "pipa", "bersin", "bisik", "gugup", "kuku", "jepit", "selfie",
]


def _now() -> float:
    return time.time()


# Pengecualian gerbang waktu (keputusan pengguna pada 13-10-2026): Poin tangan manual/persetujuan manual tidak tunduk pada batas waktu apa pun;
# Pada gilirannya, tindakan manual akan didaftarkan sebagai "baru saja selesai", menekan pemicuan berulang pada jalur otomatis.
MANUAL_SOURCES = ("confirm", "manual", "vip", "choreo")
AUTO_SOURCES = ("t0", "t2", "t2k", "trust")



def _ts() -> str:
    """Stempel waktu log (31-10-2026): Jika terjadi masalah, rekonsiliasi harus berdasarkan waktu (sebelumnya log bisnis tidak punya waktu)."""
    return time.strftime("%H:%M:%S")

class DanmakuRouter:
    def __init__(self) -> None:
        self.engine = None
        self._fetch_names = None              # async() -> list[str] (injeksi jembatan)
        self._conf_get = None                 # () -> dict (injeksi jembatan appconf)
        self._names: set[str] = set()         # Nama tindakan di perpustakaan (penyegaran dinamis)
        self._dict: dict[str, str] = {}       # cocokkan kata → kirim teks
        self._aliases: dict[str, list[str]] = {}
        self._t2_sem = asyncio.Semaphore(2)
        self._last_fire = 0.0
        self._last_fired_text = ""            # Tindakan yang baru saja Anda lakukan (gunakan "baru saja dilakukan" dalam "menyarankan")
        self._fire_hist: dict[str, float] = {}   # Tindakan → waktu pemicu terbaru (menghitung berdasarkan tindakan)
        self._fire_count: dict[str, int] = {}    # Tindakan → Jumlah kumulatif pemicu di bidang ini (untuk jendela kenaikan)
        self._last_suggest = 0.0              # Batas kecepatan baru yang disarankan (maksimum 1 kecepatan baru dalam 6 detik, untuk mencegah bilah konfirmasi menyegarkan layar)
        self._trusted: dict[str, int] = {}    # Instruksi → jumlah konfirmasi pengguna (≥2 dijalankan secara otomatis, dipercaya satu per satu)
        self._pending: list[dict] = []
        self._next_id = 1
        # Buffer perintah komentar live (direnovasi setelah umpan balik pengguna 2026-10-19 bahwa "hanya yang terakhir diproses selama periode puncak"):
        # Ternyata slot tunggal "cakupan terbaru" - dalam siklus 4 detik, pemirsa mengirimkan 8 instruksi berbeda, dan hanya instruksi terakhir yang diproses.
        # Sisanya menghilang secara diam-diam dan tidak diperhitungkan. Sekarang simpan 8 item terbaru: Pindai semuanya untuk setiap pengambilan gambar, T0 (tanpa biaya)**, tekan
        # Kirim sesuai urutan kedatangan; hanya yang tidak pasti yang menghabiskan T2, dan jumlah yang melebihi anggaran dibuang.
        self._inbox: collections.deque = collections.deque(maxlen=8)
        self._inbox_dropped = 0               # Banyaknya antrian yang terjepit pada saat antrian penuh (diagnosis)
        self._t2_skipped = 0                  # Jumlah item yang dilewati karena anggaran T2/tidak ada item yang tercapai (diagnostik)
        # ---- Filter kosakata bacaan panas (alat eksternal/dm-filter.json) ----
        self._filt_mtime = -1.0
        self._filt_data: dict = {}
        # ── Alur perintah (permintaan pengguna 2026-10-14: efek khusus "Perintah tindakan" di kanan tengah layar) ──
        #    terbaru: Beberapa "perintah terbaru yang disederhanakan dari komentar live" (termasuk yang diblokir/ditolak oleh gerbang) untuk tampilan gulir
        #    terakhir: tindakan terbaru **yang sebenarnya dijalankan** (untuk sorotan + hadiah kecil)
        self._cmd_feed: collections.deque = collections.deque(maxlen=24)
        self._last_cmd: dict = {}
        self.stats: dict = {"days": {}}
        self._dirty = False

    # 20-10-2026 Permintaan pengguna: Efek khusus "perintah tindakan" dalam lingkaran di sisi kanan layar ditujukan untuk **penonton** - hanya komentar live yang diposting oleh penonton itu sendiri yang boleh di-scroll
    # Proses diterjemahkan menjadi instruksi dan kemudian dipilih. Pintasan yang diklik secara manual, tindakan yang dilakukan secara acak, dan program dikirim langsung ke Vidu
    # Seharusnya tidak ada yang muncul di sana (penonton akan mengira itu diposting oleh Anda).
    _FEED_HIDDEN_SOURCES = ("manual", "random")

    def _feed_add(self, kind: str, text: str, name: str = "", source: str = "") -> None:
        """Ingat alur instruksi. jenis: cand (kandidat yang diekstraksi) / fire (eksekusi) / saran (bilah konfirmasi) / tolak (penolakan garis merah).
 Hanya akuntansi yang dilakukan, pengecualian apa pun tidak akan memengaruhi tautan utama."""
        try:
            if str(source or "").lower() in self._FEED_HIDDEN_SOURCES:
                return                      # Performa praktis/acak: tanpa efek khusus

            item = {"kind": kind, "text": (text or "").strip()[:24],
                    "name": (name or "").strip()[:24], "source": source,
                    "ts": round(_now(), 2)}
            self._cmd_feed.append(item)
            if kind == "fire":
                self._last_cmd = dict(item)
        except Exception:                            # noqa: BLE001
            pass

    def cmd_feed(self) -> dict:
        """Berikan efek khusus pada halaman panggung: {"last": tindakan yang paling baru dijalankan, "recent": alur perintah}."""
        try:
            return {"last": dict(self._last_cmd), "recent": list(self._cmd_feed)}
        except Exception:                            # noqa: BLE001
            return {"last": {}, "recent": []}

    # ──────────── Inisialisasi/Tugas Latar Belakang ─────────────

    def init(self, engine, fetch_names=None, conf_get=None) -> None:
        self.engine = engine
        self._fetch_names = fetch_names
        self._conf_get = conf_get or (lambda: {})
        self._load_stats()
        self._load_aliases()

    async def start(self) -> None:
        asyncio.create_task(self._name_refresh_loop())
        asyncio.create_task(self._stats_save_loop())
        asyncio.create_task(self._inbox_worker())

    def _conf(self) -> dict:
        try:
            c = dict(self._conf_get() or {})
        except Exception:
            c = {}
        # Jendela tambahan tindakan yang sama (keputusan pengguna 14-10-2026: asli 120/600/1800 terlalu panjang → 60/12/180)
        wins = c.get("same_action_windows") or [12, 60, 180]
        try:
            wins = [max(0, int(x)) for x in list(wins)[:3]]
        except Exception:                            # noqa: BLE001
            wins = [12, 60, 180]
        while len(wins) < 3:
            wins.append(wins[-1] if wins else 12)
        return {"enabled": bool(c.get("enabled", False)),
                "mode": (c.get("mode") or "confirm").strip().lower(),
                # ⭐ cooldown_s / same_action_windows support 0 = ditutup (16-10-2026 Keputusan pengguna:
                #    "Batalkan cooldown aksi, ada beberapa aksi yang hanya disukai penonton") - turunkan batas bawah ke 0, dan jangan jepit ke 2.
                "cooldown_s": max(0, int(c.get("cooldown_s", 4))),
                "read_interval_s": max(2, int(c.get("read_interval_s", 4))),
                "same_action_windows": wins}

    # ──────────── Kamus / Normalisasi / T0 ────────────

    def _load_aliases(self) -> None:
        try:
            self._aliases = json.loads(ALIAS_PATH.read_text(encoding="utf-8"))
        except Exception:
            self._aliases = {}
        self._rebuild_dict()

    def _rebuild_dict(self) -> None:
        d: dict[str, str] = {}
        for n in list(self._names) + self._statics():
            d[n.lower()] = n
        for target, arr in (self._aliases or {}).items():
            for a in (arr or []):
                d.setdefault(str(a).lower(), target)
                d.setdefault(target.lower(), target)
        self._dict = d

    async def _name_refresh_loop(self) -> None:
        while True:
            try:
                if self._fetch_names:
                    names = await self._fetch_names()
                    if names and set(names) != self._names:
                        self._names = set(names)
                        self._rebuild_dict()
                        print(f"[dmcmd] Kosakata tindakan telah disegarkan: {len(names)} Artikel", flush=True)
            except Exception as e:                   # noqa: BLE001
                print(f"[dmcmd] Penyegaran daftar kata tindakan gagal (coba lagi putaran berikutnya): {e}", flush=True)
            await asyncio.sleep(600)

    # ──────────── Filter daftar kata (alat eksternal/dm-filter.json, tekan waktu untuk membaca panas) ────────────

    def _filt(self) -> dict:
        """Baca alat/dm-filter.json. Setiap kegagalan mengembalikan dict nol → setiap pengambil menggunakan nilai default bawaan,
 Jika daftar kata rusak, tidak akan mempengaruhi link utama siaran langsung. Perubahan pada file akan segera berlaku (saat berikutnya nilai diambil), tanpa memulai ulang jembatan."""
        try:
            m = FILTER_PATH.stat().st_mtime
        except OSError:
            m = 0.0
        if m != self._filt_mtime:
            data: dict = {}
            try:
                if m:
                    data = json.loads(FILTER_PATH.read_text(encoding="utf-8")) or {}
            except Exception as e:                       # noqa: BLE001
                print(f"[dmcmd] Gagal membaca kosakata filter (kembali ke default bawaan): {e}", flush=True)
                data = {}
            self._filt_data = data
            self._filt_mtime = m
            self._rebuild_dict()                          # Kumpulan tampilan statis dapat berubah
        return self._filt_data

    def _fw(self) -> list[str]:
        raw = self._filt().get("prefilter_words") or PREFILTER_WORDS
        return [str(x) for x in raw if str(x).strip()]

    def _prefixes(self) -> list[str]:
        raw = self._filt().get("prefixes") or PREFIXES
        return [str(x) for x in raw if str(x).strip()]

    def _tails(self) -> list[str]:
        raw = self._filt().get("tail_words") or TAIL_WORDS
        return [str(x) for x in raw if str(x).strip()]

    def _statics(self) -> list[str]:
        raw = self._filt().get("static_names") or STATIC_NAMES
        return [str(x) for x in raw if str(x).strip()]

    def _redlines(self) -> list[re.Pattern]:
        raw = self._filt().get("redline") or REDLINE_RES
        out: list[re.Pattern] = []
        for p in raw:
            try:
                out.append(re.compile(str(p)))
            except Exception:                            # noqa: BLE001
                continue
        return out or [re.compile(p) for p in REDLINE_RES]

    def _match_cfg(self) -> dict:
        m = self._filt().get("match") or {}
        try:
            return {"min_key": int(m.get("substring_min_key_len", 3)),
                    "max_chars": int(m.get("substring_max_sentence_chars", 12)),
                    "min_ratio": float(m.get("substring_min_ratio", 0.5))}
        except Exception:                                # noqa: BLE001
            return {"min_key": 3, "max_chars": 12, "min_ratio": 0.5}

    def _composite_cfg(self) -> dict:
        c = self._filt().get("composite") or {}
        try:
            return {"enabled": bool(c.get("enabled", True)),
                    "min_actions": max(2, int(c.get("min_actions", 2))),
                    "max_actions": max(2, int(c.get("max_actions", 3))),
                    "max_chars": max(8, int(c.get("max_chars", 48)))}
        except Exception:                                # noqa: BLE001
            return {"enabled": True, "min_actions": 2, "max_actions": 3, "max_chars": 48}

    def _prop_cfg(self) -> dict:
        return self._filt().get("prop_wrap") or {}

    # ──────────── Normalisasi / T0 ─────────────

    def _normalize(self, text: str) -> str:
        t = (text or "").strip().lower()
        for _ in range(3):
            t2 = CALL_RE.sub("", t).strip()
            if t2 == t:
                break
            t = t2
        t = re.sub(r"[.,!?~;:\s]", "", t)
        prefixes, tails = self._prefixes(), self._tails()
        for _ in range(len(prefixes)):            # Awalan cangkang: kupas sampai tidak bisa dikupas lagi
            for p in prefixes:
                if t.startswith(p) and len(t) > len(p):
                    t = t[len(p):]
                    break
            else:
                break
        for _ in range(6):                        # Pengukur ekor/suasana hati/ekor pertanyaan: kupas sampai tidak bisa dikupas
            for w in tails:
                if t.endswith(w) and len(t) > len(w):
                    t = t[: -len(w)]
                    break
            else:
                break
        return t.strip()

    def match(self, content: str) -> str | None:
        """T0: Mengembalikan teks perintah yang harus dikirim, mengembalikan Tidak Ada jika tidak dipukul.
 13-10-2026 Pengetatan: ≤2 kata kata-kata pendek (nyanyikan/perhatikan/ayolah/kucing) hanya tepat mengenai seluruh kalimat —— Penonton
 Kalimat evaluasi seperti "Kamu bernyanyi dengan sangat indah" telah salah dipicu untuk mulai bernyanyi jika mengandung substring; hanya ≥3 kata yang dapat digunakan untuk pencocokan substring.
 19-10-2026 Batasan tambahan: hit substring juga harus memenuhi "seluruh kalimat cukup pendek" atau "fragmen hit menempati seluruh kalimat cukup besar",
 Jika tidak, kalimat panjang seperti "Keluarkan ponselmu dan lihat kue kecilku" akan tertipu oleh "kue kecil"."""
        try:
            cfg = self._match_cfg()
            n = self._normalize(content)
            if not n:
                return None
            if n in self._dict:
                return self._dict[n]
            if len(n) < 2:
                return None
            best, best_len, best_key = None, 0, ""
            for k, target in self._dict.items():
                if len(k) < cfg["min_key"] or k not in n:
                    continue
                if len(k) > best_len:
                    best, best_len, best_key = target, len(k), k
            if best is None:
                return None
            # Pertanyaan/konteks negatif tidak diposting secara langsung (20-10-2026 Tayangan ulang ditemukan "Mengapa kamu tidak bisa berdiri" "Saya tidak berdiri"
            #   "Kamu tidak boleh berdiri kali ini" semuanya dianggap sebagai instruksi) - tipe ini diserahkan pada T2.
            pos = n.find(best_key)
            if pos > 0 and re.search(r"(mengapa|kenapa|bagaimana|gimana|apakah|bisa|boleh|jangan|tidak|nggak|gak|belum|bukan)$",
                                     n[max(0, pos - 18):pos], re.I):
                return None
            if pos > 0 and re.search(r"\?$", n):
                return None
            # Normalisasi akan menghilangkan “is/it” di akhir kalimat, sehingga kalimat interogatif harus dinilai kembali menggunakan **asli**
            if pos > 0 and re.search(r"\?\s*$", (content or "").strip()):
                return None
            if len(n) <= cfg["max_chars"] or (best_len / max(1, len(n))) >= cfg["min_ratio"]:
                return best
            return None
        except Exception:                            # noqa: BLE001
            return None

    def match_all(self, text: str) -> list[tuple[int, str]]:
        """Mengembalikan **semua** pukulan (posisi, target tindakan) dalam urutan tampilan. Digunakan untuk penilaian perintah gabungan.
 Prioritas kunci panjang, interval tidak tumpang tindih - "Keluarkan kacamata hitam dan kenakan" tidak akan dihitung sebagai "pakai" lagi."""
        try:
            n = self._normalize(text)
            if not n:
                return []
            keys = sorted(((k, t) for k, t in self._dict.items() if len(k) >= 2),
                          key=lambda kv: -len(kv[0]))
            used = [False] * (len(n) + 1)
            hits: list[tuple[int, str]] = []
            for k, target in keys:
                start = n.find(k)
                while start != -1:
                    end = start + len(k)
                    if not any(used[start:end]):
                        for i in range(start, end):
                            used[i] = True
                        hits.append((start, target))
                    start = n.find(k, start + 1)
            hits.sort()
            out: list[tuple[int, str]] = []
            seen: set[str] = set()
            for pos, target in hits:
                if target not in seen:
                    seen.add(target)
                    out.append((pos, target))
            return out
        except Exception:                            # noqa: BLE001
            return []

    def _strip_shell(self, content: str) -> str:
        """Hapus judul awal + buka untuk meminta shell, tetapi **pertahankan tanda baca dan urutannya** - perintah gabungan harus diserahkan ke Vidu apa adanya
 (Tes pengguna: Cukup masukkan "pakai kacamata hitam dulu, lalu oleskan lipstik" langsung ke dalam kotak masukan, dan Vidu akan melakukan dua tindakan secara berurutan)."""
        t = (content or "").strip()
        t = CALL_RE.sub("", t).strip()
        prefixes = self._prefixes()
        for _ in range(len(prefixes)):
            for p in prefixes:
                if t.startswith(p) and len(t) > len(p):
                    t = t[len(p):].lstrip(" ,!?~")
                    break
            else:
                break
        return t.strip()[:120]

    def _negated_at(self, n: str, pos: int) -> bool:
        """Apakah titik sasaran didahului dengan penolakan/keputusan (“Berhenti menari”, “Jangan menangis dulu”).
 ⚠ Tidak bisa dinilai dari "seluruh kalimat mengandung perbedaan": "bie" dalam "menjepit rambut **di belakang telinga" adalah kata kerja."""
        pre = n[max(0, pos - 18):pos]
        if re.search(r"(jangan|tidak|nggak|gak|gausah|tak|bukan|stop|berhenti)\s*$", pre, re.I):
            return True
        return bool(re.match(r"(jangan|tidak|nggak|gak|gausah|tak|bukan|stop|berhenti)\b", n, re.I))

    def _strip_symbols(self, t: str) -> str:
        """Hapus tag ekspresi dan emoji seperti [penutup wajah]/[hati]/[tampilan] - 20-10-2026 Replay Discovery
 Mereka akan terkena meja alias sebagai tindakan ("Berdiri [menutup muka]" menjadi dua tindakan), dan harus diselesaikan sebelum diadili."""
        s = re.sub(r"\[[^\]]{1,10}\]", "", t or "")
        s = re.sub(r"[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200d]", "", s)
        return re.sub(r"\s{2,}", " ", s).strip()

    def composite(self, content: str) -> str | None:
        """① Pass-through perintah majemuk (19-10-2026): Harus ada ≥2 tindakan berbeda dalam satu kalimat → seluruh kalimat diserahkan kepada Vidu apa adanya.
 Ternyata T0 hanya akan memilih yang terpanjang untuk dipukul, dan T2 hanya dapat menghasilkan satu baris, jadi "pakai kacamata hitam dulu, baru lipstik" akan kehilangan setengahnya."""
        try:
            cfg = self._composite_cfg()
            if not cfg["enabled"]:
                return None
            clean = self._strip_shell(content)
            clean = self._strip_symbols(clean)
            if not clean:
                return None
            hits = self.match_all(clean)
            targets = [t for _, t in hits]
            enough = len(targets) >= cfg["min_actions"]
            seq = bool(SEQ_RE.search(clean))
            # 20-10-2026 Koreksi pengukuran pemutaran (dua putaran): Hanya "≥2 kata tindakan" yang akan menganggap keluhan sebagai perintah
            # (“Kenapa kamu tiba-tiba bernyanyi dan makan hamburger?” “Terima kasih atas perhatianku” “Apakah kamu sudah selesai bernyanyi?” “Berdiri [tutupi wajahmu]”).
            # Saat ini hanya tiga struktur yang dirilis:
            #   ① Konjungsi sejati (kemudian/kemudian/sesudah/sesudah) + ≥1 tindakan
            #   ② Mulailah dengan tindakan + ≥2 tindakan + seluruh kalimat ≤16 kata + tidak ada kata yang tidak masuk akal di antara tindakan + bukan pertanyaan/negatif
            #   ③ Minta shell (beri saya/bisa/lihat...) + ≥2 tindakan + seluruh kalimat ≤30 kata + bukan pertanyaan
            start_hit = bool(hits) and hits[0][0] <= 1
            shell = bool(SHELL_RE.search(clean))
            ask = bool(re.search(r"(mengapa|kenapa|bagaimana|gimana|apakah|bisa|boleh|jangan|tidak|nggak|gak|belum|bukan|\?)", clean, re.I))
            adjacent = False
            if len(hits) >= 2:
                p0, t0 = hits[0]
                p1, t1 = hits[1]
                key0 = next((k for k, v in self._dict.items() if v == t0 and k in clean), "")
                end0 = p0 + len(key0) if key0 else p0 + 1
                gap = clean[end0:p1]
                adjacent = (p1 <= end0 + 1) or bool(re.search(r"[,.;\s]", gap))
            tier_a = seq and len(targets) >= 1
            tier_b = start_hit and enough and len(clean) <= 16 and not ask and adjacent
            tier_c = shell and enough and len(clean) <= 30 and not ask
            if not (tier_a or tier_b or tier_c):
                return None
            if len(targets) > cfg["max_actions"]:
                return None                       # Terlalu rumit → serahkan pada T2 (tidak ada) / jangan dipicu
            # "Jangan menari lagi" "Jangan menangis dulu": Ada negasi sebelum hit point → bukan perintah
            norm = self._normalize(clean)
            if any(self._negated_at(norm, p) for p, _ in hits):
                return None
            if len(clean) > cfg["max_chars"]:
                return None
            return clean
        except Exception:                            # noqa: BLE001
            return None

    def _prop_rewrite(self, text: str) -> str | None:
        """② Pengemasan keamanan alat peraga (keputusan pengguna 19-10-2026): Alat peraga senjata harus diubah menjadi "Toy X" sebelum didistribusikan Vidu,
 Apa yang dilihat penonton adalah kesan pertunjukan, dan Vidu juga dapat menghasilkan gambar secara normal; konteks kekerasan sesungguhnya (pemukulan/pembunuhan/penembakan/pemotongan) tidak dikemas dan diserahkan pada garis merah."""
        cfg = self._prop_cfg()
        pat = cfg.get("pattern") or ""
        if not pat:
            return None
        try:
            prefix = cfg.get("prefix") or "mainan mini"
            block = cfg.get("block_verbs") or ""
            verbs = cfg.get("verbs") or ""
            if block and re.search(block, text):
                return None
            m = re.search(pat, text, re.I)
            if not m:
                return None
            if "mainan" in text:
                return None                          # Sudah jadi “mainan…”, jangan ditambah lagi
            if verbs and not re.search(verbs, text):
                return None                          # Tidak mengatakan untuk mengeluarkannya/menunjukkannya, tidak menebak
            return f"keluarkan {prefix} {m.group(0)}".strip()
        except Exception:                            # noqa: BLE001
            return None

    def canonical(self, text: str) -> str:
        """Hasil kompilasi dinormalisasi: tindakan/alias yang diketahui → nama asli di perpustakaan (bandingkan satu sama lain → bandingkan dengan lensa), jika tidak, lepaskan cangkang dan ekornya."""
        t = (text or "").strip()
        if not t:
            return ""
        if t in self._dict:
            return self._dict[t]
        n = self._normalize(t)
        if n in self._dict:
            return self._dict[n]
        return n or t

    # ─────────── Garis Merah / Masa Tenang / Pemicu ────────────

    def looks_like_cmd(self, content: str) -> bool:
        """Penilaian tanpa biaya: Apakah komentar live ini merupakan perintah tindakan - untuk saluran siaran (19-10-2026 Keputusan pengguna:
 "Aku tidak peduli dengan aksi komentar live, tapi yang lainnya sama saja"). Cukup ikuti tiga langkah pengemasan komposit/prop/T0, tanpa mengeluarkan token.
 Tidak ada penghitungan yang dilakukan - pemicu sebenarnya masih ditentukan oleh ketukan _process_one."""
        try:
            if self.composite(content):
                return True
            if self._prop_rewrite(content):
                return True
            return bool(self.match(content))
        except Exception:                            # noqa: BLE001
            return False

    def _redlined(self, text: str) -> str | None:
        for p in self._redlines():
            m = p.search(text)
            if m:
                return m.group(0)
        return None

    def _block_words(self, auto_only: bool = False) -> list[str]:
        """🚫 Tindakan daftar hitam (tools/dm-filter.json block_commands, perubahan pada file akan segera berlaku):
 · kata-kata → **sumber mana pun** jangan lakukan (berdiri/berdiri: risiko keamanan dan platform)
 · auto_only_words → **Hanya memblokir pemicu otomatis komentar live**; panel titik tangan/kotak input langsung akan dijalankan seperti biasa
 (Lidah: Jangan biarkan penonton menuntunmu, julurkan saja lidahmu jika kamu mau)"""
        b = self._filt().get("block_commands") or {}
        if not b.get("enabled", True):
            return []
        out = [str(w) for w in (b.get("words") or []) if str(w).strip()]
        if auto_only:
            out += [str(w) for w in (b.get("auto_only_words") or []) if str(w).strip()]
        return out

    def blocked(self, text: str, source: str = "auto") -> str | None:
        """Daftar hitam hit mengembalikan kata hit, jika tidak, Tidak Ada.
 Sumber manual (MANUAL_SOURCES: manual/konfirmasi) hanya tunduk pada kata-kata, bukan auto_only_words."""
        t = (text or "").strip()
        if not t:
            return None
        _src = str(source or "").lower()
        # Persyaratan pengguna 2026-11-01: Saluran yang diprakarsai oleh operator (titik tangan/langsung/VIP/pengaturan) tidak akan disaring berdasarkan kosakata
        _exempt = [str(x).lower() for x in ((self._filt().get("block_commands") or {}).get("exempt_sources") or [])]
        if _src in _exempt:
            return None
        is_manual = _src in MANUAL_SOURCES
        for w in self._block_words(auto_only=not is_manual):
            if w in t:
                return w
        return None

    def _cooled(self) -> bool:
        cd = self._conf()["cooldown_s"]
        return (_now() - self._last_fire) >= cd

    async def do_fire(self, text: str, source: str, user: str = "") -> bool:
        # Batas 48 karakter (19-10-2026): Instruksi gabungan "pakai kacamata hitam dulu, lalu oleskan lipstik" harus dipertahankan. Awalnya, pemotongan 24 akan terpotong
        text = (text or "").strip()[:48]
        if not text:
            return False
        # 🚫 Keputusan daftar hitam pertama (20-10-2026): "Stand up" tidak akan dimasukkan ke Vidu terlepas dari apakah itu berasal dari bilah T0/T2/komposit/konfirmasi.
        if (bw := self.blocked(text, source)) or self.blocked(self._normalize(text), source):
            self._feed_add("blocked", text, "", source)
            print(f"[dmcmd {_ts()}] 🚫 Tindakan diblokir ({source}): '{text}' ← daftar hitam '{bw or text}'", flush=True)
            return False
        if (hit := self._redlined(text)) or self._redlined(self._normalize(text)):
            self._feed_add("blocked", text, "", source)
            print(f"[dmcmd {_ts()}] intersepsi garis merah ({source}): '{text}' ← pukul '{hit}'", flush=True)
            return False
        canon = self.canonical(text)
        # ⭐ Jendela tambahan tindakan yang sama (diperkenalkan pada 13-10-2026, diperketat oleh keputusan pengguna pada 14-10-2026)——
        #    Akuntansi tindakan demi tindakan (bahkan jika tindakan lain disisipkan di tengah), jendela bertambah seiring dengan berapa kali, dan nilainya berasal dari
        #    config danmaku_cmd.same_action_windows (default [12, 60, 180] detik):
        #    12 detik untuk kali pertama dan kedua → 60 detik untuk kali ketiga dan kelima → 180 detik setelahnya. Hanya sumber otomatis; pengecualian permanen manual.
        if source not in MANUAL_SOURCES:
            n = int(self._fire_count.get(canon, 0))
            w = self._conf()["same_action_windows"]
            win = w[0] if n < 2 else (w[1] if n < 5 else w[2])
            if (_now() - float(self._fire_hist.get(canon, 0))) < win:
                self._feed_add("blocked", text, canon, source)
                print(f"[dmcmd] Tindakan yang sama {win}jendela tidak terpicu secara otomatis ({source}, sesi ini{n}kali): '{text}'",
                      flush=True)
                return False
        if source not in MANUAL_SOURCES and not self._cooled():
            self._feed_add("blocked", text, canon, source)
            print(f"[dmcmd {_ts()}] Buang saat pendinginan ({source}): '{text}'", flush=True)
            return False
        try:
            await self.engine.cmd(text, source, user=user)      # Bawalah sumbernya: t0/t0c/t0p/t2/trust/confirm untuk memudahkan pengecekan
        except Exception as e:                       # noqa: BLE001
            self._feed_add("blocked", text, canon, source)
            print(f"[dmcmd] Pengiriman gagal ({source}) '{text}': {e}", flush=True)
            return False
        self._last_fire = _now()
        self._last_fired_text = canon
        self._fire_hist[canon] = self._last_fire
        self._fire_count[canon] = int(self._fire_count.get(canon, 0)) + 1
        self.count(text)
        self._feed_add("fire", text, canon, source)      # Efek khusus: pembesaran sorotan + kembang api kecil
        print(f"[dmcmd {_ts()}] ✅ pemicu ({source}): {text}", flush=True)
        return True

    def fire_async(self, text: str, source: str, user: str = "") -> None:
        asyncio.get_event_loop().create_task(self.do_fire(text, source, user))

    def note_manual(self, text: str) -> None:
        """Pendaftaran setelah titik manual/pengiriman langsung berhasil (panggilan bridge /api/cmd).

 ⭐ 14-10-2026 Koreksi pengguna: **Instruksi manual tidak berpartisipasi dalam akuntansi gerbang waktu mana pun** —— Telah ditulis di sini sebelumnya
 `_last_fire` (mulai cooldown global 5 detik) dan `_fire_count` (akumulasi berapa kali → tingkatkan aksi ke level tertinggi 60 detik/180 detik),
 Akibatnya, "tindakan manual menyebabkannya menjadi dingin": Catat palu sebenarnya `Dibuang saat pendinginan (t0): Buka tangan untuk berpelukan`,
 `Jendela aksi 180an yang sama... Kali ke-9 dalam game ini: Bandingkan hati Anda dengan kamera` (kali ke-9 termasuk poin tangan).

 Sekarang: Manual = lewat dan "tidak ada" di mata gerbang otomatis -
 · Jangan menulis `_last_fire` → jangan memulai pendinginan global (setelah Anda klik, jalur otomatis masih dapat melakukan hal lain dengan segera)
 · Jangan menulis `_fire_hist` → jangan membuat jendela tindakan demi tindakan
 · Jangan mengakumulasi `_fire_count` → Tidak akan menghitung klik manual sebagai "yang ke-N kalinya di bidang ini" dan tingkatkan perlengkapan jendela
 Hanya pertahankan `_last_fired_text`: Biarkan bilah konfirmasi "Baru saja selesai 90 detik tanpa mengulangi pertanyaan" masih berlaku (untuk menghindari munculnya bilah konfirmasi berulang kali untuk tindakan yang sama).
        """
        canon = self.canonical(text)
        if canon:
            self._last_fired_text = canon
            self._feed_add("fire", text, canon, "manual")   # Juga buat efek khusus lebih cerah dengan beberapa sentuhan
            print(f"[dmcmd {_ts()}] 🖐 Pelurusan rambut manual (tanpa pendinginan/tanpa jendela peningkatan): {canon}", flush=True)

    # ──────────── Penyusun T2 ────────────

    def _compiler_prompt(self) -> str:
        names = "\n".join("- " + n for n in sorted(self._names)) or "- (daftar belum dimuat)"
        static = "/".join(self._statics())
        return (
            "Kamu adalah penyusun perintah untuk komentar live. Penonton mengirim komentar ke host wanita yang sedang duduk; "
            "nilai apakah komentar itu meminta host melakukan sebuah aksi, lalu ubah menjadi perintah aksi singkat dalam bahasa Indonesia.\n"
            "[Daftar aksi yang dikenal]\n" + names + "\n"
            "[Aturan]\n"
            '1. Maksud komentar cocok dengan aksi di daftar → {"result":"fire","text":"<nama aksi persis dari daftar>"}\n'
            '2. Ingin makan/minum/mengambil benda aman sehari-hari yang tidak ada di daftar → {"result":"fire","text":"makan semangka"} '
            "(frasa baru maksimal 10 kata, diawali kata kerja: makan/minum/keluarkan)\n"
            '2b. Benda/properti berbahaya (senjata, pisau, roket, dll.) selalu ditulis "keluarkan mainan mini X", '
            'contoh: {"result":"fire","text":"keluarkan mainan mini AK47"}\n'
            '2c. Satu kalimat meminta 2-3 aksi berurutan (pertama... lalu... lalu...) → gabungkan nama aksinya dengan koma apa adanya, '
            'contoh: {"result":"fire","text":"pakai kacamata, oleskan lipstik"}; bila lebih dari 3, ambil 3 pertama\n'
            '3. Gaya rambut/penampilan → hanya boleh memilih salah satu frasa tetap ini: ' + static + " → fire\n"
            '4. Maksud gerakan/ekspresi lain yang tidak ada di daftar → {"result":"none"}\n'
            '5. Melepas/mengganti pakaian, baju renang, telanjang, pornografi, vulgar, politik, judi, narkoba, kekerasan nyata (memukul/membunuh) → '
            '{"result":"deny","reason":"≤10 kata"}\n'
            '6. Ngobrol/bertanya/memuji/menilai/curhat (misalnya "nyanyimu bagus", "kamu menari cantik", "aku tidak suka buah itu") '
            'bukan permintaan aksi → {"result":"none"}\n'
            "Keluarkan hanya satu baris JSON, tanpa penjelasan, tanpa markdown."
        )

    async def _t2(self, content: str) -> dict | None:
        llm = {}
        try:
            from . import config as appconf          # Impor tertunda untuk memfasilitasi pengujian tunggal offline
            llm = appconf.load().get("llm") or {}
        except Exception:
            pass
        key = ""
        kf = (llm.get("key_file") or "").strip()
        if kf:
            try:
                key = pathlib.Path(kf).read_text(encoding="utf-8").strip()
            except Exception:
                key = ""
        key = key or (llm.get("api_key") or "") or (__import__("os").environ.get("DEEPSEEK_API_KEY") or "")
        if not key:
            print("[dmcmd] Lewati T2: tidak ada kunci LLM", flush=True)
            return None
        base = (llm.get("base_url") or "https://api.deepseek.com").rstrip("/")
        body = {
            "model": llm.get("model") or "deepseek-chat",
            "messages": [{"role": "system", "content": self._compiler_prompt()},
                         {"role": "user", "content": (content or "")[:200]}],
            "stream": False, "temperature": 0.2, "max_tokens": 200,
            "thinking": {"type": "disabled"},
        }
        async with self._t2_sem:
            async with httpx.AsyncClient(verify=_VERIFY, timeout=httpx.Timeout(25.0)) as cli:
                r = await cli.post(base + "/chat/completions",
                                   headers={"Authorization": f"Bearer {key}",
                                            "Content-Type": "application/json"},
                                   json=body)
        if r.status_code >= 400:
            print(f"[dmcmd] T2 HTTP {r.status_code}: {r.text[:200]}", flush=True)
            return None
        content_out = ((r.json().get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        content_out = re.sub(r"```(json)?|```", "", content_out).strip()
        try:
            return json.loads(content_out)
        except Exception:
            m = re.search(r"\{.*\}", content_out, re.S)
            if m:
                try:
                    return json.loads(m.group(0))
                except Exception:
                    return None
            return None

    async def _process_one(self, nick: str, content: str, allow_t2: bool = True) -> tuple[str, bool]:
        """Satu komentar live melewati seluruh corong. Return (status, apakah T2 dikonsumsi).

 Urutan (setelah tiga masukan pengguna pada 19-10-2026):
 Seluruh kalimat garis merah → ① Instruksi gabungan langsung → ② Pengemasan properti dan mainan → Pra-penyaringan → T0 → (opsional) T2
 Status: api / tolak / diblokir / tidak ada (obrolan) / tunda (mengantri anggaran T2 untuk tembakan berikutnya).
        """
        content = (content or "").strip()
        if not content:
            return ("empty", False)
        # 0a) 🚫 Daftar hitam aksi (20-10-2026): Kalimat lengkap seperti "berdiri" langsung diblokir, dan tidak perlu menilai senyawa/alat peraga
        if (bw := self.blocked(content, "t0")):
            self._feed_add("blocked", content, "", "t0")
            print(f"[dmcmd {_ts()}] 🚫 Tindakan diblokir: '{content[:30]}' ← daftar hitam '{bw}'", flush=True)
            return ("blocked", False)
        # 0) Garis merah pertama-tama memblokir seluruh kalimat (kekerasan nyata/politik/menelanjangi): tidak perlu menebak kemasan/kompilasi selanjutnya.
        if (hit := self._redlined(content)):
            self._feed_add("blocked", content, "", "t0")
            print(f"[dmcmd] Intersepsi garis merah: '{content[:30]}' ← pukul '{hit}'", flush=True)
            return ("blocked", False)
        # ① Perintah majemuk: "Pakai kacamata hitam dulu, lalu pakai lipstik" → Berikan seluruh kalimat kepada Vidu apa adanya
        comp = self.composite(content)
        if comp:
            await self.do_fire(comp, "t0c", nick)
            return ("fire", False)
        # ② Pengemasan mainan penyangga: "Keluarkan AK47" → "Keluarkan mainan AK47"
        toy = self._prop_rewrite(content)
        if toy:
            await self.do_fire(toy, "t0p", nick)
            return ("fire", False)
        # T0 back-check : Tembakan sebelumnya berubah menjadi chatting karena pendinginan, tembakan ini merupakan pukulan langsung
        hit = self.match(content)
        if hit:
            await self.do_fire(hit, "t0", nick)
            return ("fire", False)
        # Pra-penyaringan: Tidak seperti instruksi, hanya ngobrol, tidak perlu mengeluarkan T2
        # ⚠ 19-10-2026 Pindahkan langkah ini ke T0 **Setelah**: T0 gratis dan lebih akurat, dan ketik "Perbandingan hati/Senyuman kepala miring"
        #   Argumen tidak menyertakan kata literal dalam daftar kata yang telah disaring sebelumnya. Jika Anda menyaringnya terlebih dahulu, mereka akan disalahartikan sebagai basa-basi dan dibuang.
        if not any(w in content for w in self._fw()) and not SHELL_RE.search(content):
            return ("none", False)
        if not allow_t2:
            return ("defer", False)
        res = await self._t2(content)
        if not isinstance(res, dict):
            return ("none", True)
        result = (res.get("result") or "").strip().lower()
        if result == "deny":
            self._feed_add("deny", content, "", "t2")
            print(f"[dmcmd] T2 ditolak: '{content[:30]}' ({res.get('reason', '')})", flush=True)
            return ("deny", True)
        if result != "fire":
            return ("none", True)
        text = (res.get("text") or "").strip()[:48]
        # Produk T2 juga melalui kemasan mainannya (terkadang modelnya langsung "keluarkan AK47")
        if (toy2 := self._prop_rewrite(text)):
            text = toy2
        if not text or self._redlined(text) or self._redlined(self._normalize(text)):
            print(f"[dmcmd] Kelainan produk T2/menyentuh garis merah: '{text[:30]}'", flush=True)
            return ("blocked", True)
        # Mode konfirmasi: Semua produk T2 akan masuk ke bilah konfirmasi (13-10-2026 Koreksi pengguna: setelah diubah "tekan tindakan yang diketahui"
        # Buka saja "Direct Send (t2k)", sehingga hampir tidak ada konfirmasi, dan telah dibatalkan). Anti-gesek dengan saran()
        # Gabungkan ×N / batas kecepatan / baru saja ditekan / pembelajaran kepercayaan / tanggung jawab jendela tambahan, jangan mengandalkan "lebih sedikit pertanyaan".
        canon = self.canonical(text)
        if self._conf()["mode"] == "confirm":
            self.suggest(nick, content, canon, "T2")
        else:
            await self.do_fire(canon, "t2", nick)
        return ("fire", True)

    # ──────────── Antrean konfirmasi (bilah konfirmasi): menggabungkan duplikat + pembelajaran kepercayaan, lebih sedikit interupsi ────────────

    def suggest(self, nick: str, content: str, text: str, source: str) -> int:
        """Bilah konfirmasi (teks kanonik yang dinormalisasi). Empat gerbang untuk mencegah gesekan layar:
 ① Percaya (dikonfirmasi ≥ 2 kali → lakukan langsung) ② Lakukan saja (90an, tindakannya sama) ③ Gabung dengan teks yang sama × N
 ④Batas kecepatan baru yang direkomendasikan (6 detik per baris). Kembalikan id item (0=tidak ada dalam antrian)."""
        text = (text or "").strip()[:24]
        if not text:
            return 0
        canon = self.canonical(text) or text
        now = _now()
        # ① Pembelajaran kepercayaan: Instruksi yang sama telah dikonfirmasi ≥2 kali → akan dieksekusi secara otomatis di masa mendatang tanpa bertanya lagi.
        if self._trusted.get(canon, 0) >= 2:
            print(f"[dmcmd] Percayai Rambut Lurus (Konfirmasi ×{self._trusted[canon]}): {canon}", flush=True)
            self.fire_async(canon, "trust")
            return 0
        # ② Lakukan saja: Tindakan yang sama, tidak ada pertanyaan berulang dalam 90 detik
        if canon == self._last_fired_text and now - self._last_fire < 90:
            print(f"[dmcmd] Baru saja melakukan '{canon}', lewati konfirmasi", flush=True)
            return 0
        # ③ Teks yang sama/sama dengan komentar live belum dikonfirmasi → penghitungan gabungan, tidak ada entri baru
        for p in self._prune_pending():
            if p.get("key") == canon or p.get("content") == (content or "")[:40]:
                p["count"] = int(p.get("count", 1)) + 1
                p["ts"] = now
                if nick:
                    p["nick"] = nick
                print(f"[dmcmd] Konfirmasi penggabungan ×{p['count']}: '{canon}'", flush=True)
                return p["id"]
        # ④ Batas kecepatan baru yang disarankan: maksimal 1 pesan baru dalam 6 detik
        if now - self._last_suggest < 6:
            print(f"[dmcmd] Pembuangan batas kecepatan baru yang direkomendasikan: '{canon}'", flush=True)
            return 0
        self._last_suggest = now
        item = {"id": self._next_id, "nick": nick or "penonton", "content": (content or "")[:40],
                "text": canon, "key": canon, "count": 1, "source": source, "ts": now}
        self._next_id += 1
        self._pending.append(item)
        self._pending = self._pending[-6:]
        self._feed_add("suggest", canon, canon, source)   # Efek khusus: Memasuki bilah konfirmasi juga dianggap sebagai "perintah yang diekstraksi"
        print(f"[dmcmd] Untuk dikonfirmasi: '{content}' → {canon}", flush=True)
        return item["id"]

    def _prune_pending(self) -> list[dict]:
        now = _now()
        self._pending = [p for p in self._pending if now - p["ts"] < 180]
        return self._pending

    def confirm(self, item_id: int) -> bool:
        item = next((p for p in self._prune_pending() if p["id"] == item_id), None)
        if not item:
            return False
        self._pending = [p for p in self._pending if p["id"] != item_id]
        canon = item.get("key") or item["text"]
        self._trusted[canon] = int(self._trusted.get(canon, 0)) + 1
        self._dirty = True                     # Jumlah kepercayaan diatur ulang dengan statistik (30 detik untuk menggabungkan dan menulis)
        self.fire_async(canon, "confirm")
        return True

    def dismiss(self, item_id: int) -> bool:
        before = len(self._pending)
        self._pending = [p for p in self._prune_pending() if p["id"] != item_id]
        return len(self._pending) < before

    # ─────────── Jumlah 10 Teratas (1 hari bergulir) ────────────

    def _load_stats(self) -> None:
        try:
            self.stats = json.loads(STATS_PATH.read_text(encoding="utf-8"))
        except Exception:
            self.stats = {"days": {}}
        self._trusted = dict(self.stats.get("trusted") or {})
        self._prune_stats()

    def _prune_stats(self) -> None:
        days = self.stats.get("days") or {}
        keep = {(date.today() - timedelta(days=i)).isoformat() for i in range(3)}
        self.stats["days"] = {k: v for k, v in days.items() if k in keep}

    def count(self, cmd: str) -> None:
        cmd = (cmd or "").strip()[:24]
        if not cmd:
            return
        today = date.today().isoformat()
        days = self.stats.setdefault("days", {})
        bucket = days.setdefault(today, {})
        bucket[cmd] = int(bucket.get(cmd, 0)) + 1
        self._dirty = True

    def top(self, n: int = 10) -> list[dict]:
        today = date.today().isoformat()
        bucket = (self.stats.get("days") or {}).get(today) or {}
        arr = sorted(bucket.items(), key=lambda kv: -kv[1])[:max(1, n)]
        return [{"text": k, "count": v} for k, v in arr]

    async def _stats_save_loop(self) -> None:
        while True:
            try:
                if self._dirty:
                    self._prune_stats()
                    self.stats["trusted"] = dict(self._trusted)   # Tabel kepercayaan ditempatkan bersama
                    STATS_PATH.write_text(json.dumps(self.stats, ensure_ascii=False, indent=1),
                                          encoding="utf-8")
                    self._dirty = False
            except Exception as e:                   # noqa: BLE001
                print(f"[dmcmd] Gagal menghitung penempatan disk: {e}", flush=True)
            await asyncio.sleep(30)

    # ──────────── Beralih/Status ────────────

    def set_config(self, enabled: bool | None = None, mode: str | None = None) -> dict:
        from . import config as appconf
        patch: dict = {}
        if enabled is not None:
            patch["enabled"] = bool(enabled)
        if mode in ("confirm", "auto"):
            patch["mode"] = mode
        if patch:
            appconf.patch({"danmaku_cmd": patch})
        return self.state()

    # ──────────── antrian perintah komentar live (terakhir pertama, lompatan 5 detik) ────────────

    def enqueue(self, nick: str, content: str) -> None:
        """komentar live tiba di antrian buffer (8 item terakhir), dan pekerja memindai semuanya setiap read_interval_s.
 13-10-2026: Instruksi terlalu sering dibaca → pembatasan antrian, sinkronisasi panggilan LLM turun secara signifikan.
 19-10-2026: Slot tunggal "cakupan terbaru" diubah menjadi antrean - 8 instruksi di puncak bukan lagi yang terakhir hidup;
 Pada fase sapuan penuh, hanya T0 (gratis) yang dijalankan, dan maksimal 1 baris per tembakan adalah T2 (dengan anggaran, dan jumlah berlebih dibuang)."""
        if not self._conf()["enabled"]:
            return
        if len(self._inbox) >= (self._inbox.maxlen or 8):
            self._inbox_dropped += 1
        self._inbox.append({"nick": (nick or "").strip(),
                            "content": (content or "").strip(), "ts": _now()})

    def _drain_inbox(self) -> list[dict]:
        items = list(self._inbox)
        self._inbox.clear()
        return items

    async def _inbox_worker(self) -> None:
        while True:
            await asyncio.sleep(self._conf()["read_interval_s"])
            try:
                items = self._drain_inbox()
                if not items:
                    continue
                t2_left = 1                        # Hanya 1 T2 (gerbang biaya) yang diperbolehkan per tembakan
                for it in items:
                    try:
                        status, used_t2 = await self._process_one(
                            it.get("nick") or "", it.get("content") or "",
                            allow_t2=(t2_left > 0))
                    except Exception as e:           # noqa: BLE001
                        print(f"[dmcmd] Pengecualian pemrosesan tunggal: {e}", flush=True)
                        continue
                    if used_t2:
                        t2_left -= 1
                    if status in ("none", "defer"):
                        self._t2_skipped += 1
                        if status == "defer":
                            print(f"[dmcmd] ⏭ Anggaran T2 untuk pengambilan gambar ini telah habis, menyisakannya untuk pengambilan gambar berikutnya: "
                                  f"{str(it.get('content'))[:24]}", flush=True)
            except Exception as e:                   # noqa: BLE001
                print(f"[dmcmd] Pengecualian pekerja antrian: {e}", flush=True)

    def state(self) -> dict:
        c = self._conf()
        return {"enabled": c["enabled"], "mode": c["mode"], "cooldown_s": c["cooldown_s"],
                "read_interval_s": c["read_interval_s"],
                "same_action_windows": c["same_action_windows"],
                "top": self.top(10), "pending": list(self._prune_pending()),
                "names_loaded": len(self._names),
                # 19-10-2026 Baru: visibilitas antrean/anggaran + apakah dua saluran baru dibuka
                "inbox_depth": len(self._inbox), "inbox_dropped": self._inbox_dropped,
                "t2_skipped": self._t2_skipped,
                "composite": self._composite_cfg(), "prop_wrap_on": bool(self._prop_cfg().get("pattern"))}


router = DanmakuRouter()

# ── Pass-through tingkat modul (jembatan disebut dengan dm_router.xxx) ──
def init(*args, **kwargs):                           # noqa: ANN002, ANN003
    router.init(*args, **kwargs)


async def start() -> None:
    await router.start()


def enqueue(nick: str, content: str) -> None:
    router.enqueue(nick, content)


def note_manual(text: str) -> None:
    router.note_manual(text)


def looks_like_cmd(content: str) -> bool:
    """Menentukan “apakah komentar live ini merupakan perintah aksi” dengan biaya nol (saluran siaran tidak digunakan untuk aksi komentar live).
 ⚠ 20-10-2026 Tidak disukai: Hanya menambahkan metode ke kelas dan melupakan passthrough tingkat modul ini →
 Ketika jembatan dipanggil, AttributeError ditelan oleh kecuali, dan jawaban_saja selalu False."""
    return router.looks_like_cmd(content)


def count(cmd: str) -> None:
    router.count(cmd)


def state() -> dict:
    return router.state()


def cmd_feed() -> dict:
    """Alur instruksi (efek khusus "instruksi tindakan" halaman tahap): {"last": eksekusi terbaru, "recent": 24 item terakhir}."""
    return router.cmd_feed()


def set_config(enabled: bool | None = None, mode: str | None = None) -> dict:
    return router.set_config(enabled, mode)


def confirm(item_id: int) -> bool:
    return router.confirm(item_id)


def dismiss(item_id: int) -> bool:
    return router.dismiss(item_id)
