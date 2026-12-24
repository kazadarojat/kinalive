"""Penempatan log jembatan: Tulis stdout/stderr ke logs/bridge.log secara bersamaan (rotasi).

## Mengapa kita membutuhkan file ini (10-10-2026)
Skrip startup sekali klik menggunakan `Start-Process -WindowStyle Minimized` untuk menarik jembatan - semua output dalam bentuk yang diperkecil
Di jendela konsol**. Ketika insiden seperti "aliran terputus setelah mengobrol beberapa kata sambil bernyanyi" terjadi, tidak ada yang perlu diperiksa setelahnya: pengguna hanya dapat
Ketika saya melihat sederet pesan singkat di panel, saya tidak dapat melihat tumpukan lengkapnya, saya juga tidak dapat melihat "siapa yang menghubungkan koneksi?"
Jadi: semua pencetakan/traceback ditulis ke disk secara bersamaan, gunakan `tools/watch-bridge-log.ps1` untuk menonton langsung di layar.
Seluruh lokasi kecelakaan dapat diposting kembali.

## Penggunaan
 dari .import logging_setup
 logging_setup.attach() # Idempotent, dapat dipanggil berulang kali
Log: <project root>/logs/bridge.log, lebih dari 4MB diputar, 4 salinan disimpan (bridge.log.1 ... .4).

## 13-10-2026 Diperbaiki: stdout/stderr berbagi Sink
Ternyata dua _Tee stdout/stderr **each** membuka pegangan, masing-masing menghitung, dan masing-masing memutar file yang sama:
① Kedua hitungan tersebut ditumpangkan, dan panjang bridge.log yang diukur sebenarnya mencapai 10MB (batas atas adalah 4MB);
② Setelah salah satu pihak merotasi (mengganti nama), pihak lain masih memegang pegangan lama dan terus menulis ke file yang diubah namanya.
Sekarang _Sink hanya memegang pegangan/hitungan/rotasi, kedua _Tee membagikannya.
"""
from __future__ import annotations

import io
import os
import pathlib
import sys
import time

LOG_DIR = pathlib.Path(__file__).resolve().parent.parent / "logs"
LOG_NAME = "bridge.log"
MAX_BYTES = 4 * 1024 * 1024
KEEP = 4

_attached = False


class _Sink:
    """Secara unik menyimpan pegangan file log + jumlah ukuran + rotasi (stdout/stderr dibagikan)."""

    def __init__(self, path: pathlib.Path):
        self._path = path
        self._fh = None
        self._size = 0
        self._open()

    def _open(self) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = open(self._path, "a", encoding="utf-8", errors="replace")
            try:
                self._size = self._path.stat().st_size
            except OSError:
                self._size = 0
        except Exception:
            self._fh = None

    def _rotate(self) -> None:
        try:
            if self._fh:
                self._fh.close()
        except Exception:
            pass
        self._fh = None
        try:
            for i in range(KEEP - 1, 0, -1):
                src = self._path.with_name(f"{self._path.name}.{i}")
                dst = self._path.with_name(f"{self._path.name}.{i + 1}")
                if src.exists():
                    if dst.exists():
                        dst.unlink()
                    os.replace(src, dst)
            if self._path.exists():
                os.replace(self._path, self._path.with_name(f"{self._path.name}.1"))
        except Exception:
            pass
        self._open()

    def write(self, s: str) -> None:
        if self._fh is None:
            return
        try:
            self._fh.write(s)
            self._size += len(s.encode("utf-8", errors="replace"))
            if self._size >= MAX_BYTES:
                self._rotate()
        except Exception:
            pass

    def flush(self) -> None:
        try:
            if self._fh is not None:
                self._fh.flush()
        except Exception:
            pass


class _Tee(io.TextIOBase):
    """Kirim penulisan ke konsol asli + log bersama Sink (dengan rotasi) secara bersamaan."""

    def __init__(self, original, sink: _Sink):
        self._original = original
        self._sink = sink

    # ---- antarmuka io ----
    def write(self, s: str) -> int:  # type: ignore[override]
        try:
            self._original.write(s)
        except Exception:
            pass
        self._sink.write(s)
        return len(s)

    def flush(self) -> None:
        for f in (self._original, self._sink):
            try:
                if f is not None:
                    f.flush()
            except Exception:
                pass

    def isatty(self) -> bool:
        try:
            return bool(self._original.isatty())
        except Exception:
            return False

    @property
    def encoding(self):
        return getattr(self._original, "encoding", "utf-8")

    @property
    def errors(self):
        return getattr(self._original, "errors", "replace")


def attach(path: pathlib.Path | None = None) -> pathlib.Path | None:
    """Tutup log dan letakkan ke disk (idempoten). Mengembalikan jalur file log; mengembalikan Tidak Ada jika gagal (tidak mempengaruhi proses utama)."""
    global _attached
    if _attached:
        return LOG_DIR / LOG_NAME
    p = path or (LOG_DIR / LOG_NAME)
    try:
        banner = (f"\n{'=' * 70}\n[log] memulai proses {time.strftime('%Y-%m-%d %H:%M:%S')} "
                  f"pid={os.getpid()} cwd={os.getcwd()}\n{'=' * 70}\n")
        sink = _Sink(p)                       # stdout/stderr berbagi pegangan/hitungan/rotasi yang sama
        sys.stdout = _Tee(sys.stdout, sink)   # type: ignore[assignment]
        sys.stderr = _Tee(sys.stderr, sink)   # type: ignore[assignment]
        sys.stdout.write(banner)
        sys.stdout.flush()
        _attached = True
        return p
    except Exception:
        return None
