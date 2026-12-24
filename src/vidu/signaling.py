"""Klien pensinyalan WebSocket versi komponen Vidu (/live/v1/external-lives/{live_id}/stream).

Poin-poin penting dari perjanjian ("Parameter Terperinci") resmi:
- bingkai teks = JSON WsSignal: {"type","live_id","conn_id","seq_id","payload"}; bingkai biner = PCM kosong
- Frame pertama harus conn_init(1); bingkai audio upstream / audio_interrupted / prompt_operation sebelum tanda terima yang berhasil akan dibuang
- conn_init_ack(2).success=true dianggap siap; error_code=NOT_READY → Kirim ulang conn_init, **Jangan sambungkan kembali ke WS**
- Server mengirimkan ping setiap 5 detik, dan akan terputus jika tidak ada pong yang dikembalikan selama sekitar 15 detik (frame data biasa tidak diperbarui) - perpustakaan websockets secara otomatis mengembalikan pong.
- Sinyal uplink: 5=call_hangup 7=audio_interrupted 9=input_transcription 10=output_transcription
- Sinyal downlink: 2=conn_init_ack 6=force_hangup (kemudian server mematikan WS)

Otentikasi: Skenario server menggunakan Authorization Header (file ini), dan skenario browser hanya menggunakan parameter kueri client_secret.
"""
from __future__ import annotations

import asyncio
import json
import os
import ssl
import sys
import time

import websockets

try:
    import certifi
    _CA_FILE = certifi.where()
except Exception:
    _CA_FILE = None


def ssl_context() -> ssl.SSLContext:
    """Truststore dengan asal (sertifikasi) yang sama dengan httpx - CA sistem mungkin tidak ada dalam lingkungan paket/ringan."""
    if _CA_FILE:
        try:
            return ssl.create_default_context(cafile=_CA_FILE)
        except Exception:
            pass
    return ssl.create_default_context()


TYPE_CONN_INIT, TYPE_CONN_INIT_ACK = 1, 2
TYPE_HANGUP, TYPE_FORCE_HANGUP = 5, 6
TYPE_INTERRUPT, TYPE_INPUT_TEXT, TYPE_OUTPUT_TEXT = 7, 9, 10
TYPE_PROMPT_OPERATION = 11        # Peralihan/penghapusan gambar referensi (siswa referensi R2V): mengganti pakaian/mengambil produk yang ditentukan/mengubah latar belakang
TYPE_PROMPT_OPERATION_ACK = 12    # Tanda terima gambar referensi: {"prompt_operation_ack": {"success": true}}
TYPE_PROMPT_OPERATION_ERR = 14    # Kesalahan gambar referensi (buka hanya setelah sukses 12)

# Memproses klasifikasi conn_init_ack.error_code
RETRYABLE_CODES = {"NOT_READY"}


def _ws_proxy() -> str | bool | None:
    """macOS terhubung langsung ke Vidu secara default, dan sistem lain mempertahankan perilaku proksi otomatis soket web.

 VIDU_WS_PROXY dapat diatur ke alamat langsung, sistem atau proxy. Proxy SOCKS memerlukan python-socks.
    """
    value = os.environ.get("VIDU_WS_PROXY", "").strip()
    if value.lower() == "direct":
        return None
    if value.lower() == "system":
        return True
    if value:
        return value
    return None if sys.platform == "darwin" else True


def envelope(t: int, live_id: str, payload: dict, conn_id: str, seq: int) -> dict:
    return {"type": t, "live_id": str(live_id), "conn_id": conn_id,
            "seq_id": seq, "payload": payload}


class ComponentSignaling:
    def __init__(self, host: str, live_id: str, ws_path: str,
                 conn_id: str | None = None, api_key: str | None = None):
        self.host = host
        self.live_id = str(live_id)
        self.ws_path = ws_path or "/live/v1/external-lives/{live_id}/stream"
        self.conn_id = conn_id or f"comp-{time.time_ns() % 10**9}"
        self.api_key = api_key
        self.ws = None
        self.seq = 0
        self.audio_bytes = 0          # Byte PCM upstream (diagnostik: audio 48B = 1ms)
        self.last_send = 0.0
        self.last_recv = 0.0
        self.closing = False
        self.events: asyncio.Queue = asyncio.Queue()   # Peristiwa ke bawah (6/-1/tipe tidak diketahui) memompa mesin
        self.init_ok = False
        self._ack_evt: asyncio.Event = asyncio.Event()
        self._ack: dict = {}
        self._listener: asyncio.Task | None = None
        # Pengumpulan bukti pemutusan (2026-10-10 "Sambil bernyanyi, mengetik, dan mengobrol beberapa kata, alirannya terputus"): Catat siapa yang mematikannya dan kode apa.
        # Close_code/alasan server dapat dibedakan dari "peer close" karena hubungan batas waktu/audit/batas detak jantung.
        self.close_info: dict = {}

    # ----------Membuat koneksi/inisialisasi ----------

    async def connect(self) -> None:
        path = self.ws_path.format(live_id=self.live_id)
        url = f"wss://{self.host}{path}?conn_id={self.conn_id}"
        headers = {"Authorization": f"Token {self.api_key}"} if self.api_key else {}
        self.ws = await websockets.connect(url, additional_headers=headers, max_size=None,
                                           ssl=ssl_context(), ping_interval=10,
                                           ping_timeout=20, close_timeout=5,
                                           proxy=_ws_proxy())
        self.last_send = self.last_recv = time.time()
        self._listener = asyncio.create_task(self._pump())

    async def _pump(self) -> None:
        """Baca baris berikutnya. Di versi baru websockets, saat peer ditutup, `async for` berakhir secara normal alih-alih menimbulkan kesalahan.
 Oleh karena itu, tidak peduli bagaimana Anda keluar, Anda harus menambahkan acara type=-1 ke lapisan atas, jika tidak, mesin akan menganggap sesi tersebut masih hidup."""
        try:
            async for raw in self.ws:
                self.last_recv = time.time()
                if not isinstance(raw, str):
                    continue          # Secara teoritis, server tidak mengirimkan biner; itu mengabaikannya bahkan jika mereka diterima.
                try:
                    msg = json.loads(raw)
                except Exception:
                    continue
                t = msg.get("type")
                p = msg.get("payload") or {}
                if t == TYPE_CONN_INIT_ACK:
                    ack = p.get("conn_init_ack") or {}
                    self._ack = {"success": bool(ack.get("success")),
                                 "error_code": ack.get("error_code") or "",
                                 "error_msg": ack.get("error_msg") or ""}
                    if self._ack["success"]:
                        self.init_ok = True
                    self._ack_evt.set()
                    continue
                await self.events.put(msg)
        except websockets.ConnectionClosed as e:
            self.close_info = {"who": "closed", "code": getattr(e, "code", None),
                               "reason": str(getattr(e, "reason", "") or "")[:120]}
        except asyncio.CancelledError:
            raise
        except Exception as e:
            self.close_info = {"who": "error", "error": f"{type(e).__name__}: {str(e)[:120]}"}
        if not self.closing:
            self.close_info.setdefault("who", "peer_eof")   # async-for berakhir secara normal = peer ditutup
            await self.events.put({"type": -1, "payload": {"event": "ws_closed",
                                                           "close": dict(self.close_info)}})

    async def conn_init(self, retries: int = 15, interval: float = 2.0) -> bool:
        """Kirim conn_init hingga tanda terima berhasil. NOT_READY Coba lagi secara normal (tidak ada koneksi ulang);
 LIVE_ENDED / LIVE_CONN_INIT_FAILED menampilkan RuntimeError (perlu membuat ulang sesi)."""
        last_code = ""
        for attempt in range(1, retries + 1):
            if self.closing or self.ws is None:
                return False
            self._ack_evt.clear()
            self._ack = {}
            await self._send(TYPE_CONN_INIT, {"conn_init": {"version": 1}})
            try:
                await asyncio.wait_for(self._ack_evt.wait(), timeout=interval)
            except asyncio.TimeoutError:
                last_code = "ack_timeout"
                continue
            ack = self._ack
            if ack.get("success"):
                return True
            last_code = ack.get("error_code") or "unknown"
            if last_code not in RETRYABLE_CODES:
                raise RuntimeError(
                    f"koneksi_init gagal: {last_code} {ack.get('error_msg') or ''}".strip())
        raise RuntimeError(f"conn_init belum siap beberapa kali (terakhir kali: {last_code})")

    # ---------- Ke atas ----------

    async def _send(self, t: int, payload: dict) -> None:
        if self.ws is None:
            raise RuntimeError("WS tidak terhubung")
        self.seq += 1
        self.last_send = time.time()
        await self.ws.send(json.dumps(envelope(t, self.live_id, payload, self.conn_id, self.seq),
                                      ensure_ascii=False))

    async def send_input_text(self, content: str) -> None:
        await self._send(TYPE_INPUT_TEXT, {"text_msg": {
            "msg_id": f"in-{self.seq + 1}", "content": content,
            "timestamp": int(time.time() * 1000)}})

    async def send_output_text(self, content: str) -> None:
        await self._send(TYPE_OUTPUT_TEXT, {"text_msg": {
            "msg_id": f"out-{self.seq + 1}", "content": content,
            "timestamp": int(time.time() * 1000)}})

    async def interrupt(self) -> None:
        await self._send(TYPE_INTERRUPT, {})

    async def prompt_operation(self, images: list[dict] | None = None,
                               op_type: str = "switch") -> None:
        """Operasi gambar referensi (operasi_prompt type11): switch=tutup gambar referensi / hapus=hapus.

 Perilaku server (pengujian sebenarnya pada 17-10-2026): **Tidak ada ack yang akan dikembalikan jika berhasil** (layar akan berubah dalam beberapa detik), dan hanya ack yang akan dikembalikan jika gagal. ketik=14;
 **Jangan kirim ulang** → Jangan "mengirim ulang tanpa pemberitahuan". item gambar: {image_uri, image_id, kind?, user_text?},
 1~3 foto sekaligus; jenis ∈ objek (benda genggam) / pakaian (pakaian ganti, pengukuran sebenarnya **tidak mentransmisikan lebih stabil**) / latar belakang (perubahan latar belakang)."""
        payload: dict = {"op_type": op_type or "switch"}
        if images:
            payload["images"] = images
        await self._send(TYPE_PROMPT_OPERATION, {"prompt_operation": payload})

    async def hangup(self, reason: str = "client_hangup") -> None:
        await self._send(TYPE_HANGUP, {"hangup": {"hangup_reason": reason}})

    async def send_audio(self, data: bytes) -> None:
        """Bingkai biner PCM telanjang (s16le/24kHz/mono). Penelepon bertanggung jawab untuk memberi makan dengan kecepatan waktu nyata."""
        if self.ws is None:
            raise RuntimeError("WS tidak terhubung")
        self.last_send = time.time()
        self.audio_bytes += len(data)
        await self.ws.send(data)

    # ---------- Tutup ----------

    async def close(self) -> None:
        self.closing = True
        if self._listener:
            try:
                self._listener.cancel()
            except Exception:
                pass
        if self.ws:
            try:
                await self.ws.close()
            except Exception:
                pass

    def stats(self) -> dict:
        return {"conn_id": self.conn_id, "seq": self.seq,
                "audio_bytes": self.audio_bytes,
                "audio_seconds": round(self.audio_bytes / 48000.0, 2),
                "idle_send": round(time.time() - self.last_send, 1),
                "idle_recv": round(time.time() - self.last_recv, 1),
                "init_ok": self.init_ok}
