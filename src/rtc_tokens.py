"""Penerbitan token autentikasi RTC (digunakan saat customer_rtc menyiapkan salurannya sendiri).

- ARTC (Alibaba Cloud): Tanda tangan penyambungan SHA-256, kemasan defaultnya adalah Token Base64 untuk keanggotaan parameter tunggal.
 stempel waktu kedaluwarsa dalam hitungan detik Unix.
- TRTC (Tencent Cloud): UserSig (TLS 2.0, varian hmac-sha256 + zlib + base64)
- Agora: Belum diterapkan (mulai cepat resmi hadir dengan versi JS, kami akan menambahkannya bila diperlukan)

Kunci penandatanganan hanya digunakan di file ini (server) dan tidak akan pernah didistribusikan ke browser.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
import zlib

GSLB_DEFAULT = "https://rgslb.rtc.aliyuncs.com"


# ────────────??

def artc_token(app_id: str, app_key: str, channel_id: str, user_id: str,
               timestamp: int, nonce: str = "") -> str:
    return hashlib.sha256(
        f"{app_id}{app_key}{channel_id}{user_id}{nonce}{timestamp}".encode("utf-8")
    ).hexdigest()


def build_artc_join_envelope(app_id: str, channel_id: str, user_id: str,
                             token: str, timestamp: int,
                             gslb: str = GSLB_DEFAULT) -> str:
    """amplop authinfo (bentuk 'authinfo' buildArtcJoinToken dari web mulai cepat/rtc.js)."""
    return json.dumps({
        "appid": app_id,
        "channelid": channel_id,
        "userid": user_id,
        "timestamp": int(timestamp),
        "token": token,
        "gslb": [gslb],
    }, ensure_ascii=False)


def artc_authinfo_b64(app_id: str, app_key: str, channel_id: str, user_id: str,
                      ttl_seconds: int = 24 * 3600, nonce: str = "", *,
                      legacy_hmac: bool = False) -> dict:
    """Hasilkan Token Base64 untuk bergabung dalam konferensi parameter tunggal Alibaba Cloud."""
    ts = int(time.time()) + int(ttl_seconds)
    fields = {"appid": app_id, "channelid": channel_id, "nonce": nonce,
              "timestamp": ts, "userid": user_id}
    if legacy_hmac:
        digest = hmac.new(app_key.encode("utf-8"), json.dumps(fields).encode("utf-8"),
                          hashlib.sha256).hexdigest()
    else:
        digest = artc_token(app_id, app_key, channel_id, user_id, ts, nonce=nonce)
    fields["token"] = digest
    return {"token": base64.b64encode(json.dumps(fields).encode("utf-8")).decode("utf-8"),
            "timestamp": ts, "shape": "authinfo_b64"}


def sign_artc(app_id: str, app_key: str, channel_id: str, user_id: str,
              ttl_seconds: int = 24 * 3600, token_shape: str = "authinfo_b64") -> dict:
    """token_bentuk:
 - authinfo_b64 SHA-256 + Base64 Token (default, untuk keanggotaan ARTC yang disiapkan sendiri)
 - hmac_b64 mempertahankan metode penandatanganan HMAC lama yang dipilih secara eksplisit
 - concat_json sha256 bare hex package authinfo JSON envelope (default quickstart resmi, aplikasi RTC 3.0 lama)
 - hex telanjang sha256 mentah
    """
    if token_shape in ("", None, "authinfo_b64", "hmac_b64"):
        return artc_authinfo_b64(app_id, app_key, channel_id, user_id, ttl_seconds,
                                 legacy_hmac=token_shape == "hmac_b64")
    ts = int(time.time()) + int(ttl_seconds)
    raw = artc_token(app_id, app_key, channel_id, user_id, ts)
    token = build_artc_join_envelope(app_id, channel_id, user_id, raw, ts) \
        if token_shape in ("authinfo", "concat_json") else raw
    return {"token": token, "timestamp": ts,
            "shape": "concat_json" if token != raw else "raw"}


# ─────────────────────────── TRTC (Tencent Cloud RTC) ───────────────────────────

def trtc_usersig(sdk_app_id, secret_key: str, user_id: str,
                 ttl_seconds: int = 24 * 3600) -> str:
    now = int(time.time())
    base = {
        "TLS.ver": "2.0",
        "TLS.identifier": str(user_id),
        "TLS.sdkappid": int(sdk_app_id),
        "TLS.expire": int(ttl_seconds),
        "TLS.time": now,
    }
    # Urutan kolom dalam string yang akan ditandatangani adalah bagian dari protokol dan tidak dapat diubah.
    content = (
        f"TLS.identifier:{base['TLS.identifier']}\n"
        f"TLS.sdkappid:{base['TLS.sdkappid']}\n"
        f"TLS.time:{base['TLS.time']}\n"
        f"TLS.expire:{base['TLS.expire']}\n"
    )
    base["TLS.sig"] = base64.b64encode(
        hmac.new(secret_key.encode("utf-8"), content.encode("utf-8"), hashlib.sha256).digest()
    ).decode()
    compressed = zlib.compress(json.dumps(base, separators=(",", ":")).encode("utf-8"))
    # Varian TRTC base64: +/ → *- , = → _
    return (base64.b64encode(compressed).decode()
            .replace("+", "*").replace("/", "-").replace("=", "_"))


def sign_trtc(sdk_app_id, secret_key: str, user_id: str,
              ttl_seconds: int = 24 * 3600) -> dict:
    return {"token": trtc_usersig(sdk_app_id, secret_key, user_id, ttl_seconds),
            "timestamp": int(time.time()) + int(ttl_seconds), "shape": "usersig"}


# ────────────────────────── Pintu masuk terpadu ───────────────────────────

def sign_viewers(provider: str, rtc_conf: dict, channel_id: str,
                 users: list[str], ttl_seconds: int = 24 * 3600) -> dict[str, dict]:
    """Tanda tangani sertifikat tampilan untuk setiap pengguna: {user_id: {token, timestamp, shape}}."""
    provider = (provider or "artc").strip().lower()
    out: dict[str, dict] = {}
    if provider == "artc":
        c = rtc_conf.get("artc") or {}
        if not c.get("app_id") or not c.get("app_key"):
            raise RuntimeError("rtc.artc.app_id/app_key tidak dikonfigurasi (config.json)")
        for u in users:
            out[u] = sign_artc(c["app_id"], c["app_key"], channel_id, u,
                               ttl_seconds, c.get("token_shape", "authinfo_b64"))
    elif provider == "trtc":
        c = rtc_conf.get("trtc") or {}
        if not c.get("sdk_app_id") or not c.get("secret_key"):
            raise RuntimeError("rtc.trtc.sdk_app_id/secret_key tidak dikonfigurasi (config.json)")
        for u in users:
            out[u] = sign_trtc(c["sdk_app_id"], c["secret_key"], u, ttl_seconds)
    else:
        raise RuntimeError(f"Mode pelanggan saat ini tidak mendukung penyedia={provider}(mendukung seni/trtc)")
    return out
