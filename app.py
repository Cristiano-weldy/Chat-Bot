import os
import requests
from flask import Flask, jsonify, request, send_from_directory

app = Flask(__name__, static_folder=".", static_url_path="")

DAFTAR_MODEL = [
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
]
SYSTEM_PROMPT = (
    "Kamu adalah Chatbot Sederhana, asisten yang membantu menjawab pertanyaan apa pun. "
    "Jawab dalam bahasa yang dipakai pengguna (utamakan bahasa Indonesia), "
    "dengan jelas, langsung ke inti, dan tidak bertele-tele. "
    "Kalau tidak yakin atau tidak tahu, katakan terus terang."
)


def ambil_api_key() -> str:
    return os.environ.get("GEMINI_API_KEY", "").strip()


@app.errorhandler(Exception)
def tangani_error(exc):
    status = getattr(exc, "code", 500)
    if not isinstance(status, int) or status < 400 or status > 599:
        status = 500
    return jsonify({"error": f"Terjadi kesalahan pada server: {exc}"}), status


@app.route("/")
def beranda():
    return send_from_directory(".", "index.html")


@app.route("/api/chat", methods=["POST"])
def chat():
    api_key = ambil_api_key()
    if not api_key:
        return jsonify({"error": "GEMINI_API_KEY belum diatur di environment server."}), 500

    payload = request.get_json(silent=True) or {}
    riwayat = payload.get("messages") or []

    percakapan = riwayat[-20:]
    while percakapan and percakapan[0].get("role") != "user":
        percakapan = percakapan[1:]

    isi = [
        {
            "role": "user" if m.get("role") == "user" else "model",
            "parts": [{"text": str(m.get("content", ""))}],
        }
        for m in percakapan
        if str(m.get("content", "")).strip()
    ]

    if not isi:
        return jsonify({"error": "Pesan kosong."}), 400

    badan = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": isi,
    }

    last_status = 500
    last_msg = "Gagal menghubungi Gemini."

    for model_aktif in DAFTAR_MODEL:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model_aktif}:generateContent?key={api_key}"
        )
        try:
            r = requests.post(url, json=badan, timeout=30)
            try:
                data = r.json() if r.content else {}
            except ValueError:
                data = {}
        except Exception as exc:
            last_status = 502
            last_msg = f"Koneksi ke Gemini gagal: {exc}"
            continue

        if r.ok:
            kandidat = data.get("candidates") or []
            bagian = (kandidat[0].get("content") or {}).get("parts") or [] if kandidat else []
            teks = "".join(p.get("text", "") for p in bagian) or "Maaf, saya tidak bisa menjawab itu."
            return jsonify({"reply": teks})

        last_status = int(r.status_code)
        last_msg = ((data.get("error") or {}).get("message")) or last_msg
        if last_status not in (503, 429, 404):
            break

    return jsonify({"error": last_msg}), last_status


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
