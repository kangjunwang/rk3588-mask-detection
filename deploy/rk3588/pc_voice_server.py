import argparse
import base64
import json
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Speaker:
    def __init__(self):
        self.lock = threading.Lock()

    def say(self, text):
        with self.lock:
            text64 = base64.b64encode(text.encode("utf-8")).decode("ascii")
            script = (
                "Add-Type -AssemblyName System.Speech; "
                f"$text = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('{text64}')); "
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                "$s.Rate = 0; $s.Volume = 100; "
                "$s.Speak($text);"
            )
            encoded = base64.b64encode(script.encode("utf-16le")).decode("ascii")
            subprocess.run(
                ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-EncodedCommand", encoded],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )


def make_handler(speaker):
    class VoiceHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith("/health"):
                self._send_json({"ok": True})
                return
            self.send_error(404)

        def do_POST(self):
            if self.path != "/say":
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw.decode("utf-8"))
                text = str(payload.get("text", "")).strip()
            except (json.JSONDecodeError, UnicodeDecodeError):
                self.send_error(400, "invalid json")
                return
            if not text:
                self.send_error(400, "missing text")
                return
            print(f"say: {text}")
            threading.Thread(target=speaker.say, args=(text,), daemon=True).start()
            self._send_json({"ok": True})

        def log_message(self, fmt, *args):
            return

        def _send_json(self, payload):
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return VoiceHandler


def main():
    parser = argparse.ArgumentParser(description="PC voice server for RK3588 remote speech.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), make_handler(Speaker()))
    print(f"PC voice server listening on http://{args.host}:{args.port}/say")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
