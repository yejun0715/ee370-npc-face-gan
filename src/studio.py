"""NPC 얼굴 스튜디오. python src/studio.py --open"""
import argparse
import base64
import io
import json
import threading
import webbrowser
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import torch

from model import ROOT, EPOCHS, MAX_SEED, between, load_generator

ASSETS = Path(__file__).resolve().parent
FILES = {"/": ("studio.html", "text/html"), "/studio.css": ("studio.css", "text/css"),
         "/studio.js": ("studio.js", "text/javascript")}
model_lock = threading.Lock()


@lru_cache(maxsize=5)
def checkpoint(epoch, run):
    directory = ROOT / "results" / ("lower_d" if run == "lower_d" else "") / "models"
    return load_generator(epoch, directory)


@lru_cache(maxsize=24)
def make_strip(epoch, run, seed_a, seed_b):
    with model_lock:
        model = checkpoint(epoch, run)
        return [between(model, seed_a, seed_b, step) for step in range(11)]


def png(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def number(query, name, default, lower, upper):
    value = int(query.get(name, [str(default)])[0])
    if not lower <= value <= upper:
        raise ValueError(f"{name}: {lower}~{upper} 범위를 사용하세요.")
    return value


class Handler(BaseHTTPRequestHandler):
    def send_bytes(self, body, mime, status=200, filename=None):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(body)

    def reply_json(self, data, status=200):
        self.send_bytes(json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8", status)

    def do_GET(self):
        request = urlsplit(self.path)
        if request.path in FILES:
            name, mime = FILES[request.path]
            self.send_bytes((ASSETS / name).read_bytes(), mime + "; charset=utf-8")
            return
        if request.path not in ("/api/strip", "/api/export"):
            self.send_error(404)
            return
        try:
            query = parse_qs(request.query, keep_blank_values=True)
            epoch = number(query, "epoch", 30, 1, 80)
            run = query.get("run", ["base"])[0]
            allowed = {"base": EPOCHS, "lower_d": (30, 80)}
            if run not in allowed or epoch not in allowed[run]:
                raise ValueError("지원하는 실험과 에폭 조합을 선택하세요.")
            a = number(query, "a", 42, 0, MAX_SEED)
            b = number(query, "b", 87, 0, MAX_SEED)
            images = make_strip(epoch, run, a, b)
            if request.path == "/api/strip":
                self.reply_json({"frames": [base64.b64encode(png(im)).decode() for im in images]})
                return
            step = number(query, "step", 5, 0, 10)
            kind = query.get("type", ["png"])[0]
            prefix = f"npc_{run}_e{epoch}_a{a}_b{b}"
            if kind == "png":
                self.send_bytes(png(images[step]), "image/png", filename=f"{prefix}_t{step:02}.png")
            elif kind == "gif":
                output = io.BytesIO()
                images[0].save(output, format="GIF", save_all=True, append_images=images[1:],
                               duration=180, loop=0, optimize=False)
                self.send_bytes(output.getvalue(), "image/gif", filename=f"{prefix}.gif")
            else:
                raise ValueError("저장 형식은 png 또는 gif입니다.")
        except (ValueError, FileNotFoundError) as error:
            self.reply_json({"error": str(error)}, 400)
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="기본 브라우저에서 열기")
    args = parser.parse_args()
    torch.set_num_threads(2)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    address = f"http://127.0.0.1:{server.server_port}"
    print(f"NPC 얼굴 스튜디오  {address}  (종료: Ctrl+C)", flush=True)
    if args.open:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
