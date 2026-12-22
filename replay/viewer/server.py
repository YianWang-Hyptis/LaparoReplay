import json
import re
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import numpy as np

from .field import from_disk, from_training, pack

STATIC = Path(__file__).parent


def read(p):
    return json.loads(p.read_text())


class Stream:
    def __init__(self, output, every=250, frame=0):
        self.root = Path(output).expanduser().resolve()
        self.folder = self.root / "viewer"
        cfg = read(self.root / "config.json")
        sch = cfg["schedule"]
        self.n = sch["frames"]
        self.total = int(sch["final_iteration"])
        self.fit = int(cfg["optimization"]["iterations"])
        self.gains = [
            cfg["field"].get("deform_" + k + "_gain", 1.0)
            for k in ("xyz", "rotation", "scaling")
        ]
        self.poses = np.load(self.root / "input/poses_bounds.npy", allow_pickle=False)
        if len(self.poses) != self.n or not 0 <= frame < self.n or every < 1:
            raise ValueError("Invalid preview interval, camera or frame")
        self.frame, self.every = frame, every
        self.windows = []
        self.window_steps = sch.get("memory_iterations_per_window")
        self.current = None
        self.disk = (None, None)
        self.update = {}
        self.mutex = threading.Lock()
        self.ready = threading.Event()
        self.ready.set()
        self.worker = None
        self.error = None
        self.online = False

    def stages(self):
        result = {}
        if (self.root / "input/points3d.ply").is_file():
            result[0] = ("seed", self.root / "input/points3d.ply")
        for p in self.folder.glob("step_*_*.bin"):
            m = re.fullmatch(r"step_(\d+)_(\d+)\.bin", p.name)
            if m:
                result[int(m[1])] = ("snapshot", p, int(m[2]))
        for i in {self.fit, self.total}:
            p = self.root / "point_cloud" / f"iteration_{i}" / "point_cloud.ply"
            if not p.is_file():
                continue
            if i == self.total and self.total != self.fit:
                marker = p.parent / "temporal_material_required.json"
                if not marker.exists() or read(marker)["state"] != "COMPLETE":
                    continue
            result[i] = ("checkpoint", p)
        active = self.current
        if active is not None:
            result[active[0]] = ("live", active[1])
        return result

    def status(self):
        d = self.stages()
        run = read(self.root / "run.json")
        start = max(d, default=0)
        state = dict(progress=start, count=None, phase="Checkpoint", loss=None)
        if (self.folder / "progress.json").exists():
            state.update(read(self.folder / "progress.json"))
        if self.update:
            state.update(self.update)
        state.update(
            total=self.total,
            fit=self.fit,
            n=self.n,
            reference=self.frame,
            status=run["state"],
            live=self.online,
            windows=list(self.windows),
            error=self.error,
            focal=float(self.poses[0, 14]),
            data=[
                dict(step=i, kind=v[0], fixed=v[2] if v[0] == "snapshot" else None)
                for i, v in sorted(d.items())
            ],
        )
        return state

    def get(self, step, frame):
        with self.mutex:
            item = self.stages().get(step)
            if item is None or not 0 <= frame < self.n:
                raise KeyError
            kind, src = item[:2]
            if kind == "snapshot":
                if frame != item[2]:
                    raise KeyError
                return src.read_bytes()
            saved = self.folder / f"step_{step}_{frame}.bin"
            # Reuse the captured camera view without paging in the full checkpoint.
            if kind in ("live", "checkpoint") and saved.is_file():
                return saved.read_bytes()
            if kind == "live":
                field = src
            else:
                if self.disk[0] != src:
                    self.disk = (None, None)
                    self.disk = (
                        src,
                        from_disk(src, step == self.total and self.fit != self.total),
                    )
                field = self.disk[1]
            return pack(field, self.poses, self.gains, frame)

    def save(self, step, field):
        try:
            dst = self.folder / f"step_{step}_{self.frame}.bin"
            partial = dst.with_suffix(".partial")
            partial.write_bytes(pack(field, self.poses, self.gains, self.frame))
            partial.replace(dst)
        except Exception as e:
            self.error = str(e)
            print("Preview snapshot failed:", e, flush=True)
        finally:
            self.ready.set()

    def capture(self, step, pc, phase, loss):
        if phase == "Window fitting" and self.window_steps and step % self.window_steps == 0:
            self.windows.append((step // self.window_steps, len(pc._xyz)))
        snap = step in (0, self.fit, self.total) or step % self.every == 0
        if step % 10 and not snap:
            return
        state = dict(
            progress=step,
            phase=phase,
            count=len(pc._xyz),
            loss=None if loss is None else round(float(loss.detach()), 6),
        )
        self.update = state
        if not snap:
            return
        path = self.folder / "progress.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state))
        tmp.replace(path)
        if step in (self.fit, self.total):
            self.ready.wait(8)
        if not self.ready.is_set():
            return
        field = from_training(pc)
        self.current = (step, field)
        self.ready.clear()
        self.worker = threading.Thread(target=self.save, args=(step, field), daemon=True)
        self.worker.start()


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, stream, port):
        if not 0 <= port <= 65535:
            raise ValueError("Invalid preview port")
        self.token = secrets.token_urlsafe(24)
        self.stream = stream
        super().__init__(("127.0.0.1", port), Request)
        self.url = f"http://127.0.0.1:{self.server_port}/#{self.token}"

    def start(self):
        self.thread = threading.Thread(target=self.serve_forever, daemon=True)
        self.thread.start()
        print("Preview:", self.url, flush=True)

    def close(self):
        self.shutdown()
        self.server_close()
        self.thread.join(timeout=2)
        if self.stream.worker:
            self.stream.worker.join(timeout=12)


class Request(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def reply(self, code, data=b"", mime="text/plain"):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; object-src 'none'",
        )
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        host = self.headers.get("Host", "")
        if not re.fullmatch(r"(127\.0\.0\.1|localhost):[0-9]{1,5}", host):
            return self.reply(403)
        if self.headers.get("Origin", "http://" + host) != "http://" + host:
            return self.reply(403)
        stream = self.server.stream
        try:
            if self.path == "/":
                return self.reply(
                    200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8"
                )
            if self.path == "/app.js":
                return self.reply(200, (STATIC / "app.js").read_bytes(), "text/javascript")
            if self.path == "/favicon.ico":
                return self.reply(204)
            if not secrets.compare_digest(
                self.headers.get("Authorization", ""), "Bearer " + self.server.token
            ):
                return self.reply(403)
            if self.path == "/state":
                return self.reply(
                    200,
                    json.dumps(stream.status(), allow_nan=False).encode(),
                    "application/json",
                )
            m = re.fullmatch(r"/view/([0-9]{1,9})/([0-9]{1,7})", self.path)
            if m:
                data = stream.get(int(m[1]), int(m[2]))
                return self.reply(200, data, "application/octet-stream")
            return self.reply(404)
        except (BrokenPipeError, ConnectionResetError):
            return
        except KeyError:
            return self.reply(404)
        except Exception as e:
            print("Preview request:", repr(e), flush=True)
            self.reply(503, b"Checkpoint not ready")
