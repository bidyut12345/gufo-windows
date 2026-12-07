#!/usr/bin/env python3
"""Unit tests for persistent history and shared active queue in tools/windows/image-webui.py."""

from __future__ import annotations

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import io
import json
import os
import tempfile
import threading
import time
import unittest
from unittest import mock
import urllib.error
import urllib.request


_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_WEBUI_PATH = os.path.join(_REPO_ROOT, "tools", "windows", "image-webui.py")


def _load_webui():
    spec = importlib.util.spec_from_file_location("image_webui_queue_test_mod", _WEBUI_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_png_bytes(width: int = 32, height: int = 32, color=(40, 140, 220, 255)) -> bytes:
    from PIL import Image  # type: ignore

    img = Image.new("RGBA", (width, height), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _png_size(data: bytes) -> tuple[int, int]:
    from PIL import Image  # type: ignore

    img = Image.open(io.BytesIO(data))
    img.load()
    return img.width, img.height


def _build_multipart(
    fields: dict[str, str], files: list[tuple[str, str, bytes]]
) -> tuple[str, bytes]:
    boundary = "----GufoImageQueueTestBoundary"
    parts: list[bytes] = []
    for k, v in fields.items():
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode("utf-8")
        )
    for field_name, filename, file_bytes in files:
        parts.append(
            (
                f'--{boundary}\r\n'
                f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'
                f"Content-Type: image/png\r\n\r\n"
            ).encode("utf-8")
            + file_bytes
            + b"\r\n"
        )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    return f"multipart/form-data; boundary={boundary}", b"".join(parts)


class ImageWebuiQueueHistoryTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.state_path = os.path.join(self.tmpdir.name, "image_webui_state.json")
        self.prev_env = os.environ.get("GUFO_IMAGE_WEBUI_STATE_PATH")
        os.environ["GUFO_IMAGE_WEBUI_STATE_PATH"] = self.state_path
        self.webui = _load_webui()
        self.webui._QUEUE_WORKER_STARTED = False
        self.webui._QUEUE_ACTIVE = True
        with self.webui._SHARED_QUEUE_LOCK:
            self.webui._SHARED_QUEUE.clear()
            self.webui._SHARED_RESULTS.clear()

    def tearDown(self) -> None:
        if self.prev_env is None:
            os.environ.pop("GUFO_IMAGE_WEBUI_STATE_PATH", None)
        else:
            os.environ["GUFO_IMAGE_WEBUI_STATE_PATH"] = self.prev_env
        self.tmpdir.cleanup()

    def _http_json(self, url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
        data = json.dumps(payload).encode("utf-8") if payload is not None else (b"" if method == "POST" else None)
        headers = {"Content-Type": "application/json"} if payload is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def _wait_for_queue_idle(self, base_url: str, timeout: float = 10.0) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            _, snap = self._http_json(f"{base_url}/api/queue")
            if not any(q["status"] in ("queued", "running") for q in snap["queue"]):
                return snap
            time.sleep(0.05)
        self.fail("Timed out waiting for image queue to finish")

    def test_persistent_history_and_restored_queue_across_reload(self) -> None:
        png_bytes = _make_png_bytes(48, 48, (200, 90, 50, 255))
        saved = self.webui._save_result_png_bytes(
            png_bytes,
            prompt="Persisted sunset",
            meta="generate | 48x48 | 1.2s",
            mode="generate",
            model="qwen-image-2.1-turbo",
            width=48,
            height=48,
            steps=8,
            guidance_scale=1.0,
            seed=42,
            elapsed_sec=1.2,
        )
        res_id = saved["id"]

        with self.webui._SHARED_QUEUE_LOCK:
            self.webui._SHARED_QUEUE.append(
                {
                    "id": "q_99",
                    "tab": "generate",
                    "prompt": "Interrupted job",
                    "size": "1024x1024",
                    "status": "running",
                    "progress": 50,
                    "status_text": "Generating...",
                    "started_at": 12345.0,
                    "cancelled": False,
                    "created_at": 1.0,
                }
            )
            self.webui._save_persistent_state_locked()

        # Simulate fresh process reload against the same state DB.
        webui2 = _load_webui()
        webui2._load_persistent_state()
        snap = webui2._public_queue_snapshot()

        self.assertFalse(snap["queue_active"])
        self.assertEqual(len(snap["queue"]), 1)
        self.assertEqual(snap["queue"][0]["id"], "q_99")
        self.assertEqual(snap["queue"][0]["status"], "queued")
        self.assertEqual(snap["queue"][0]["status_text"], "Queued (restored)")
        self.assertEqual(len(snap["results"]), 1)
        self.assertEqual(snap["results"][0]["id"], res_id)
        self.assertEqual(snap["results"][0]["prompt"], "Persisted sunset")

        # Mark worker started so restored item isn't auto-executed against dummy backend.
        webui2._QUEUE_WORKER_STARTED = True
        handler = webui2.make_handler("http://127.0.0.1:1", "qwen-image-2.1-turbo")
        srv = webui2.ReusableThreadingHTTPServer(("127.0.0.1", 0), handler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            base = f"http://127.0.0.1:{srv.server_port}"
            with urllib.request.urlopen(f"{base}/api/results/{res_id}/content", timeout=5) as r:
                self.assertEqual(r.status, 200)
                self.assertEqual(r.read(), png_bytes)
            with urllib.request.urlopen(f"{base}/api/results/{res_id}/content?download=1", timeout=5) as r:
                self.assertIn("attachment;", r.headers.get("Content-Disposition", ""))
        finally:
            srv.shutdown()
            srv.server_close()

    def test_shared_queue_generate_edit_upscale_and_delete(self) -> None:
        gen_png = _make_png_bytes(32, 32, (10, 200, 120, 255))
        edit_png = _make_png_bytes(40, 24, (220, 180, 30, 255))
        recorded_requests: list[tuple[str, dict | int]] = []
        fail_next = {"flag": False}

        class MockBackendHandler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0") or "0")
                body = self.rfile.read(length) if length > 0 else b""
                if fail_next["flag"]:
                    fail_next["flag"] = False
                    raw = json.dumps({"error": {"message": "Simulated backend error"}}).encode("utf-8")
                    self.send_response(500)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return

                if self.path == "/v1/images/generations":
                    req_obj = json.loads(body.decode("utf-8"))
                    recorded_requests.append((self.path, req_obj))
                    out_b64 = base64.b64encode(gen_png).decode("ascii")
                elif self.path == "/v1/images/edits":
                    recorded_requests.append((self.path, len(body)))
                    out_b64 = base64.b64encode(edit_png).decode("ascii")
                else:
                    self.send_response(404)
                    self.end_headers()
                    return

                raw = json.dumps({"data": [{"b64_json": out_b64}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        backend = ThreadingHTTPServer(("127.0.0.1", 0), MockBackendHandler)
        threading.Thread(target=backend.serve_forever, daemon=True).start()
        backend_url = f"http://127.0.0.1:{backend.server_port}"

        handler = self.webui.make_handler(backend_url, "qwen-image-2.1-turbo")
        srv = self.webui.ReusableThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{srv.server_port}"

        try:
            # 0. HTML UI includes queue and history sync primitives
            with urllib.request.urlopen(f"{base}/", timeout=5) as r:
                html = r.read().decode("utf-8")
            self.assertIn("queueCard", html)
            self.assertIn("historyCard", html)
            self.assertIn("BroadcastChannel", html)

            # 1. Pause queue, enqueue two generate jobs, verify ordering/move/delete
            _, snap = self._http_json(f"{base}/api/queue/pause", method="POST")
            self.assertFalse(snap["queue_active"])

            st1, s1 = self._http_json(
                f"{base}/api/queue",
                method="POST",
                payload={"tab": "generate", "prompt": "First prompt", "size": "512x512", "steps": 8},
            )
            self.assertEqual(st1, 202)
            q1 = s1["id"]

            st2, s2 = self._http_json(
                f"{base}/api/queue",
                method="POST",
                payload={"tab": "generate", "prompt": "Second prompt", "size": "512x512", "steps": 8},
            )
            self.assertEqual(st2, 202)
            q2 = s2["id"]
            self.assertEqual([x["id"] for x in s2["queue"]], [q1, q2])

            _, moved = self._http_json(
                f"{base}/api/queue/{q2}/move", method="POST", payload={"direction": "up"}
            )
            self.assertEqual([x["id"] for x in moved["queue"]], [q2, q1])

            _, after_del = self._http_json(f"{base}/api/queue/{q1}", method="DELETE")
            self.assertEqual([x["id"] for x in after_del["queue"]], [q2])

            # 2. Resume queue and let q2 run
            self._http_json(f"{base}/api/queue/start", method="POST")
            snap_done = self._wait_for_queue_idle(base)
            self.assertEqual(len(snap_done["queue"]), 0)
            self.assertEqual(len(snap_done["results"]), 1)
            gen_res_id = snap_done["results"][0]["id"]
            self.assertEqual(snap_done["results"][0]["prompt"], "Second prompt")

            # 3. Enqueue multipart edit job from another "tab"
            ctype, body = _build_multipart(
                {
                    "tab": "edit",
                    "prompt": "Combine first and second image",
                    "size": "auto",
                    "count": "1",
                    "guidance_scale": "1",
                    "strength": "1",
                },
                [
                    ("image[]", "ref1.png", gen_png),
                    ("image[]", "ref2.png", edit_png),
                ],
            )
            edit_req = urllib.request.Request(
                f"{base}/api/queue",
                data=body,
                headers={"Content-Type": ctype, "Content-Length": str(len(body))},
                method="POST",
            )
            with urllib.request.urlopen(edit_req, timeout=5) as r:
                self.assertEqual(r.status, 202)

            snap_edit = self._wait_for_queue_idle(base)
            self.assertEqual(len(snap_edit["results"]), 2)
            self.assertEqual(snap_edit["results"][0]["mode"], "edit")
            self.assertEqual(snap_edit["results"][0]["prompt"], "Combine first and second image")

            # 4. Upscale an existing history result via source_result_id (no upload)
            with mock.patch.object(self.webui, "_download_cached_file", return_value=False):
                self._http_json(
                    f"{base}/api/queue",
                    method="POST",
                    payload={
                        "tab": "upscale",
                        "source_result_id": gen_res_id,
                        "upscale_mode": "quality",
                        "upscale_target": "2x",
                        "prompt": "Second prompt (2x)",
                    },
                )
                snap_up = self._wait_for_queue_idle(base)
            self.assertEqual(len(snap_up["results"]), 3)
            up_res = snap_up["results"][0]
            self.assertEqual(up_res["mode"], "upscale")
            self.assertEqual((up_res["width"], up_res["height"]), (64, 64))
            with urllib.request.urlopen(f"{base}{up_res['image_url']}", timeout=5) as r:
                self.assertEqual(_png_size(r.read()), (64, 64))

            # 5. Failure + Retry flow
            fail_next["flag"] = True
            _, s_fail = self._http_json(
                f"{base}/api/queue",
                method="POST",
                payload={"tab": "generate", "prompt": "Retryable prompt", "size": "512x512"},
            )
            fail_qid = s_fail["id"]
            snap_failed = self._wait_for_queue_idle(base)
            self.assertEqual(len(snap_failed["queue"]), 1)
            self.assertEqual(snap_failed["queue"][0]["id"], fail_qid)
            self.assertEqual(snap_failed["queue"][0]["status"], "failed")
            self.assertIn("Simulated backend error", snap_failed["queue"][0]["error"])

            self._http_json(f"{base}/api/queue/{fail_qid}/retry", method="POST")
            snap_retried = self._wait_for_queue_idle(base)
            self.assertEqual(len(snap_retried["queue"]), 0)
            self.assertEqual(len(snap_retried["results"]), 4)
            self.assertEqual(snap_retried["results"][0]["prompt"], "Retryable prompt")

            # 6. Delete single history entry & clear remaining history
            _, after_single_del = self._http_json(f"{base}/api/results/{up_res['id']}", method="DELETE")
            self.assertEqual(len(after_single_del["results"]), 3)
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(f"{base}{up_res['image_url']}", timeout=5)
            self.assertEqual(ctx.exception.code, 404)

            _, after_clear = self._http_json(f"{base}/api/results/clear", method="POST")
            self.assertEqual(len(after_clear["results"]), 0)
            self.assertEqual(os.listdir(self.webui._results_files_dir()), [])

            # 7. Generate with post-upscale + diffusion-upscale + img2img init_image
            with mock.patch.object(self.webui, "_download_cached_file", return_value=False):
                self._http_json(
                    f"{base}/api/queue",
                    method="POST",
                    payload={
                        "tab": "generate",
                        "prompt": "Teapot post upscale",
                        "size": "32x32",
                        "steps": 8,
                        "post_upscale_scale": "2",
                        "post_upscale_mode": "quality",
                    },
                )
                snap_post = self._wait_for_queue_idle(base)
            self.assertEqual(len(snap_post["results"]), 2)
            # Newest first: upscaled (64x64) then base generated (32x32)
            self.assertEqual((snap_post["results"][0]["width"], snap_post["results"][0]["height"]), (64, 64))
            self.assertIn("upscale 2x", snap_post["results"][0]["prompt"])
            self.assertEqual((snap_post["results"][1]["width"], snap_post["results"][1]["height"]), (32, 32))

            base_res_id = snap_post["results"][1]["id"]
            self._http_json(
                f"{base}/api/queue",
                method="POST",
                payload={
                    "tab": "diffusion-upscale",
                    "source_result_id": base_res_id,
                    "prompt": "Refine teapot",
                    "size": "64x64",
                    "steps": 8,
                },
            )
            snap_diff = self._wait_for_queue_idle(base)
            self.assertEqual(len(snap_diff["results"]), 3)
            self.assertEqual(snap_diff["results"][0]["mode"], "diffusion")

            ctype_i2i, body_i2i = _build_multipart(
                {"tab": "generate", "prompt": "Img2Img prompt", "size": "32x32", "strength": "0.6"},
                [("init_image", "init.png", gen_png)],
            )
            req_i2i = urllib.request.Request(
                f"{base}/api/queue",
                data=body_i2i,
                headers={"Content-Type": ctype_i2i, "Content-Length": str(len(body_i2i))},
                method="POST",
            )
            with urllib.request.urlopen(req_i2i, timeout=5) as r:
                self.assertEqual(r.status, 202)
            snap_i2i = self._wait_for_queue_idle(base)
            self.assertEqual(len(snap_i2i["results"]), 4)
            self.assertEqual(snap_i2i["results"][0]["prompt"], "Img2Img prompt")
            last_gen_req = recorded_requests[-1][1]
            self.assertIsInstance(last_gen_req, dict)
            self.assertIn("image", last_gen_req)
            self.assertEqual(last_gen_req["strength"], 0.6)
        finally:
            srv.shutdown()
            srv.server_close()
            backend.shutdown()
            backend.server_close()

    def test_remembers_all_parameters_refs_and_loras_across_reload(self) -> None:
        out_png = _make_png_bytes(48, 32, (90, 120, 210, 255))
        ref1_png = _make_png_bytes(16, 16, (255, 0, 0, 255))
        ref2_png = _make_png_bytes(20, 12, (0, 255, 0, 255))
        init_png = _make_png_bytes(24, 24, (0, 0, 255, 255))

        class MockBackendHandler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0") or "0")
                body = self.rfile.read(length) if length > 0 else b""
                n = 1
                if self.path == "/v1/images/generations":
                    req_obj = json.loads(body.decode("utf-8"))
                    n = int(req_obj.get("n", 1) or 1)
                elif self.path != "/v1/images/edits":
                    self.send_response(404)
                    self.end_headers()
                    return
                out_b64 = base64.b64encode(out_png).decode("ascii")
                raw = json.dumps({"data": [{"b64_json": out_b64} for _ in range(n)]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        backend = ThreadingHTTPServer(("127.0.0.1", 0), MockBackendHandler)
        threading.Thread(target=backend.serve_forever, daemon=True).start()
        backend_url = f"http://127.0.0.1:{backend.server_port}"

        handler = self.webui.make_handler(backend_url, "qwen-image-2.1-turbo")
        srv = self.webui.ReusableThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{srv.server_port}"

        try:
            with urllib.request.urlopen(f"{base}/", timeout=5) as r:
                html = r.read().decode("utf-8")
            for marker in (
                "applyLoraSelection",
                "reuseResultSettings",
                "lightboxReuseBtn",
                "initPreviewWrap",
                "openLightbox",
            ):
                self.assertIn(marker, html)

            # 1. Generate batch of 2 with negative prompt, background, guidance, seed, and LoRAs with scale values
            self._http_json(
                f"{base}/api/queue",
                method="POST",
                payload={
                    "tab": "generate",
                    "prompt": "Teapot with LoRAs",
                    "negative_prompt": "blurry, lowres",
                    "model": "qwen-image-2.1",
                    "size": "1344x768",
                    "steps": 24,
                    "guidance_scale": 4.5,
                    "count": 2,
                    "seed": 100,
                    "background": "transparent",
                    "loras": [{"name": "style-a", "scale": 0.65}, {"name": "detail-b", "scale": -0.25}],
                },
            )
            snap_gen = self._wait_for_queue_idle(base)
            self.assertEqual(len(snap_gen["results"]), 2)
            r_batch1 = snap_gen["results"][0]
            r_batch0 = snap_gen["results"][1]
            self.assertEqual(r_batch0["seed"], 100)
            self.assertEqual(r_batch1["seed"], 101)
            for r_item in (r_batch0, r_batch1):
                self.assertEqual(r_item["negative_prompt"], "blurry, lowres")
                self.assertEqual(r_item["model"], "qwen-image-2.1")
                self.assertEqual(r_item["requested_size"], "1344x768")
                self.assertEqual(r_item["size"], "48x32")
                self.assertEqual(r_item["steps"], 24)
                self.assertEqual(r_item["guidance_scale"], 4.5)
                self.assertEqual(r_item["count"], 2)
                self.assertEqual(r_item["background"], "transparent")
                self.assertEqual(
                    r_item["loras"],
                    [{"name": "style-a", "scale": 0.65}, {"name": "detail-b", "scale": -0.25}],
                )

            # 2. Edit with 2 reference images, explicit empty loras [], strength, and size='auto'
            ctype, body = _build_multipart(
                {
                    "tab": "edit",
                    "prompt": "Blend first and second",
                    "negative_prompt": "artifacts",
                    "model": "qwen-image-2.1-turbo",
                    "size": "auto",
                    "steps": "12",
                    "guidance_scale": "2.5",
                    "strength": "0.85",
                    "seed": "777",
                    "background": "opaque",
                    "loras": "[]",
                },
                [
                    ("image[]", "first_ref.png", ref1_png),
                    ("image[]", "second_ref.png", ref2_png),
                ],
            )
            req_edit = urllib.request.Request(
                f"{base}/api/queue",
                data=body,
                headers={"Content-Type": ctype, "Content-Length": str(len(body))},
                method="POST",
            )
            with urllib.request.urlopen(req_edit, timeout=5) as r:
                self.assertEqual(r.status, 202)
            snap_edit = self._wait_for_queue_idle(base)
            edit_res = snap_edit["results"][0]
            self.assertEqual(edit_res["mode"], "edit")
            self.assertEqual(edit_res["requested_size"], "auto")
            self.assertEqual(edit_res["strength"], 0.85)
            self.assertEqual(edit_res["loras"], [])
            self.assertEqual(edit_res["negative_prompt"], "artifacts")
            self.assertEqual(edit_res["background"], "opaque")
            self.assertEqual(len(edit_res["input_files"]), 2)
            self.assertEqual(edit_res["input_files"][0]["kind"], "ref")
            self.assertEqual(edit_res["input_files"][0]["name"], "first_ref.png")
            self.assertEqual(edit_res["input_files"][1]["kind"], "ref")
            self.assertEqual(edit_res["input_files"][1]["name"], "second_ref.png")

            # Verify reference images are served after queue temp cleanup
            with urllib.request.urlopen(f"{base}{edit_res['input_files'][0]['url']}", timeout=5) as r:
                self.assertEqual(r.read(), ref1_png)
            with urllib.request.urlopen(f"{base}{edit_res['input_files'][1]['url']}", timeout=5) as r:
                self.assertEqual(r.read(), ref2_png)

            # 3. Img2Img generate with init_image + LoRA
            ctype_i2i, body_i2i = _build_multipart(
                {
                    "tab": "generate",
                    "prompt": "Stylize init",
                    "size": "512x512",
                    "strength": "0.55",
                    "loras": json.dumps([{"name": "only-one", "scale": 0.9}]),
                },
                [("init_image", "my_init.png", init_png)],
            )
            req_i2i = urllib.request.Request(
                f"{base}/api/queue",
                data=body_i2i,
                headers={"Content-Type": ctype_i2i, "Content-Length": str(len(body_i2i))},
                method="POST",
            )
            with urllib.request.urlopen(req_i2i, timeout=5) as r:
                self.assertEqual(r.status, 202)
            snap_i2i = self._wait_for_queue_idle(base)
            i2i_res = snap_i2i["results"][0]
            self.assertEqual(i2i_res["strength"], 0.55)
            self.assertEqual(i2i_res["loras"], [{"name": "only-one", "scale": 0.9}])
            self.assertEqual(len(i2i_res["input_files"]), 1)
            self.assertEqual(i2i_res["input_files"][0]["kind"], "init")
            self.assertEqual(i2i_res["input_files"][0]["name"], "my_init.png")
            with urllib.request.urlopen(f"{base}{i2i_res['input_files'][0]['url']}", timeout=5) as r:
                self.assertEqual(r.read(), init_png)

            # 4. Reload persistent DB in a fresh module instance and verify all saved params & files remain
            webui2 = _load_webui()
            webui2._load_persistent_state()
            webui2._QUEUE_WORKER_STARTED = True
            h2 = webui2.make_handler(backend_url, "qwen-image-2.1-turbo")
            srv2 = webui2.ReusableThreadingHTTPServer(("127.0.0.1", 0), h2)
            threading.Thread(target=srv2.serve_forever, daemon=True).start()
            base2 = f"http://127.0.0.1:{srv2.server_port}"
            try:
                _, snap2 = self._http_json(f"{base2}/api/queue")
                self.assertEqual(len(snap2["results"]), 4)
                reloaded_edit = next(r for r in snap2["results"] if r["id"] == edit_res["id"])
                self.assertEqual(reloaded_edit["loras"], [])
                self.assertEqual(reloaded_edit["requested_size"], "auto")
                with urllib.request.urlopen(f"{base2}{reloaded_edit['input_files'][0]['url']}", timeout=5) as r:
                    self.assertEqual(r.read(), ref1_png)

                # Delete edit result and confirm its saved input files are removed too
                self._http_json(f"{base2}/api/results/{edit_res['id']}", method="DELETE")
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(f"{base2}{reloaded_edit['input_files'][0]['url']}", timeout=5)
                self.assertEqual(ctx.exception.code, 404)

                # Clear remaining history and verify results directory is clean
                self._http_json(f"{base2}/api/results/clear", method="POST")
                self.assertEqual(os.listdir(webui2._results_files_dir()), [])
            finally:
                srv2.shutdown()
                srv2.server_close()
        finally:
            srv.shutdown()
            srv.server_close()
            backend.shutdown()
            backend.server_close()


if __name__ == "__main__":
    unittest.main()
