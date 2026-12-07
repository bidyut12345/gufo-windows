#!/usr/bin/env python3
"""Unit tests for manual queue start, pause-after-current, history preservation, and byte-range video serving in tools/windows/video-webui.py."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import email.parser
import email.policy
import importlib.util
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request


_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_WEBUI_PATH = os.path.join(_REPO_ROOT, "tools", "windows", "video-webui.py")


def _load_webui():
    spec = importlib.util.spec_from_file_location("video_webui_queue_test_mod", _WEBUI_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class VideoWebuiQueueControlTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.state_path = os.path.join(self.tmpdir.name, "video_webui_state.json")
        self.prev_env = os.environ.get("GUFO_VIDEO_WEBUI_STATE_PATH")
        os.environ["GUFO_VIDEO_WEBUI_STATE_PATH"] = self.state_path
        self.webui = _load_webui()
        self.webui._QUEUE_WORKER_STARTED = False
        self.webui._QUEUE_ACTIVE = False
        self.webui._PAUSE_AFTER_CURRENT = False
        with self.webui._SHARED_QUEUE_LOCK:
            self.webui._SHARED_QUEUE.clear()
            self.webui._SHARED_RESULTS.clear()

    def tearDown(self) -> None:
        if self.prev_env is None:
            os.environ.pop("GUFO_VIDEO_WEBUI_STATE_PATH", None)
        else:
            os.environ["GUFO_VIDEO_WEBUI_STATE_PATH"] = self.prev_env
        self.tmpdir.cleanup()

    def test_manual_start_and_history_preserved(self) -> None:
        mp4_path = os.path.join(self.tmpdir.name, "saved_vid.mp4")
        with open(mp4_path, "wb") as f:
            f.write(b"0123456789ABCDEF")
        state = {
            "queue_seq": 3,
            "results_seq": 2,
            "last_message": "Done",
            "last_error": False,
            "queue": [
                {
                    "id": "q_1",
                    "tab": "gen",
                    "prompt": "Keep user queued job",
                    "size": "1024x576",
                    "seconds": "5",
                    "steps": "20",
                    "step_reuse": False,
                    "status": "running",  # simulates restart while active
                }
            ],
            "results": [
                {
                    "id": "res_1",
                    "prompt": "Existing rendered history video",
                    "preset": "1024x576 / 20 steps",
                    "cached_path": mp4_path,
                    "job": {"id": "job_hist_1", "output_format": "mp4"},
                }
            ],
        }
        with open(self.state_path, "w", encoding="utf-8") as f:
            json.dump(state, f)

        self.webui._load_persistent_state()
        snap = self.webui._public_queue_snapshot()
        self.assertFalse(snap["queue_active"])
        self.assertFalse(snap["pause_after_current"])
        self.assertEqual(len(snap["results"]), 1)
        self.assertEqual(snap["results"][0]["id"], "res_1")
        self.assertEqual(len(snap["queue"]), 1)
        self.assertEqual(snap["queue"][0]["status"], "queued")

        # Mark worker already started so test server doesn't run external jobs yet
        self.webui._QUEUE_WORKER_STARTED = True
        handler_cls = self.webui.make_handler("http://127.0.0.1:19999", "minimax-h3", save_dir=self.tmpdir.name)
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/queue") as resp:
                api_snap = json.loads(resp.read().decode("utf-8"))
            self.assertFalse(api_snap["queue_active"])
            self.assertEqual(len(api_snap["results"]), 1)

            # Byte-range request on /api/results/<id>/content returns 206 Partial Content
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/results/res_1/content",
                headers={"Range": "bytes=2-7"},
            )
            with urllib.request.urlopen(req) as rresp:
                self.assertEqual(rresp.status, 206)
                self.assertEqual(rresp.headers.get("Content-Range"), "bytes 2-7/16")
                self.assertEqual(rresp.read(), b"234567")

            # Toggle pause-after-current & start queue endpoints
            p_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/queue/pause-after-current",
                data=b'{"enabled":true}',
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(p_req) as presp:
                p_snap = json.loads(presp.read().decode("utf-8"))
            self.assertTrue(p_snap["pause_after_current"])

            s_req = urllib.request.Request(f"http://127.0.0.1:{port}/api/queue/start", data=b"", method="POST")
            with urllib.request.urlopen(s_req) as sresp:
                s_snap = json.loads(sresp.read().decode("utf-8"))
            self.assertTrue(s_snap["queue_active"])
            self.assertFalse(s_snap["pause_after_current"])

            stop_req = urllib.request.Request(f"http://127.0.0.1:{port}/api/queue/stop", data=b"", method="POST")
            with urllib.request.urlopen(stop_req) as stresp:
                st_snap = json.loads(stresp.read().decode("utf-8"))
            self.assertFalse(st_snap["queue_active"])
        finally:
            server.shutdown()
            server.server_close()

    def test_pause_after_current_stops_before_second_item(self) -> None:
        started = threading.Event()
        release = threading.Event()
        ran: list[str] = []
        orig_runner = self.webui._run_generation_queue_item

        def fake_runner(item, backend_url, vlm_manager):
            ran.append(item["id"])
            started.set()
            release.wait(timeout=5.0)
            with self.webui._SHARED_QUEUE_LOCK:
                self.webui._SHARED_QUEUE[:] = [
                    q for q in self.webui._SHARED_QUEUE if q["id"] != item["id"]
                ]
                self.webui._QUEUE_LAST_MESSAGE = "Done item 1"
                self.webui._QUEUE_LAST_ERROR = False

        self.webui._run_generation_queue_item = fake_runner
        try:
            with self.webui._SHARED_QUEUE_LOCK:
                self.webui._SHARED_QUEUE.extend([
                    {"id": "q_1", "tab": "gen", "status": "queued", "prompt": "A", "size": "512x512", "seconds": "5", "steps": "20", "step_reuse": False},
                    {"id": "q_2", "tab": "gen", "status": "queued", "prompt": "B", "size": "512x512", "seconds": "5", "steps": "20", "step_reuse": False},
                ])
            self.webui._QUEUE_WORKER_STARTED = True
            t = threading.Thread(
                target=self.webui._queue_worker_loop,
                args=("http://127.0.0.1:19999", None),
                daemon=True,
            )
            t.start()

            self.assertFalse(started.wait(timeout=0.3))
            self.webui._start_queue()
            self.assertTrue(started.wait(timeout=2.0))
            self.webui._toggle_pause_after_current(True)
            release.set()

            import time
            deadline = time.time() + 3.0
            while time.time() < deadline:
                snap = self.webui._public_queue_snapshot()
                if not snap["queue_active"] and len(snap["queue"]) == 1:
                    break
                time.sleep(0.05)

            snap = self.webui._public_queue_snapshot()
            self.assertEqual(ran, ["q_1"])
            self.assertFalse(snap["queue_active"])
            self.assertFalse(snap["pause_after_current"])
            self.assertEqual([q["id"] for q in snap["queue"]], ["q_2"])
            self.assertEqual(snap["queue"][0]["status"], "queued")
            self.assertIn("Queue paused after current video completed", snap["last_message"])
        finally:
            self.webui._run_generation_queue_item = orig_runner


def _write_test_video_distinct_last_frame(out_path: str) -> None:
    """Create a small 5-frame video where frames 0..3 are red and frame 4 (last) is bright green."""
    try:
        import cv2  # type: ignore
        import numpy as np  # type: ignore

        w, h = 64, 64
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_path, fourcc, 5.0, (w, h))
        if writer.isOpened():
            try:
                red = np.full((h, w, 3), (0, 0, 220), dtype=np.uint8)
                green = np.full((h, w, 3), (0, 240, 0), dtype=np.uint8)
                for _ in range(4):
                    writer.write(red)
                writer.write(green)
            finally:
                writer.release()
            if os.path.isfile(out_path) and os.path.getsize(out_path) > 0:
                return
    except Exception:
        pass

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin and os.name == "nt":
        cand = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "WinGet", "Links", "ffmpeg.exe")
        if os.path.isfile(cand):
            ffmpeg_bin = cand
    if not ffmpeg_bin:
        raise unittest.SkipTest("Neither OpenCV VideoWriter nor ffmpeg available to build test MP4")
    cmd = [
        ffmpeg_bin,
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=#dc0000:s=64x64:r=5:d=0.8",
        "-f",
        "lavfi",
        "-i",
        "color=c=#00f000:s=64x64:r=5:d=0.2",
        "-filter_complex",
        "[0:v][1:v]concat=n=2:v=1:a=0[v]",
        "-map",
        "[v]",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        out_path,
    ]
    subprocess.run(cmd, check=True, timeout=30)


def _decode_png_center_bgr(png_bytes: bytes) -> tuple[int, int, int]:
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    arr = np.frombuffer(png_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    assert img is not None, "Failed to decode PNG bytes"
    h, w, _ = img.shape
    b, g, r = img[h // 2, w // 2]
    return int(b), int(g), int(r)


class VideoWebuiRegenerateAndLastFrameTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.state_path = os.path.join(self.tmpdir.name, "video_webui_state.json")
        self.prev_env = os.environ.get("GUFO_VIDEO_WEBUI_STATE_PATH")
        os.environ["GUFO_VIDEO_WEBUI_STATE_PATH"] = self.state_path
        self.webui = _load_webui()
        self.webui._QUEUE_WORKER_STARTED = True
        self.webui._QUEUE_ACTIVE = False
        self.webui._PAUSE_AFTER_CURRENT = False
        with self.webui._SHARED_QUEUE_LOCK:
            self.webui._QUEUE_SEQ = 1
            self.webui._RESULTS_SEQ = 1
            self.webui._SHARED_QUEUE.clear()
            self.webui._SHARED_RESULTS.clear()

    def tearDown(self) -> None:
        self.webui._stop_queue()
        if self.prev_env is None:
            os.environ.pop("GUFO_VIDEO_WEBUI_STATE_PATH", None)
        else:
            os.environ["GUFO_VIDEO_WEBUI_STATE_PATH"] = self.prev_env
        self.tmpdir.cleanup()

    def test_extract_last_frame_upload_and_result_endpoints(self) -> None:
        mp4_path = os.path.join(self.tmpdir.name, "clip.mp4")
        _write_test_video_distinct_last_frame(mp4_path)
        with open(mp4_path, "rb") as f:
            mp4_bytes = f.read()

        with self.webui._SHARED_QUEUE_LOCK:
            self.webui._SHARED_RESULTS.append({
                "id": "res_1",
                "prompt": "Generated clip",
                "preset": "1024x576 / 20 steps",
                "cached_path": mp4_path,
                "job": {"id": "job_1", "output_format": "mp4", "size": "1024x576", "seconds": "5"},
            })
            self.webui._save_persistent_state_locked()

        handler_cls = self.webui.make_handler("http://127.0.0.1:19999", "minimax-h3", save_dir=self.tmpdir.name)
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            # 1) HTML contains new controls
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as r:
                html = r.read().decode("utf-8")
            for needle in (
                "useLastGenFrameBtn",
                "uploadVideoLastFrameBtn",
                "firstFrameVideoUpload",
                "chainPrevLastFrame",
                "regenExtraOptions",
                "editQUseResLastFrame",
                "openRegenerateDialog",
            ):
                self.assertIn(needle, html)

            # 2) GET /api/results/last/last-frame and /api/results/res_1/last-frame
            for url in (
                f"http://127.0.0.1:{port}/api/results/last/last-frame",
                f"http://127.0.0.1:{port}/api/results/res_1/last-frame",
            ):
                with urllib.request.urlopen(url) as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertEqual(resp.headers.get("Content-Type"), "image/png")
                    self.assertEqual(resp.headers.get("X-Source-Result-Id"), "res_1")
                    png_bytes = resp.read()
                b, g, r = _decode_png_center_bgr(png_bytes)
                self.assertGreater(g, 180, f"Expected green last frame, got BGR=({b},{g},{r})")
                self.assertLess(r, 60)
                self.assertLess(b, 60)

            # 3) POST /api/extract-last-frame via multipart upload
            boundary = "----GufoTestBoundary777"
            body = (
                f"--{boundary}\r\n"
                'Content-Disposition: form-data; name="video"; filename="sample.mp4"\r\n'
                "Content-Type: video/mp4\r\n\r\n"
            ).encode("utf-8") + mp4_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/extract-last-frame",
                data=body,
                headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
                method="POST",
            )
            with urllib.request.urlopen(req) as resp:
                self.assertEqual(resp.status, 200)
                self.assertEqual(resp.headers.get("Content-Type"), "image/png")
                up_png = resp.read()
            b, g, r = _decode_png_center_bgr(up_png)
            self.assertGreater(g, 180)
            self.assertLess(r, 60)

            # 4) Missing result -> 404, empty extract -> 400
            with self.assertRaises(urllib.error.HTTPError) as ctx404:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/api/results/does_not_exist/last-frame")
            self.assertEqual(ctx404.exception.code, 404)

            bad_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/extract-last-frame",
                data=b"",
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx400:
                urllib.request.urlopen(bad_req)
            self.assertEqual(ctx400.exception.code, 400)
        finally:
            server.shutdown()
            server.server_close()

    def test_regenerate_preserves_history_params_and_clones_inputs(self) -> None:
        mp4_path = os.path.join(self.tmpdir.name, "hist.mp4")
        _write_test_video_distinct_last_frame(mp4_path)

        res_files_dir = os.path.join(self.webui._results_files_dir(), "res_1")
        os.makedirs(res_files_dir, exist_ok=True)
        ref_path = os.path.join(res_files_dir, "0_char1.png")
        with open(ref_path, "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\nFAKE_REF_IMAGE")

        with self.webui._SHARED_QUEUE_LOCK:
            self.webui._RESULTS_SEQ = 2
            self.webui._SHARED_RESULTS.append({
                "id": "res_1",
                "prompt": "Two people talking in living room",
                "preset": "1024x576 / 25 steps",
                "cached_path": mp4_path,
                "files": [["reference_0", "char1.png", ref_path]],
                "params": {
                    "prompt": "Two people talking in living room",
                    "negative_prompt": "blurry",
                    "model": "minimax-h3",
                    "size": "1024x576",
                    "seconds": "10",
                    "steps": "25",
                    "step_reuse": False,
                    "seed": 42,
                    "cfg_scale": 4.5,
                    "active_blocks": 50,
                    "match_aspect": False,
                    "vae_fp32": True,
                    "ref_token_upscale": True,
                    "disable_teacache": True,
                    "dense_attention": False,
                    "hf_detail_boost": 0.4,
                    "face_refine": True,
                    "face_refine_denoise": 0.35,
                    "face_refine_steps": 8,
                    "face_refine_size": 512,
                },
                "job": {
                    "id": "job_hist_1",
                    "output_format": "mp4",
                    "size": "1024x576",
                    "seconds": "10",
                    "steps": "25",
                    "seed": 42,
                    "cfg_scale": 4.5,
                    "model": "minimax-h3",
                },
            })
            self.webui._save_persistent_state_locked()

        handler_cls = self.webui.make_handler("http://127.0.0.1:19999", "minimax-h3", save_dir=self.tmpdir.name)
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            # Snapshot hides raw local path in 'files' and exposes sanitized 'attached_files'
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/queue") as r:
                snap = json.loads(r.read().decode("utf-8"))
            self.assertNotIn("files", snap["results"][0])
            self.assertEqual(snap["results"][0]["attached_files"], [{"field": "reference_0", "name": "char1.png"}])

            regen_payload = {
                "prompt": "Two people smiling in close-up",
                "negative_prompt": "blurry, deformed",
                "size": "1024x576",
                "steps": 30,
                "seconds": "12",
                "seed": "99",
                "cfg_scale": 5.0,
                "active_blocks": 50,
                "model": "minimax-h3",
                "step_reuse": False,
                "match_aspect": False,
                "vae_fp32": True,
                "ref_token_upscale": True,
                "disable_teacache": True,
                "dense_attention": True,
                "hf_detail_boost": 0.75,
                "face_refine": True,
                "face_refine_denoise": 0.4,
                "face_refine_steps": 10,
                "face_refine_size": 256,
                "keep_files": True,
                "use_last_frame": True,
            }
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/results/res_1/regenerate",
                data=json.dumps(regen_payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req) as resp:
                self.assertEqual(resp.status, 200)
                out = json.loads(resp.read().decode("utf-8"))

            # Old result remains untouched in history
            self.assertEqual(len(out["results"]), 1)
            self.assertEqual(out["results"][0]["id"], "res_1")
            self.assertEqual(out["results"][0]["prompt"], "Two people talking in living room")
            # Queue did NOT auto-start
            self.assertFalse(out["queue_active"])
            # New queue item received all edited parameters
            self.assertEqual(len(out["queue"]), 1)
            q = out["queue"][0]
            self.assertEqual(q["prompt"], "Two people smiling in close-up")
            self.assertEqual(q["seed"], 99)
            self.assertEqual(q["cfg_scale"], 5.0)
            self.assertTrue(q["vae_fp32"])
            self.assertTrue(q["dense_attention"])
            self.assertAlmostEqual(q["hf_detail_boost"], 0.75, places=3)
            self.assertTrue(q["face_refine"])
            self.assertAlmostEqual(q["face_refine_denoise"], 0.4, places=3)
            self.assertEqual(q["face_refine_steps"], 10)
            self.assertEqual(q["face_refine_size"], 256)

            with self.webui._SHARED_QUEUE_LOCK:
                raw_q = self.webui._SHARED_QUEUE[0]
            fields_attached = {f[0]: f for f in raw_q["files"]}
            self.assertIn("reference_0", fields_attached)
            self.assertIn("first_frame", fields_attached)
            with open(fields_attached["reference_0"][2], "rb") as rf:
                self.assertEqual(rf.read(), b"\x89PNG\r\n\x1a\nFAKE_REF_IMAGE")
            with open(fields_attached["first_frame"][2], "rb") as ff:
                b, g, r = _decode_png_center_bgr(ff.read())
            self.assertGreater(g, 180)
            self.assertLess(r, 60)
        finally:
            server.shutdown()
            server.server_close()

    def test_queued_last_frame_chaining_end_to_end(self) -> None:
        mp4_path = os.path.join(self.tmpdir.name, "backend_shot1.mp4")
        _write_test_video_distinct_last_frame(mp4_path)
        with open(mp4_path, "rb") as f:
            mp4_bytes = f.read()

        recorded_submissions: list[dict] = []

        class MockVideoBackend(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/ready":
                    self.send_response(200)
                    self.end_headers()
                    return
                if self.path.startswith("/v1/videos/") and self.path.endswith("/content"):
                    self.send_response(200)
                    self.send_header("Content-Type", "video/mp4")
                    self.send_header("Content-Length", str(len(mp4_bytes)))
                    self.end_headers()
                    self.wfile.write(mp4_bytes)
                    return
                if self.path.startswith("/v1/videos/"):
                    jid = self.path[len("/v1/videos/"):]
                    payload = json.dumps({
                        "id": jid,
                        "status": "completed",
                        "progress": 100,
                        "output_format": "mp4",
                        "size": "1024x576",
                        "seconds": "5",
                    }).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:
                if self.path != "/v1/videos":
                    self.send_response(404)
                    self.end_headers()
                    return
                length = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(length) if length > 0 else b""
                ctype = self.headers.get("Content-Type", "")
                idx = len(recorded_submissions) + 1
                sub_info: dict = {"content_type": ctype, "fields": {}, "files": {}}
                if "multipart/form-data" in ctype.lower():
                    raw_msg = f"Content-Type: {ctype}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1") + raw
                    msg = email.parser.BytesParser(policy=email.policy.default).parsebytes(raw_msg)
                    for part in msg.iter_parts():
                        name = part.get_param("name", header="content-disposition") or ""
                        fn = part.get_filename("")
                        payload = part.get_payload(decode=True) or b""
                        if fn:
                            sub_info["files"][name] = (fn, bytes(payload))
                        else:
                            sub_info["fields"][name] = bytes(payload).decode("utf-8", errors="replace")
                else:
                    sub_info["json"] = json.loads(raw.decode("utf-8"))
                recorded_submissions.append(sub_info)

                out = json.dumps({"id": f"job_mock_{idx}", "status": "queued"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        backend = ThreadingHTTPServer(("127.0.0.1", 0), MockVideoBackend)
        bport = backend.server_address[1]
        bt = threading.Thread(target=backend.serve_forever, daemon=True)
        bt.start()

        backend_url = f"http://127.0.0.1:{bport}"
        handler_cls = self.webui.make_handler(backend_url, "minimax-h3", save_dir=self.tmpdir.name)
        ui_srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        uport = ui_srv.server_address[1]
        ut = threading.Thread(target=ui_srv.serve_forever, daemon=True)
        ut.start()

        # Start queue worker loop against mock backend
        worker = threading.Thread(
            target=self.webui._queue_worker_loop,
            args=(backend_url, None),
            daemon=True,
        )
        worker.start()

        try:
            job1 = {
                "tab": "gen",
                "model": "minimax-h3",
                "prompt": "Shot 1 wide angle",
                "size": "1024x576",
                "seconds": 5,
                "steps": 20,
                "step_reuse": False,
                "gufo": {"preset": "exact", "steps": 20, "vae_fp32": True},
            }
            job2 = {
                "tab": "gen",
                "model": "minimax-h3",
                "prompt": "Shot 2 seamless continuation",
                "size": "1024x576",
                "seconds": 5,
                "steps": 20,
                "step_reuse": False,
                "chain_last_frame": True,
                "gufo": {"preset": "exact", "steps": 20, "vae_fp32": True},
            }
            for payload in (job1, job2):
                req = urllib.request.Request(
                    f"http://127.0.0.1:{uport}/api/queue",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req) as resp:
                    self.assertEqual(resp.status, 200)

            snap = self.webui._public_queue_snapshot()
            self.assertEqual(len(snap["queue"]), 2)
            self.assertTrue(snap["queue"][1]["chain_last_frame"])
            self.assertEqual(snap["queue"][1]["chain_after_queue_id"], snap["queue"][0]["id"])

            # Start queue and wait for both jobs to finish
            sreq = urllib.request.Request(f"http://127.0.0.1:{uport}/api/queue/start", data=b"", method="POST")
            urllib.request.urlopen(sreq).close()

            deadline = time.time() + 15.0
            while time.time() < deadline:
                cur = self.webui._public_queue_snapshot()
                if len(cur["results"]) == 2 and len(cur["queue"]) == 0:
                    break
                time.sleep(0.1)

            final_snap = self.webui._public_queue_snapshot()
            self.assertEqual(len(final_snap["queue"]), 0, f"Queue did not drain: {final_snap}")
            self.assertEqual(len(final_snap["results"]), 2)
            self.assertEqual(len(recorded_submissions), 2)

            # Shot 1 stayed JSON; Shot 2 converted to multipart with first_frame from Shot 1's last frame
            self.assertIn("json", recorded_submissions[0])
            self.assertIn("first_frame", recorded_submissions[1]["files"])
            ff_name, ff_bytes = recorded_submissions[1]["files"]["first_frame"]
            self.assertTrue(ff_name.endswith(".png"))
            b, g, r = _decode_png_center_bgr(ff_bytes)
            self.assertGreater(g, 180, f"Chained first_frame should be green last frame, got BGR=({b},{g},{r})")
            self.assertLess(r, 60)

            # Result 2 saved the chained first_frame in its attached_files & preserved prompt params for regenerate
            res2 = final_snap["results"][1]
            self.assertEqual(res2["params"]["prompt"], "Shot 2 seamless continuation")
            self.assertTrue(any(f["field"] == "first_frame" for f in res2["attached_files"]))
        finally:
            self.webui._stop_queue()
            ui_srv.shutdown()
            ui_srv.server_close()
            backend.shutdown()
            backend.server_close()

    def test_face_refine_defaults_and_track_faces_sparse_feats(self):
        pub = self.webui._public_queue_item({
            "id": "job_def",
            "name": "default-check",
            "tab": "gen",
            "model": "minimax-h3",
            "prompt": "Portrait test",
            "size": "1024x576",
            "seconds": "5",
            "steps": 50,
            "step_reuse": False,
            "status": "queued",
            "gufo_opts": {"preset": "exact", "steps": 50},
        })
        self.assertFalse(pub["face_refine"])
        self.assertEqual(pub["face_refine_steps"], 6)
        self.assertAlmostEqual(pub["face_refine_denoise"], 0.45, places=3)
        self.assertAlmostEqual(pub["hf_detail_boost"], 0.18, places=3)
        self.assertEqual(pub["face_refine_size"], 384)

        ok, err, norm = self.webui._normalize_gen_params(
            {"prompt": "Portrait test", "face_refine": True, "hf_detail_boost": 0.0},
            {},
            {},
        )
        self.assertTrue(ok, err)
        self.assertTrue(norm["gufo"]["face_refine"])
        self.assertEqual(norm["gufo"]["face_refine_steps"], 6)
        self.assertAlmostEqual(norm["gufo"]["face_refine_denoise"], 0.45, places=3)
        self.assertAlmostEqual(norm["gufo"]["hf_detail_boost"], 0.0, places=3)
        self.assertEqual(norm["gufo"]["face_refine_size"], 384)

        spec = importlib.util.spec_from_file_location("track_faces", os.path.join(_REPO_ROOT, "tools", "vision", "track_faces.py"))
        track_faces = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(track_faces)
        import numpy as np

        feat_a = track_faces._l2_normalize(np.array([1.0, 0.0, 0.0], dtype=np.float32))
        tr = {
            "dets": {
                0: {"cx": 100.0, "cy": 100.0, "w": 60.0, "h": 60.0, "size": 60.0, "feat": feat_a, "score": 0.9},
                2: {"cx": 104.0, "cy": 102.0, "w": 60.0, "h": 60.0, "size": 60.0, "feat": None, "score": 0.9},
                4: {"cx": 108.0, "cy": 104.0, "w": 60.0, "h": 60.0, "size": 60.0, "feat": None, "score": 0.9},
            },
            "mean_feat": feat_a,
        }
        assigned = track_faces._assign_references([tr], [[feat_a]])
        self.assertEqual(len(assigned), 1)
        self.assertEqual(assigned[0][1], 0)
        start_f, end_f, boxes = track_faces._smooth_track_boxes(tr, 640, 480)
        self.assertEqual((start_f, end_f), (0, 4))
        self.assertEqual(len(boxes), 5)

        # Fragment merging & false-positive/duplicate track capping in _merge_and_cap_assigned_tracks
        feat_b = track_faces._l2_normalize(np.array([0.0, 1.0, 0.0], dtype=np.float32))
        def _mk_tr(frames_list, cx, cy, size, score=0.75, feat=feat_a):
            return {
                "dets": {
                    f: {"cx": float(cx), "cy": float(cy), "w": float(size), "h": float(size),
                        "size": float(size), "feat": feat, "score": float(score)}
                    for f in frames_list
                },
                "mean_feat": feat,
            }
        # Two fragments of person A separated by 10 frames + 1 tiny low-score fragment + 1 concurrent person B
        frag_a1 = _mk_tr(list(range(0, 60, 2)), 200, 150, 64, score=0.80, feat=feat_a)
        frag_a2 = _mk_tr(list(range(70, 242, 2)), 205, 152, 64, score=0.78, feat=feat_a)
        noise_a = _mk_tr([10, 12, 14, 16], 450, 320, 40, score=0.14, feat=feat_a)
        overlap_dup_a = _mk_tr(list(range(80, 200, 2)), 206, 153, 64, score=0.50, feat=feat_a)
        person_b = _mk_tr(list(range(0, 240, 2)), 700, 160, 68, score=0.82, feat=feat_b)

        raw_assigned = [
            (frag_a1, 0, 0.65),
            (frag_a2, 0, 0.62),
            (noise_a, 0, 0.14),
            (overlap_dup_a, 0, 0.45),
            (person_b, 1, 0.70),
        ]
        capped = track_faces._merge_and_cap_assigned_tracks(raw_assigned, expected_refs=2, frame_count=243)
        self.assertEqual(len(capped), 2)
        refs_kept = sorted(r for _, r, _ in capped)
        self.assertEqual(refs_kept, [0, 1])
        merged_a = [t for t, r, _ in capped if r == 0][0]
        self.assertIn(0, merged_a["dets"])
        self.assertIn(240, merged_a["dets"])


class VideoWebuiQueueFilesAndEditDialogTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.state_path = os.path.join(self.tmpdir.name, "video_webui_state.json")
        self.prev_env = os.environ.get("GUFO_VIDEO_WEBUI_STATE_PATH")
        os.environ["GUFO_VIDEO_WEBUI_STATE_PATH"] = self.state_path
        self.webui = _load_webui()
        self.webui._QUEUE_WORKER_STARTED = True
        self.webui._QUEUE_ACTIVE = False
        self.webui._PAUSE_AFTER_CURRENT = False
        with self.webui._SHARED_QUEUE_LOCK:
            self.webui._QUEUE_SEQ = 1
            self.webui._RESULTS_SEQ = 1
            self.webui._SHARED_QUEUE.clear()
            self.webui._SHARED_RESULTS.clear()

    def tearDown(self) -> None:
        self.webui._stop_queue()
        if self.prev_env is None:
            os.environ.pop("GUFO_VIDEO_WEBUI_STATE_PATH", None)
        else:
            os.environ["GUFO_VIDEO_WEBUI_STATE_PATH"] = self.prev_env
        self.tmpdir.cleanup()

    def _encode_multipart(self, fields: dict[str, str], files: list[tuple[str, str, bytes]]) -> tuple[str, bytes]:
        boundary = "----GufoTestBoundary7890"
        chunks: list[bytes] = []
        for k, v in fields.items():
            chunks.append(
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode("utf-8")
            )
        for field, filename, data in files:
            chunks.append(
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"{field}\"; filename=\"{filename}\"\r\n"
                f"Content-Type: image/png\r\n\r\n".encode("utf-8") + data + b"\r\n"
            )
        chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
        return f"multipart/form-data; boundary={boundary}", b"".join(chunks)

    def test_queue_stores_serves_and_edits_reference_first_last_images_and_options(self) -> None:
        handler_cls = self.webui.make_handler("http://127.0.0.1:19999", "minimax-h3", save_dir=self.tmpdir.name)
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            # 1. Queue a job with first_frame, last_frame, reference_0, reference_1, and full Create Video options
            ff_bytes = b"\x89PNG_FIRST_FRAME"
            lf_bytes = b"\x89PNG_LAST_FRAME"
            ref0_bytes = b"\x89PNG_REF_ZERO"
            ref1_bytes = b"\x89PNG_REF_ONE"
            ref2_bytes = b"\x89PNG_REF_TWO"
            ctype, body = self._encode_multipart(
                {
                    "tab": "gen",
                    "model": "minimax-h3",
                    "prompt": "Initial prompt",
                    "size": "1024x576",
                    "seconds": "5",
                    "steps": "25",
                    "post_upscale_target": "1080p",
                    "post_upscale_mode": "seedvr2-3b",
                    "loras": json.dumps([{"name": "style.safetensors", "scale": 0.75}]),
                    "gufo": json.dumps({"preset": "exact", "steps": 25, "seed": 77}),
                },
                [
                    ("first_frame", "ff.png", ff_bytes),
                    ("last_frame", "lf.png", lf_bytes),
                    ("reference_0", "alice.png", ref0_bytes),
                    ("reference_1", "bob.png", ref1_bytes),
                ],
            )
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/queue",
                data=body,
                headers={"Content-Type": ctype},
                method="POST",
            )
            with urllib.request.urlopen(req) as resp:
                snap = json.loads(resp.read().decode("utf-8"))

            q_item = snap["queue"][0]
            self.assertEqual(q_item["post_upscale_target"], "1080p")
            self.assertEqual(q_item["post_upscale_mode"], "seedvr2-3b")
            self.assertEqual(q_item["loras"], [{"name": "style.safetensors", "scale": 0.75}])
            attached = q_item["attached_files"]
            self.assertEqual(
                [(a["field"], a["name"]) for a in attached],
                [
                    ("first_frame", "ff.png"),
                    ("last_frame", "lf.png"),
                    ("reference_0", "alice.png"),
                    ("reference_1", "bob.png"),
                ],
            )

            # Verify stored queue files are served via GET /api/queue/<id>/files/<idx>
            for entry, expected in zip(attached, [ff_bytes, lf_bytes, ref0_bytes, ref1_bytes]):
                with urllib.request.urlopen(f"http://127.0.0.1:{port}{entry['url']}") as fresp:
                    self.assertEqual(fresp.status, 200)
                    self.assertEqual(fresp.read(), expected)

            # 2. Edit queued item: remove last_frame, drop reference_0, reorder reference_1 -> reference_0,
            #    add a new reference_0 -> reference_1, and update Create Video options
            edit_payload = {
                "prompt": "Edited prompt",
                "steps": 30,
                "post_upscale_target": "1440p",
                "post_upscale_mode": "quality",
                "loras": [{"name": "style.safetensors", "scale": 1.2}],
                "remove_last_frame": True,
                "reference_order": ["existing:reference_1", "new:0"],
            }
            u_ctype, u_body = self._encode_multipart(
                {"payload": json.dumps(edit_payload)},
                [("reference_0", "carol.png", ref2_bytes)],
            )
            u_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/queue/{q_item['id']}/update",
                data=u_body,
                headers={"Content-Type": u_ctype},
                method="POST",
            )
            with urllib.request.urlopen(u_req) as uresp:
                u_snap = json.loads(uresp.read().decode("utf-8"))

            edited = u_snap["queue"][0]
            self.assertEqual(edited["prompt"], "Edited prompt")
            self.assertEqual(edited["steps"], "30")
            self.assertEqual(edited["post_upscale_target"], "1440p")
            self.assertEqual(edited["post_upscale_mode"], "quality")
            self.assertEqual(edited["loras"], [{"name": "style.safetensors", "scale": 1.2}])
            self.assertEqual(
                [(a["field"], a["name"]) for a in edited["attached_files"]],
                [
                    ("first_frame", "ff.png"),
                    ("reference_0", "bob.png"),
                    ("reference_1", "carol.png"),
                ],
            )
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{edited['attached_files'][1]['url']}") as r0:
                self.assertEqual(r0.read(), ref1_bytes)
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{edited['attached_files'][2]['url']}") as r1:
                self.assertEqual(r1.read(), ref2_bytes)

            # 3. Active (running) item cannot be updated via API
            with self.webui._SHARED_QUEUE_LOCK:
                self.webui._SHARED_QUEUE[0]["status"] = "running"
            bad_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/queue/{q_item['id']}/update",
                data=json.dumps({"prompt": "Should fail"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(bad_req)
            self.assertEqual(ctx.exception.code, 400)

            # 4. Verify HTML dialog includes all Create Video controls and active read-only behavior
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as hresp:
                html = hresp.read().decode("utf-8")
            for required_id in (
                "editQFirstFrame",
                "editQChainPrevLastFrame",
                "editQLastFrame",
                "editQRefPicker",
                "editQAddRefBtn",
                "editQClearRefBtn",
                "editQRefList",
                "editQLoraSection",
                "editQPostUpscaleTarget",
                "editQPostUpscaleMode",
            ):
                self.assertIn(f'id="{required_id}"', html)
            self.assertIn("setEditModalReadOnly(readOnly)", html)
            self.assertIn("Active Job (Read-Only)", html)
        finally:
            server.shutdown()
            server.server_close()

    def test_completed_result_exposes_all_params_and_serves_frame_and_ref_files(self) -> None:
        mp4_path = os.path.join(self.tmpdir.name, "out.mp4")
        _write_test_video_distinct_last_frame(mp4_path)
        with open(mp4_path, "rb") as f:
            mp4_bytes = f.read()

        ff_bytes = b"\x89PNG\r\n\x1a\nFIRST_FRAME_DATA"
        lf_bytes = b"\x89PNG\r\n\x1a\nLAST_FRAME_DATA"
        ref0_bytes = b"\x89PNG\r\n\x1a\nREF_ZERO_DATA"
        ref1_bytes = b"\x89PNG\r\n\x1a\nREF_ONE_DATA"

        class MockBackend(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/ready":
                    self.send_response(200)
                    self.end_headers()
                    return
                if self.path.startswith("/v1/videos/") and self.path.endswith("/content"):
                    self.send_response(200)
                    self.send_header("Content-Type", "video/mp4")
                    self.send_header("Content-Length", str(len(mp4_bytes)))
                    self.end_headers()
                    self.wfile.write(mp4_bytes)
                    return
                if self.path.startswith("/v1/videos/"):
                    jid = self.path[len("/v1/videos/"):]
                    payload = json.dumps({
                        "id": jid,
                        "status": "completed",
                        "progress": 100,
                        "output_format": "mp4",
                        "size": "1024x576",
                        "seconds": "5",
                    }).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:
                if self.path != "/v1/videos":
                    self.send_response(404)
                    self.end_headers()
                    return
                length = int(self.headers.get("Content-Length", "0") or "0")
                if length > 0:
                    self.rfile.read(length)
                out = json.dumps({"id": "job_detail_1", "status": "queued"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        backend = ThreadingHTTPServer(("127.0.0.1", 0), MockBackend)
        bport = backend.server_address[1]
        bt = threading.Thread(target=backend.serve_forever, daemon=True)
        bt.start()

        backend_url = f"http://127.0.0.1:{bport}"
        handler_cls = self.webui.make_handler(backend_url, "minimax-h3", save_dir=self.tmpdir.name)
        ui_srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        uport = ui_srv.server_address[1]
        ut = threading.Thread(target=ui_srv.serve_forever, daemon=True)
        ut.start()

        worker = threading.Thread(
            target=self.webui._queue_worker_loop,
            args=(backend_url, None),
            daemon=True,
        )
        worker.start()

        try:
            gufo_opts = {
                "preset": "exact",
                "steps": 30,
                "lock_resolution": False,
                "step_reuse": True,
                "vae_fp32": True,
                "ref_token_upscale": False,
                "disable_teacache": True,
                "dense_attention": True,
                "hf_detail_boost": 0.42,
                "face_refine": True,
                "face_refine_size": 512,
                "face_refine_denoise": 0.35,
                "face_refine_steps": 10,
                "cfg_scale": 3.5,
                "active_blocks": 40,
                "seed": 777,
                "decode_audio": False,
                "custom_debug_flag": "yes",
            }
            ctype, body = self._encode_multipart(
                {
                    "tab": "swap",
                    "model": "minimax-h3",
                    "prompt": "Swap prompt",
                    "negative_prompt": "custom neg",
                    "size": "1024x576",
                    "seconds": "5",
                    "steps": "30",
                    "step_reuse": "1",
                    "loras": json.dumps([{"name": "h3_character_swap_v1.5.safetensors", "scale": 0.9}]),
                    "gufo": json.dumps(gufo_opts),
                },
                [
                    ("first_frame", "ff.png", ff_bytes),
                    ("last_frame", "lf.png", lf_bytes),
                    ("reference_video_0", "src.mp4", mp4_bytes),
                    ("reference_0", "alice.png", ref0_bytes),
                    ("reference_1", "bob.png", ref1_bytes),
                ],
            )
            req = urllib.request.Request(
                f"http://127.0.0.1:{uport}/api/queue",
                data=body,
                headers={"Content-Type": ctype},
                method="POST",
            )
            with urllib.request.urlopen(req) as resp:
                self.assertEqual(resp.status, 200)

            sreq = urllib.request.Request(f"http://127.0.0.1:{uport}/api/queue/start", data=b"", method="POST")
            urllib.request.urlopen(sreq).close()

            deadline = time.time() + 15.0
            snap = {}
            while time.time() < deadline:
                with urllib.request.urlopen(f"http://127.0.0.1:{uport}/api/queue") as r:
                    snap = json.loads(r.read().decode("utf-8"))
                if len(snap.get("results") or []) == 1 and len(snap.get("queue") or []) == 0:
                    break
                time.sleep(0.1)

            self.assertEqual(len(snap.get("results") or []), 1, f"Job did not complete: {snap}")
            res = snap["results"][0]
            res_id = res["id"]
            params = res["params"]

            self.assertEqual(params["tab"], "swap")
            self.assertEqual(params["negative_prompt"], "custom neg")
            self.assertEqual(params["seed"], 777)
            self.assertEqual(params["cfg_scale"], 3.5)
            self.assertEqual(params["active_blocks"], 40)
            self.assertTrue(params["step_reuse"])
            self.assertTrue(params["match_aspect"])
            self.assertTrue(params["vae_fp32"])
            self.assertFalse(params["ref_token_upscale"])
            self.assertTrue(params["disable_teacache"])
            self.assertTrue(params["dense_attention"])
            self.assertAlmostEqual(params["hf_detail_boost"], 0.42, places=3)
            self.assertTrue(params["face_refine"])
            self.assertEqual(params["face_refine_size"], 512)
            self.assertAlmostEqual(params["face_refine_denoise"], 0.35, places=3)
            self.assertEqual(params["face_refine_steps"], 10)
            self.assertFalse(params["decode_audio"])
            self.assertEqual(params["loras"], [{"name": "h3_character_swap_v1.5.safetensors", "scale": 0.9}])
            self.assertEqual(params["extra_gufo"], {"custom_debug_flag": "yes"})

            # Verify all frames, reference images, and reference video are served
            for field, expected in (
                ("first_frame", ff_bytes),
                ("last_frame", lf_bytes),
                ("reference_0", ref0_bytes),
                ("reference_1", ref1_bytes),
            ):
                with urllib.request.urlopen(f"http://127.0.0.1:{uport}/api/results/{res_id}/files/{field}") as fr:
                    self.assertEqual(fr.status, 200)
                    self.assertEqual(fr.headers.get("Content-Type"), "image/png")
                    self.assertEqual(fr.read(), expected)

            # Video file supports byte-range requests as well
            vreq = urllib.request.Request(
                f"http://127.0.0.1:{uport}/api/results/{res_id}/files/reference_video_0",
                headers={"Range": "bytes=0-15"},
            )
            with urllib.request.urlopen(vreq) as vr:
                self.assertEqual(vr.status, 206)
                self.assertEqual(vr.headers.get("Content-Type"), "video/mp4")
                self.assertEqual(vr.read(), mp4_bytes[:16])

            # Index lookup also works; missing file returns 404
            with urllib.request.urlopen(f"http://127.0.0.1:{uport}/api/results/{res_id}/files/0") as ir:
                self.assertEqual(ir.status, 200)
                self.assertEqual(ir.read(), ff_bytes)
            with self.assertRaises(urllib.error.HTTPError) as ctx404:
                urllib.request.urlopen(f"http://127.0.0.1:{uport}/api/results/{res_id}/files/missing_field")
            self.assertEqual(ctx404.exception.code, 404)

            # Verify HTML includes detail media container and default-filtering helpers
            with urllib.request.urlopen(f"http://127.0.0.1:{uport}/") as hr:
                html = hr.read().decode("utf-8")
            for needle in (
                'id="detailInputsWrap"',
                'id="detailInputsGrid"',
                "DEFAULT_NEGATIVE_PROMPT",
                "formatResultFileRole",
                'detailsBtn.textContent = "Details"',
                'id="tabFaceRefine"',
                'id="faceRefineSection"',
                'id="faceRefineDialogModal"',
                'frBtn.textContent = "Face Refine"',
                "TeaCache On",
                'id="teaCache"',
                'id="editQTeaCache"',
            ):
                self.assertIn(needle, html)
        finally:
            self.webui._stop_queue()
            ui_srv.shutdown()
            ui_srv.server_close()
            backend.shutdown()
            backend.server_close()

    def test_latents_cached_and_face_refine_from_result_and_normal_video(self) -> None:
        mp4_path = os.path.join(self.tmpdir.name, "fr_src.mp4")
        _write_test_video_distinct_last_frame(mp4_path)
        with open(mp4_path, "rb") as f:
            mp4_bytes = f.read()
        ref_bytes = b"\x89PNG\r\n\x1a\nFAKE_REF_FACE"

        recorded_calls: list[tuple[str, bytes]] = []
        expire_backend_latents = {"flag": False}

        class MockFaceRefineBackend(BaseHTTPRequestHandler):
            job_seq = 0

            def log_message(self, format: str, *args) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/ready":
                    self.send_response(200)
                    self.end_headers()
                    return
                if self.path.startswith("/v1/videos/") and "/latents/" in self.path:
                    fname = self.path.rsplit("/latents/", 1)[1]
                    payload_map = {
                        "manifest.json": b'{"schema":"gufo.minimax-h3-final-latents.v1","geometry":{"width":512,"height":512,"frames":22,"output_width":512,"output_height":512}}',
                        "video_final.f32": b"MOCK_VIDEO_LATENT",
                        "audio_final.f32": b"MOCK_AUDIO_LATENT",
                    }
                    if fname in payload_map and not expire_backend_latents["flag"]:
                        data = payload_map[fname]
                        self.send_response(200)
                        self.send_header("Content-Type", "application/octet-stream")
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
                        return
                    self.send_response(404)
                    self.end_headers()
                    return
                if self.path.startswith("/v1/videos/") and self.path.endswith("/content"):
                    self.send_response(200)
                    self.send_header("Content-Type", "video/mp4")
                    self.send_header("Content-Length", str(len(mp4_bytes)))
                    self.end_headers()
                    self.wfile.write(mp4_bytes)
                    return
                if self.path.startswith("/v1/videos/"):
                    jid = self.path[len("/v1/videos/"):]
                    has_lat = (not expire_backend_latents["flag"]) and jid == "job_fr_1"
                    payload = json.dumps({
                        "id": jid,
                        "status": "completed",
                        "progress": 100,
                        "output_format": "mp4",
                        "size": "512x512",
                        "seconds": "5",
                        "has_latents": has_lat,
                    }).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(length) if length > 0 else b""
                recorded_calls.append((self.path, raw))
                MockFaceRefineBackend.job_seq += 1
                jid = f"job_fr_{MockFaceRefineBackend.job_seq}"
                out = json.dumps({"id": jid, "status": "queued"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        backend = ThreadingHTTPServer(("127.0.0.1", 0), MockFaceRefineBackend)
        bport = backend.server_address[1]
        threading.Thread(target=backend.serve_forever, daemon=True).start()
        backend_url = f"http://127.0.0.1:{bport}"

        handler_cls = self.webui.make_handler(backend_url, "minimax-h3", save_dir=self.tmpdir.name)
        ui_srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        uport = ui_srv.server_address[1]
        threading.Thread(target=ui_srv.serve_forever, daemon=True).start()
        threading.Thread(
            target=self.webui._queue_worker_loop,
            args=(backend_url, None),
            daemon=True,
        ).start()

        try:
            # 1) Create normal video with a reference image; WebUI auto-enables save_latents and caches latents.
            ctype, body = self._encode_multipart(
                {
                    "tab": "gen",
                    "name": "hero_shot",
                    "model": "minimax-h3",
                    "prompt": "Portrait shot",
                    "size": "512x512",
                    "seconds": "5",
                    "steps": "20",
                    "gufo": json.dumps({"preset": "exact", "steps": 20}),
                },
                [("reference_0", "hero.png", ref_bytes)],
            )
            urllib.request.urlopen(
                urllib.request.Request(
                    f"http://127.0.0.1:{uport}/api/queue",
                    data=body,
                    headers={"Content-Type": ctype},
                    method="POST",
                )
            ).close()
            urllib.request.urlopen(
                urllib.request.Request(f"http://127.0.0.1:{uport}/api/queue/start", data=b"", method="POST")
            ).close()

            deadline = time.time() + 15.0
            snap = {}
            while time.time() < deadline:
                with urllib.request.urlopen(f"http://127.0.0.1:{uport}/api/queue") as r:
                    snap = json.loads(r.read().decode("utf-8"))
                if len(snap.get("results") or []) == 1 and not snap.get("queue"):
                    break
                time.sleep(0.1)
            self.assertEqual(len(snap["results"]), 1)
            res1 = snap["results"][0]
            self.assertTrue(res1["has_latents"])
            self.assertEqual(recorded_calls[0][0], "/v1/videos")
            self.assertIn(b'"save_latents": true', recorded_calls[0][1])

            # 2) Simulate server TTL expiration of job_fr_1, then queue Face Refine from res_1;
            # WebUI should upload its locally cached latents to /v1/videos/face-refine.
            expire_backend_latents["flag"] = True
            ctype_fr1, body_fr1 = self._encode_multipart(
                {
                    "tab": "face_refine",
                    "name": "hero_shot_refined",
                    "prompt": "[Face Refine 512] Portrait shot",
                    "model": "minimax-h3",
                    "size": "512x512",
                    "seconds": "5",
                    "face_refine_source_res_id": res1["id"],
                    "face_refine_source_job_id": "job_fr_1",
                    "face_refine_mode": "latents",
                    "kept_ref_fields": json.dumps(["reference_0"]),
                    "gufo": json.dumps({
                        "face_refine": True,
                        "face_refine_size": 512,
                        "face_refine_denoise": 0.35,
                        "face_refine_steps": 8,
                        "seed": 99,
                    }),
                },
                [],
            )
            urllib.request.urlopen(
                urllib.request.Request(
                    f"http://127.0.0.1:{uport}/api/queue",
                    data=body_fr1,
                    headers={"Content-Type": ctype_fr1},
                    method="POST",
                )
            ).close()

            # 3) Also queue normal-video Face Refine from the standalone Face Refine tab.
            ctype_fr2, body_fr2 = self._encode_multipart(
                {
                    "tab": "face_refine",
                    "name": "normal_clip_refined",
                    "prompt": "[Face Refine 384] clip.mp4",
                    "model": "minimax-h3",
                    "size": "clip.mp4",
                    "seconds": "-",
                    "face_refine_mode": "mp4",
                    "gufo": json.dumps({
                        "face_refine": True,
                        "face_refine_size": 384,
                        "face_refine_denoise": 0.45,
                        "face_refine_steps": 6,
                        "seed": 42,
                    }),
                },
                [
                    ("face_refine_video", "clip.mp4", mp4_bytes),
                    ("reference_0", "hero.png", ref_bytes),
                ],
            )
            urllib.request.urlopen(
                urllib.request.Request(
                    f"http://127.0.0.1:{uport}/api/queue",
                    data=body_fr2,
                    headers={"Content-Type": ctype_fr2},
                    method="POST",
                )
            ).close()

            deadline = time.time() + 15.0
            while time.time() < deadline:
                with urllib.request.urlopen(f"http://127.0.0.1:{uport}/api/queue") as r:
                    snap = json.loads(r.read().decode("utf-8"))
                if len(snap.get("results") or []) == 3 and not snap.get("queue"):
                    break
                time.sleep(0.1)
            self.assertEqual(len(snap["results"]), 3, f"Expected 3 results, got: {snap}")
            self.assertEqual(recorded_calls[1][0], "/v1/videos/face-refine")
            self.assertIn(b'name="latent_video"', recorded_calls[1][1])
            self.assertIn(b"MOCK_VIDEO_LATENT", recorded_calls[1][1])
            self.assertTrue(snap["results"][1]["params"]["face_refine_used_latents"])

            self.assertEqual(recorded_calls[2][0], "/v1/videos/face-refine")
            self.assertIn(b'name="input_video"', recorded_calls[2][1])
            self.assertFalse(snap["results"][2]["params"]["face_refine_used_latents"])

            # 4) Deleting res_1 cleans up its cached latents directory too.
            lat_dir = os.path.join(self.webui._results_latents_dir(), res1["id"])
            self.assertTrue(os.path.isdir(lat_dir))
            urllib.request.urlopen(
                urllib.request.Request(f"http://127.0.0.1:{uport}/api/results/{res1['id']}", method="DELETE")
            ).close()
            self.assertFalse(os.path.exists(lat_dir))
        finally:
            self.webui._stop_queue()
            ui_srv.shutdown()
            ui_srv.server_close()
            backend.shutdown()
            backend.server_close()

    def test_s3_corrector_toggle_and_state_roundtrip(self) -> None:
        html = self.webui.HTML_PAGE
        self.assertIn('id="s3Corrector"', html)
        self.assertIn('id="editQS3Corrector"', html)
        self.assertIn("loadVideoModelCapabilities", html)

        defaults = {
            "prompt": "Test prompt",
            "size": "1024x576",
            "seconds": "5",
            "steps": 35,
            "model": "minimax-h3",
            "step_reuse": False,
        }
        ok, err, norm = self.webui._normalize_gen_params(
            {"s3_corrector": True}, {"preset": "exact"}, defaults
        )
        self.assertTrue(ok, err)
        self.assertTrue(norm["gufo"]["s3_corrector"])

        item = {
            "id": "q_99",
            "tab": "gen",
            "prompt": "Test prompt",
            "size": "1024x576",
            "seconds": "5",
            "steps": "35",
            "step_reuse": False,
            "payload_type": "json",
            "json_payload": {"model": "minimax-h3", "prompt": "Test prompt"},
            "status": "queued",
        }
        self.webui._apply_gen_params_to_item(item, norm)
        pub = self.webui._public_queue_item(item)
        self.assertIs(pub["s3_corrector"], True)
        res_params = self.webui._build_result_params(item)
        self.assertIs(res_params["s3_corrector"], True)
        self.assertNotIn("s3_corrector", res_params.get("extra_gufo") or {})

        ok2, err2, norm2 = self.webui._normalize_gen_params(
            {"s3_corrector": False}, norm["gufo"], defaults
        )
        self.assertTrue(ok2, err2)
        self.assertIs(norm2["gufo"]["s3_corrector"], False)


if __name__ == "__main__":
    unittest.main()
