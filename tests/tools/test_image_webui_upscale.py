#!/usr/bin/env python3
"""Unit tests for image upscaler support in tools/windows/image-webui.py."""

from __future__ import annotations

import base64
import importlib.util
import io
import json
import os
import shutil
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
    spec = importlib.util.spec_from_file_location("image_webui", _WEBUI_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_rgba_png_bytes(width: int = 64, height: int = 64) -> bytes:
    from PIL import Image  # type: ignore

    img = Image.new("RGBA", (width, height), (30, 120, 210, 255))
    for y in range(height // 2):
        for x in range(width // 2):
            img.putpixel((x, y), (220, 60, 40, 128))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _png_info(data: bytes) -> tuple[int, int, str]:
    from PIL import Image  # type: ignore

    img = Image.open(io.BytesIO(data))
    img.load()
    return img.width, img.height, img.mode


def _build_multipart(fields: dict[str, str], file_field: str, filename: str, file_bytes: bytes) -> tuple[str, bytes]:
    boundary = "----GufoTestBoundary7e12a9"
    parts: list[bytes] = []
    for k, v in fields.items():
        parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode("utf-8")
        )
    parts.append(
        (
            f"--{boundary}\r\n"
            f"Content-Disposition: form-data; name=\"{file_field}\"; filename=\"{filename}\"\r\n"
            f"Content-Type: image/png\r\n\r\n"
        ).encode("utf-8")
        + file_bytes
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    return f"multipart/form-data; boundary={boundary}", b"".join(parts)


class ImageWebuiUpscaleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.webui = _load_webui()

    def test_compute_target_dims(self) -> None:
        fn = self.webui._compute_target_dims
        self.assertEqual(fn(512, 512, scale=2), (1024, 1024))
        self.assertEqual(fn(640, 480, scale=3), (1920, 1440))
        self.assertEqual(fn(400, 200, scale=4), (1600, 800))
        self.assertEqual(fn(1024, 512, target_long_edge=2048), (2048, 1024))
        self.assertEqual(fn(1024, 768, target_long_edge=3840), (3840, 2880))
        # Aspect preservation with 16px alignment
        w16, h16 = fn(1000, 500, target_long_edge=2048, align=16)
        self.assertEqual((w16 % 16, h16 % 16), (0, 0))
        self.assertEqual((w16, h16), (2048, 1024))
        # Max pixel clamping (8 MP single-pass SeedVR2 cap)
        wc, hc = fn(1024, 1024, scale=4, align=16, max_pixels=8_000_000)
        self.assertEqual((wc % 16, hc % 16), (0, 0))
        self.assertLessEqual(wc * hc, 8_000_000)
        self.assertGreaterEqual(wc, 2800)

    def test_detect_seedvr2_ignores_part_files(self) -> None:
        tmp = tempfile.mkdtemp(prefix="gufo_sv_detect_")
        try:
            with open(os.path.join(tmp, "ema_vae_fp16.safetensors"), "wb") as f:
                f.write(b"vae")
            with open(os.path.join(tmp, "seedvr2_ema_3b-Q8_0.gguf"), "wb") as f:
                f.write(b"3b")
            with open(os.path.join(tmp, "seedvr2_ema_7b-Q8_0.gguf.part"), "wb") as f:
                f.write(b"7b-part")

            info = self.webui._detect_seedvr2(tmp)
            self.assertTrue(info["exists"])
            self.assertTrue(info["has_vae"])
            self.assertTrue(info["has_3b"])
            self.assertFalse(info["has_7b"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def _start_server(self, gufo_exe: str = "", seedvr2_dir: str = "", cache_dir: str = ""):
        handler = self.webui.make_handler(
            "http://127.0.0.1:1",
            "qwen-image-2.1",
            gufo_exe=gufo_exe,
            seedvr2_dir=seedvr2_dir,
            upscale_cache_dir=cache_dir,
            default_upscaler="quality",
        )
        server = self.webui.ReusableThreadingHTTPServer(("127.0.0.1", 0), handler)
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        return server, f"http://127.0.0.1:{server.server_port}"

    def test_api_upscalers_present_and_missing(self) -> None:
        tmp_sv = tempfile.mkdtemp(prefix="gufo_sv_ok_")
        tmp_exe_dir = tempfile.mkdtemp(prefix="gufo_exe_")
        tmp_missing = os.path.join(tmp_exe_dir, "missing_sv")
        fake_exe = os.path.join(tmp_exe_dir, "gufo.exe")
        try:
            with open(fake_exe, "wb") as f:
                f.write(b"stub")
            with open(os.path.join(tmp_sv, "ema_vae_fp16.safetensors"), "wb") as f:
                f.write(b"vae")
            with open(os.path.join(tmp_sv, "seedvr2_ema_3b-Q8_0.gguf"), "wb") as f:
                f.write(b"3b")

            srv1, url1 = self._start_server(gufo_exe=fake_exe, seedvr2_dir=tmp_sv, cache_dir=tmp_exe_dir)
            try:
                with urllib.request.urlopen(f"{url1}/api/upscalers", timeout=5) as r:
                    data = json.loads(r.read().decode("utf-8"))
                by_id = {m["id"]: m for m in data["models"]}
                self.assertTrue(by_id["quality"]["available"])
                self.assertTrue(by_id["fast"]["available"])
                self.assertTrue(by_id["seedvr2-3b"]["available"])
                self.assertFalse(by_id["seedvr2-7b"]["available"])
                self.assertTrue(by_id["diffusion"]["available"])
            finally:
                srv1.shutdown()
                srv1.server_close()

            with mock.patch.dict(os.environ, {"GUFO_SEEDVR2_DIR": tmp_missing}):
                srv2, url2 = self._start_server(gufo_exe=fake_exe, seedvr2_dir=tmp_missing, cache_dir=tmp_exe_dir)
                try:
                    with urllib.request.urlopen(f"{url2}/api/upscalers", timeout=5) as r:
                        data = json.loads(r.read().decode("utf-8"))
                    by_id = {m["id"]: m for m in data["models"]}
                    self.assertFalse(by_id["seedvr2-3b"]["available"])
                    self.assertFalse(by_id["seedvr2-7b"]["available"])
                finally:
                    srv2.shutdown()
                    srv2.server_close()
        finally:
            shutil.rmtree(tmp_sv, ignore_errors=True)
            shutil.rmtree(tmp_exe_dir, ignore_errors=True)

    def test_post_upscale_json_and_multipart_with_alpha(self) -> None:
        tmp_cache = tempfile.mkdtemp(prefix="gufo_up_cache_")
        png_bytes = _make_rgba_png_bytes(64, 64)
        data_url = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")

        # Force OpenCL/CPU fallback so test never hits network.
        with mock.patch.object(self.webui, "_download_cached_file", return_value=False):
            srv, base_url = self._start_server(cache_dir=tmp_cache)
            try:
                # 1. JSON data URL 2x (quality)
                req = urllib.request.Request(
                    f"{base_url}/api/upscale-image",
                    data=json.dumps({"image": data_url, "mode": "quality", "scale": 2}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as r:
                    self.assertEqual(r.status, 202)
                    tid = json.loads(r.read().decode("utf-8"))["task_id"]

                task = self._poll_task(base_url, tid)
                self.assertEqual(task["status"], "completed")
                self.assertEqual((task["in_width"], task["in_height"]), (64, 64))
                self.assertEqual((task["out_width"], task["out_height"]), (128, 128))
                with urllib.request.urlopen(f"{base_url}{task['output_url']}", timeout=5) as r:
                    out_png = r.read()
                self.assertEqual(_png_info(out_png), (128, 128, "RGBA"))

                # 2. Multipart form upload 3x (fast)
                ctype, body = _build_multipart(
                    {"mode": "fast", "scale": "3"},
                    "image",
                    "test.png",
                    png_bytes,
                )
                req2 = urllib.request.Request(
                    f"{base_url}/api/upscale-image",
                    data=body,
                    headers={"Content-Type": ctype, "Content-Length": str(len(body))},
                    method="POST",
                )
                with urllib.request.urlopen(req2, timeout=5) as r:
                    self.assertEqual(r.status, 202)
                    tid2 = json.loads(r.read().decode("utf-8"))["task_id"]

                task2 = self._poll_task(base_url, tid2)
                self.assertEqual(task2["status"], "completed")
                self.assertEqual((task2["out_width"], task2["out_height"]), (192, 192))
                out_png2 = base64.b64decode(task2["b64_json"])
                self.assertEqual(_png_info(out_png2), (192, 192, "RGBA"))
            finally:
                srv.shutdown()
                srv.server_close()
                shutil.rmtree(tmp_cache, ignore_errors=True)

    def test_seedvr2_cli_args_progress_cancel_and_mp4_fallback(self) -> None:
        tmp_sv = tempfile.mkdtemp(prefix="gufo_sv_stub_")
        tmp_exe_dir = tempfile.mkdtemp(prefix="gufo_exe_stub_")
        fake_exe = os.path.join(tmp_exe_dir, "gufo.exe")
        png_bytes = _make_rgba_png_bytes(64, 64)
        try:
            with open(fake_exe, "wb") as f:
                f.write(b"stub")
            with open(os.path.join(tmp_sv, "ema_vae_fp16.safetensors"), "wb") as f:
                f.write(b"vae")
            with open(os.path.join(tmp_sv, "seedvr2_ema_3b-Q8_0.gguf"), "wb") as f:
                f.write(b"3b")

            recorded_cmds: list[list[str]] = []
            observed_progress: list[int] = []

            class FakeProcSuccess:
                def __init__(self, cmd):
                    recorded_cmds.append(list(cmd))
                    self.stdout = iter(["progress: 40%\n", "block 2 / 4\n"])
                    self._rc = 0
                    out_path = cmd[cmd.index("--output") + 1]
                    with open(out_path, "wb") as out_f:
                        out_f.write(_make_rgba_png_bytes(128, 128))

                def wait(self):
                    return self._rc

                def poll(self):
                    return self._rc

                def kill(self):
                    self._rc = -9

            with mock.patch.object(self.webui.subprocess, "Popen", side_effect=lambda cmd, **kw: FakeProcSuccess(cmd)):
                out_bytes, in_w, in_h, out_w, out_h, label = self.webui._upscale_image_seedvr2(
                    png_bytes,
                    mode="seedvr2-3b",
                    scale=2,
                    target_long_edge=0,
                    req_out_w=0,
                    req_out_h=0,
                    gufo_exe=fake_exe,
                    seedvr2_dir=tmp_sv,
                    seed=42,
                    progress_cb=observed_progress.append,
                )

            self.assertEqual((in_w, in_h, out_w, out_h), (64, 64, 128, 128))
            self.assertEqual(label, "SeedVR2 3B (Gufo)")
            self.assertEqual(_png_info(out_bytes), (128, 128, "RGBA"))
            self.assertIn(40, observed_progress)
            self.assertIn(50, observed_progress)
            cmd = recorded_cmds[0]
            self.assertEqual(cmd[0], fake_exe)
            self.assertEqual(cmd[1], "video")
            self.assertIn("--profile", cmd)
            self.assertEqual(cmd[cmd.index("--model") + 1], tmp_sv)
            self.assertEqual(cmd[cmd.index("--preset") + 1], "2x")
            self.assertEqual(cmd[cmd.index("--output-width") + 1], "128")
            self.assertEqual(cmd[cmd.index("--output-height") + 1], "128")
            self.assertEqual(cmd[cmd.index("--seed") + 1], "42")
            self.assertEqual(cmd[-1], "seedvr2-3b")

            # Fallback when older gufo.exe fails with "ffmpeg encode failed" on .png output
            fallback_cmds: list[list[str]] = []

            class FakeProcFallback:
                def __init__(self, cmd):
                    fallback_cmds.append(list(cmd))
                    out_path = cmd[cmd.index("--output") + 1]
                    if out_path.endswith(".png"):
                        self.stdout = iter(["ffmpeg encode failed\n"])
                        self._rc = 1
                    else:
                        self.stdout = iter(["done 100%\n"])
                        self._rc = 0
                        with open(out_path, "wb") as f:
                            f.write(b"fake-mp4")

                def wait(self):
                    return self._rc

                def poll(self):
                    return self._rc

                def kill(self):
                    self._rc = -9

            def fake_ffmpeg_run(cmd, **kw):
                out_png = cmd[-1]
                with open(out_png, "wb") as f:
                    f.write(_make_rgba_png_bytes(128, 128))
                return mock.Mock(returncode=0, stderr="")

            with mock.patch.object(self.webui.subprocess, "Popen", side_effect=lambda cmd, **kw: FakeProcFallback(cmd)), \
                 mock.patch.object(self.webui.shutil, "which", return_value="ffmpeg"), \
                 mock.patch.object(self.webui.subprocess, "run", side_effect=fake_ffmpeg_run):
                out_fb, _, _, fb_w, fb_h, _ = self.webui._upscale_image_seedvr2(
                    png_bytes,
                    mode="seedvr2-3b",
                    scale=2,
                    target_long_edge=0,
                    req_out_w=0,
                    req_out_h=0,
                    gufo_exe=fake_exe,
                    seedvr2_dir=tmp_sv,
                )
            self.assertEqual(len(fallback_cmds), 2)
            self.assertTrue(fallback_cmds[0][fallback_cmds[0].index("--output") + 1].endswith(".png"))
            self.assertTrue(fallback_cmds[1][fallback_cmds[1].index("--output") + 1].endswith(".mp4"))
            self.assertEqual((fb_w, fb_h), (128, 128))
            self.assertEqual(_png_info(out_fb), (128, 128, "RGBA"))

            # Cancellation
            killed = {"flag": False}

            class FakeProcCancel:
                def __init__(self, cmd):
                    self.stdout = iter(["progress: 20%\n", "progress: 30%\n"])
                    self._rc = None

                def wait(self):
                    return 0 if self._rc is None else self._rc

                def poll(self):
                    return self._rc

                def kill(self):
                    killed["flag"] = True
                    self._rc = -9

            with mock.patch.object(self.webui.subprocess, "Popen", side_effect=lambda cmd, **kw: FakeProcCancel(cmd)):
                with self.assertRaises(RuntimeError) as ctx:
                    self.webui._upscale_image_seedvr2(
                        png_bytes,
                        mode="seedvr2-3b",
                        scale=2,
                        target_long_edge=0,
                        req_out_w=0,
                        req_out_h=0,
                        gufo_exe=fake_exe,
                        seedvr2_dir=tmp_sv,
                        is_cancelled=lambda: True,
                    )
                self.assertIn("cancelled", str(ctx.exception).lower())
                self.assertTrue(killed["flag"])
        finally:
            shutil.rmtree(tmp_sv, ignore_errors=True)
            shutil.rmtree(tmp_exe_dir, ignore_errors=True)

    def _poll_task(self, base_url: str, task_id: str, timeout: float = 10.0) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with urllib.request.urlopen(f"{base_url}/api/upscale-image/{task_id}", timeout=5) as r:
                data = json.loads(r.read().decode("utf-8"))
            if data["status"] in ("completed", "failed", "cancelled"):
                return data
            time.sleep(0.05)
        self.fail(f"Timed out waiting for upscale task {task_id}")


if __name__ == "__main__":
    unittest.main()
