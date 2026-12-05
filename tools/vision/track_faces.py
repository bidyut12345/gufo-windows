#!/usr/bin/env python3
"""Multi-view face detection, tracking, and reference matching for MiniMax H3 Face Refine.

Uses YuNet (face_detection_yunet_2023mar.onnx) + SFace (face_recognition_sface_2021dec.onnx)
via OpenCV so front, three-quarter, and side-profile views in multi-view character sheets
match each tracked person cleanly across video frames.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(v))
    if norm > 1e-8:
        v = v / norm
    return v


def _detect_faces(
    bgr: np.ndarray,
    detector_path: str,
    score_threshold: float,
    nms_threshold: float = 0.35,
    max_side: int = 1280,
) -> np.ndarray:
    h, w = bgr.shape[:2]
    scale = 1.0
    det_img = bgr
    if max(w, h) > max_side:
        scale = float(max_side) / float(max(w, h))
        det_img = cv2.resize(
            bgr,
            (max(32, int(round(w * scale))), max(32, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    dh, dw = det_img.shape[:2]
    detector = cv2.FaceDetectorYN.create(
        detector_path,
        "",
        (dw, dh),
        score_threshold=score_threshold,
        nms_threshold=nms_threshold,
        top_k=5000,
    )
    _, faces = detector.detect(det_img)
    if faces is None or len(faces) == 0:
        return np.empty((0, 15), dtype=np.float32)
    out = np.asarray(faces, dtype=np.float32).copy()
    if scale != 1.0:
        inv = 1.0 / scale
        out[:, 0:4] *= inv
        out[:, 4:14] *= inv
    return out


def _extract_reference_embeddings(
    ref_paths: list[str],
    detector_path: str,
    embedder_path: str,
) -> tuple[list[list[np.ndarray]], list[list[int] | None]]:
    recognizer = cv2.FaceRecognizerSF.create(embedder_path, "")
    all_refs: list[list[np.ndarray]] = []
    ref_boxes: list[list[int] | None] = []
    for path in ref_paths:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            all_refs.append([])
            ref_boxes.append(None)
            continue
        img_h, img_w = img.shape[:2]
        faces = _detect_faces(img, detector_path, score_threshold=0.30, nms_threshold=0.35)
        if len(faces) == 0:
            faces = _detect_faces(img, detector_path, score_threshold=0.16, nms_threshold=0.35)
        if len(faces) == 0:
            # Upscale small crops / multi-view sheets cleanly if still missed
            if max(img_w, img_h) < 640:
                scale = 640.0 / float(max(img_w, img_h))
                up = cv2.resize(
                    img,
                    (int(round(img_w * scale)), int(round(img_h * scale))),
                    interpolation=cv2.INTER_CUBIC,
                )
                faces_up = _detect_faces(
                    up, detector_path, score_threshold=0.16, nms_threshold=0.35
                )
                if len(faces_up) > 0:
                    faces = faces_up.copy()
                    faces[:, 0:4] /= scale
                    faces[:, 4:14] /= scale
        feats: list[np.ndarray] = []
        best_box: list[int] | None = None
        best_score = -1.0
        for row in faces:
            try:
                aligned = recognizer.alignCrop(img, row)
                feat = recognizer.feature(aligned)
                feats.append(_l2_normalize(feat))
            except Exception:
                continue
            score = float(row[14])
            if score > best_score:
                fx, fy, fw, fh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                if fw >= 8.0 and fh >= 8.0 and min(img_w, img_h) >= 16:
                    side = min(
                        min(img_w, img_h),
                        max(16, int(round(max(fw, fh) * 2.0))),
                    )
                    if side % 2 != 0 and side + 1 <= min(img_w, img_h):
                        side += 1
                    cx = fx + 0.5 * fw
                    cy = fy + 0.45 * fh
                    x0 = max(0, min(img_w - side, int(round(cx - 0.5 * side))))
                    y0 = max(0, min(img_h - side, int(round(cy - 0.5 * side))))
                    best_box = [x0, y0, side]
                    best_score = score
        all_refs.append(feats)
        ref_boxes.append(best_box)
    return all_refs, ref_boxes


def _ema_bidirectional(vals: np.ndarray, alpha: float = 0.28) -> np.ndarray:
    if len(vals) <= 1:
        return vals.copy()
    fwd = np.empty_like(vals, dtype=np.float64)
    fwd[0] = vals[0]
    for i in range(1, len(vals)):
        fwd[i] = alpha * vals[i] + (1.0 - alpha) * fwd[i - 1]
    bwd = np.empty_like(vals, dtype=np.float64)
    bwd[-1] = fwd[-1]
    for i in range(len(vals) - 2, -1, -1):
        bwd[i] = alpha * fwd[i] + (1.0 - alpha) * bwd[i + 1]
    return bwd


def _build_tracks(
    raw_rgb_path: str,
    width: int,
    height: int,
    frame_count: int,
    detector_path: str,
    embedder_path: str,
    expected_refs: int = 1,
) -> list[dict[str, Any]]:
    max_side = 1024
    det_scale = 1.0
    det_w, det_h = width, height
    if max(width, height) > max_side:
        det_scale = float(max_side) / float(max(width, height))
        det_w = max(32, int(round(width * det_scale)))
        det_h = max(32, int(round(height * det_scale)))

    detector = cv2.FaceDetectorYN.create(
        detector_path,
        "",
        (det_w, det_h),
        score_threshold=0.24,
        nms_threshold=0.35,
        top_k=5000,
    )
    fallback_detector = cv2.FaceDetectorYN.create(
        detector_path,
        "",
        (det_w, det_h),
        score_threshold=0.14,
        nms_threshold=0.35,
        top_k=5000,
    )
    recognizer = cv2.FaceRecognizerSF.create(embedder_path, "")

    tracks: list[dict[str, Any]] = []
    frame_bytes = width * height * 3
    frame_stride = 2

    def _extract_feat(bgr_img: np.ndarray, row_full: np.ndarray) -> np.ndarray | None:
        try:
            aligned = recognizer.alignCrop(bgr_img, row_full)
            return _l2_normalize(recognizer.feature(aligned))
        except Exception:
            return None

    with open(raw_rgb_path, "rb") as f:
        for t in range(frame_count):
            if t != 0 and t != frame_count - 1 and (t % frame_stride != 0):
                continue
            f.seek(t * frame_bytes)
            buf = f.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            rgb = np.frombuffer(buf, dtype=np.uint8).reshape((height, width, 3))
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            det_img = (
                cv2.resize(bgr, (det_w, det_h), interpolation=cv2.INTER_AREA)
                if det_scale != 1.0
                else bgr
            )
            _, faces = detector.detect(det_img)
            primary_count = 0 if faces is None else len(faces)
            recent_tracks = sum(1 for tr in tracks if 0 < (t - tr["last_frame"]) <= 6)
            needed_faces = max(recent_tracks, expected_refs)
            if primary_count < needed_faces:
                _, fb_faces = fallback_detector.detect(det_img)
                if fb_faces is not None and len(fb_faces) > 0:
                    fb_arr = np.asarray(fb_faces, dtype=np.float32)
                    if primary_count == 0:
                        faces = fb_arr
                    else:
                        prim_arr = np.asarray(faces, dtype=np.float32)
                        merged = [prim_arr]
                        for fb_row in fb_arr:
                            fcx = float(fb_row[0]) + 0.5 * float(fb_row[2])
                            fcy = float(fb_row[1]) + 0.5 * float(fb_row[3])
                            fsize = max(float(fb_row[2]), float(fb_row[3]))
                            overlaps = False
                            for p_row in prim_arr:
                                pcx = float(p_row[0]) + 0.5 * float(p_row[2])
                                pcy = float(p_row[1]) + 0.5 * float(p_row[3])
                                psize = max(float(p_row[2]), float(p_row[3]))
                                if math.hypot(fcx - pcx, fcy - pcy) < 0.55 * max(8.0, fsize, psize):
                                    overlaps = True
                                    break
                            if not overlaps:
                                merged.append(fb_row.reshape(1, -1))
                        faces = np.vstack(merged)
            if faces is None or len(faces) == 0:
                continue

            faces_full = np.asarray(faces, dtype=np.float32).copy()
            if det_scale != 1.0:
                inv_scale = 1.0 / det_scale
                faces_full[:, 0:4] *= inv_scale
                faces_full[:, 4:14] *= inv_scale

            dets: list[dict[str, Any]] = []
            for row in faces_full:
                x, y, w, h = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                if w < 12.0 or h < 12.0:
                    continue
                cx = x + 0.5 * w
                cy = y + 0.5 * h
                size = max(w, h)
                dets.append(
                    {
                        "cx": cx,
                        "cy": cy,
                        "w": w,
                        "h": h,
                        "size": size,
                        "row": row,
                        "feat": None,
                        "score": float(row[14]),
                    }
                )

            if not dets:
                continue

            used_tracks: set[int] = set()
            used_dets: set[int] = set()

            # Fast unambiguous spatial pass: avoid running SFace on every frame
            # when a face moves cleanly along an established track.
            active_tracks = [
                (tr_idx, tr)
                for tr_idx, tr in enumerate(tracks)
                if 0 < (t - tr["last_frame"]) <= 6
            ]
            for tr_idx, tr in active_tracks:
                nearby_dets: list[tuple[float, int]] = []
                for det_idx, det in enumerate(dets):
                    if det_idx in used_dets:
                        continue
                    denom = max(32.0, tr["last_size"], det["size"])
                    dist = math.hypot(det["cx"] - tr["last_cx"], det["cy"] - tr["last_cy"]) / denom
                    if dist < 1.2:
                        nearby_dets.append((dist, det_idx))
                if len(nearby_dets) != 1 or nearby_dets[0][0] >= 0.55:
                    continue
                best_det_idx = nearby_dets[0][1]
                best_det = dets[best_det_idx]
                competing_tracks = 0
                for other_idx, other_tr in active_tracks:
                    if other_idx == tr_idx:
                        continue
                    denom = max(32.0, other_tr["last_size"], best_det["size"])
                    odist = math.hypot(best_det["cx"] - other_tr["last_cx"], best_det["cy"] - other_tr["last_cy"]) / denom
                    if odist < 1.2:
                        competing_tracks += 1
                if competing_tracks > 0:
                    continue

                if (t - tr["last_embed_frame"]) >= 6 or tr["embed_count"] < 3:
                    feat = _extract_feat(bgr, best_det["row"])
                    if feat is not None:
                        best_det["feat"] = feat
                        tr["feat_sum"] = tr["feat_sum"] + feat
                        tr["mean_feat"] = _l2_normalize(tr["feat_sum"])
                        tr["last_embed_frame"] = t
                        tr["embed_count"] += 1

                used_tracks.add(tr_idx)
                used_dets.add(best_det_idx)
                tr["dets"][t] = {
                    k: best_det[k] for k in ("cx", "cy", "w", "h", "size", "feat", "score")
                }
                tr["last_frame"] = t
                tr["last_cx"] = best_det["cx"]
                tr["last_cy"] = best_det["cy"]
                tr["last_size"] = best_det["size"]

            # Extract SFace embeddings only for remaining unmatched/ambiguous detections.
            remaining_dets: list[int] = []
            for det_idx, det in enumerate(dets):
                if det_idx in used_dets:
                    continue
                feat = _extract_feat(bgr, det["row"])
                if feat is None:
                    continue
                det["feat"] = feat
                remaining_dets.append(det_idx)

            # Associate remaining detections greedily with active tracks (gap <= 16 frames)
            candidates: list[tuple[float, int, int]] = []
            for tr_idx, tr in enumerate(tracks):
                if tr_idx in used_tracks:
                    continue
                gap = t - tr["last_frame"]
                if gap <= 0 or gap > 16:
                    continue
                for det_idx in remaining_dets:
                    det = dets[det_idx]
                    denom = max(32.0, tr["last_size"], det["size"])
                    dist = math.hypot(det["cx"] - tr["last_cx"], det["cy"] - tr["last_cy"]) / denom
                    if dist > 1.8:
                        continue
                    sim = float(np.dot(det["feat"], tr["mean_feat"]))
                    if sim < 0.16 and dist > 0.70:
                        continue
                    cost = dist - 0.8 * sim + 0.02 * gap
                    candidates.append((cost, tr_idx, det_idx))

            candidates.sort(key=lambda item: item[0])
            for _, tr_idx, det_idx in candidates:
                if tr_idx in used_tracks or det_idx in used_dets:
                    continue
                used_tracks.add(tr_idx)
                used_dets.add(det_idx)
                tr = tracks[tr_idx]
                det = dets[det_idx]
                tr["dets"][t] = {
                    k: det[k] for k in ("cx", "cy", "w", "h", "size", "feat", "score")
                }
                tr["last_frame"] = t
                tr["last_cx"] = det["cx"]
                tr["last_cy"] = det["cy"]
                tr["last_size"] = det["size"]
                tr["feat_sum"] = tr["feat_sum"] + det["feat"]
                tr["mean_feat"] = _l2_normalize(tr["feat_sum"])
                tr["last_embed_frame"] = t
                tr["embed_count"] += 1

            for det_idx in remaining_dets:
                if det_idx in used_dets:
                    continue
                det = dets[det_idx]
                tracks.append(
                    {
                        "dets": {
                            t: {
                                k: det[k]
                                for k in ("cx", "cy", "w", "h", "size", "feat", "score")
                            }
                        },
                        "last_frame": t,
                        "last_cx": det["cx"],
                        "last_cy": det["cy"],
                        "last_size": det["size"],
                        "feat_sum": det["feat"].copy(),
                        "mean_feat": det["feat"].copy(),
                        "last_embed_frame": t,
                        "embed_count": 1,
                    }
                )

    min_dets = min(3, max(1, (frame_count + frame_stride - 1) // frame_stride))
    return [tr for tr in tracks if len(tr["dets"]) >= min_dets]


def _assign_references(
    tracks: list[dict[str, Any]],
    ref_feats: list[list[np.ndarray]],
) -> list[tuple[dict[str, Any], int, float]]:
    if not tracks or not ref_feats:
        return []

    non_empty_refs = [r for r, feats in enumerate(ref_feats) if len(feats) > 0]
    if not non_empty_refs:
        # No face detected inside any reference image -> match ref 0 only when single person ref
        if len(ref_feats) == 1:
            return [(tr, 0, 0.25) for tr in tracks]
        return []

    # Similarity matrix track_idx x ref_idx (max across multi-view faces in each ref)
    sim_mat = np.full((len(tracks), len(ref_feats)), -1.0, dtype=np.float64)
    for ti, tr in enumerate(tracks):
        det_feats = [d["feat"] for d in tr["dets"].values() if d.get("feat") is not None]
        if not det_feats and tr.get("mean_feat") is not None:
            det_feats = [tr["mean_feat"]]
        if not det_feats:
            continue
        for r in non_empty_refs:
            r_list = ref_feats[r]
            frame_sims = [
                max(float(np.dot(df, rf)) for rf in r_list) for df in det_feats
            ]
            # Emphasize upper half of similarities so side-profile transitions keep strong peak match
            frame_sims.sort(reverse=True)
            top_k = max(1, (len(frame_sims) + 1) // 2)
            sim_mat[ti, r] = float(sum(frame_sims[:top_k]) / top_k)

    chosen_ref: list[int] = []
    chosen_sim: list[float] = []
    for ti in range(len(tracks)):
        best_r = int(np.argmax(sim_mat[ti]))
        chosen_ref.append(best_r)
        chosen_sim.append(float(sim_mat[ti, best_r]))

    # Disambiguate two concurrent people matching two person refs if cosine margin is tight
    if len(non_empty_refs) == 2 and len(tracks) == 2:
        r0, r1 = non_empty_refs[0], non_empty_refs[1]
        if chosen_ref[0] == chosen_ref[1]:
            opt_a = sim_mat[0, r0] + sim_mat[1, r1]
            opt_b = sim_mat[0, r1] + sim_mat[1, r0]
            greedy = chosen_sim[0] + chosen_sim[1]
            if opt_a >= opt_b and opt_a >= greedy - 0.12 and sim_mat[0, r0] >= 0.12 and sim_mat[1, r1] >= 0.12:
                chosen_ref = [r0, r1]
                chosen_sim = [float(sim_mat[0, r0]), float(sim_mat[1, r1])]
            elif opt_b > opt_a and opt_b >= greedy - 0.12 and sim_mat[0, r1] >= 0.12 and sim_mat[1, r0] >= 0.12:
                chosen_ref = [r1, r0]
                chosen_sim = [float(sim_mat[0, r1]), float(sim_mat[1, r0])]

    # If any tracks fell below 0.12 (e.g. severely melted faces), fall back to
    # spatial/best-remaining assignment instead of silently dropping them.
    low_sim_tracks = [ti for ti in range(len(tracks)) if chosen_sim[ti] < 0.12]
    if low_sim_tracks and len(non_empty_refs) > 1:
        used_refs_high = {
            chosen_ref[ti] for ti in range(len(tracks)) if chosen_sim[ti] >= 0.12
        }
        unused_refs = [r for r in non_empty_refs if r not in used_refs_high]
        for ti in low_sim_tracks:
            if unused_refs:
                best_unused = max(unused_refs, key=lambda r: sim_mat[ti, r])
                chosen_ref[ti] = best_unused
                chosen_sim[ti] = float(sim_mat[ti, best_unused])
                unused_refs.remove(best_unused)

    assigned: list[tuple[dict[str, Any], int, float]] = []
    for ti, tr in enumerate(tracks):
        ref_idx = chosen_ref[ti] if chosen_ref[ti] >= 0 else non_empty_refs[0]
        sim_score = max(0.0, float(chosen_sim[ti]))
        assigned.append((tr, ref_idx, sim_score))
    return assigned


def _smooth_track_boxes(
    tr: dict[str, Any],
    width: int,
    height: int,
) -> tuple[int, int, list[list[int]]]:
    frames_sorted = sorted(tr["dets"].keys())
    start_f = frames_sorted[0]
    end_f = frames_sorted[-1]
    span = end_f - start_f + 1

    cx_arr = np.empty(span, dtype=np.float64)
    cy_arr = np.empty(span, dtype=np.float64)
    side_arr = np.empty(span, dtype=np.float64)

    known_t = np.array(frames_sorted, dtype=np.float64)
    known_cx = np.array([tr["dets"][f]["cx"] for f in frames_sorted], dtype=np.float64)
    known_cy = np.array(
        [tr["dets"][f]["cy"] + 0.04 * tr["dets"][f]["h"] for f in frames_sorted],
        dtype=np.float64,
    )
    known_side = np.array(
        [tr["dets"][f]["size"] * 1.65 for f in frames_sorted],
        dtype=np.float64,
    )

    grid_t = np.arange(start_f, end_f + 1, dtype=np.float64)
    cx_arr = np.interp(grid_t, known_t, known_cx)
    cy_arr = np.interp(grid_t, known_t, known_cy)
    side_arr = np.interp(grid_t, known_t, known_side)

    cx_s = _ema_bidirectional(cx_arr, 0.25)
    cy_s = _ema_bidirectional(cy_arr, 0.25)
    side_s = _ema_bidirectional(side_arr, 0.20)

    max_side = min(width, height)
    min_side = min(max_side, 96)
    boxes: list[list[int]] = []
    for i in range(span):
        side = int(max(min_side, min(max_side, int(math.ceil(side_s[i])))))
        if side % 2 != 0 and side + 1 <= max_side:
            side += 1
        x0 = int(round(cx_s[i] - 0.5 * side))
        y0 = int(round(cy_s[i] - 0.5 * side))
        x0 = max(0, min(width - side, x0))
        y0 = max(0, min(height - side, y0))
        boxes.append([x0, y0, side])

    return start_f, end_f, boxes


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-rgb", required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--detector", required=True)
    parser.add_argument("--embedder", required=True)
    parser.add_argument("--refs", nargs="+", required=True)
    args = parser.parse_args()

    ref_feats, ref_face_boxes = _extract_reference_embeddings(
        args.refs, args.detector, args.embedder
    )
    tracks = _build_tracks(
        args.raw_rgb,
        args.width,
        args.height,
        args.frames,
        args.detector,
        args.embedder,
        expected_refs=len(args.refs),
    )
    assigned = _assign_references(tracks, ref_feats)

    out_tracks: list[dict[str, Any]] = []
    for tr, ref_idx, score in assigned:
        start_f, end_f, boxes = _smooth_track_boxes(tr, args.width, args.height)
        out_tracks.append(
            {
                "ref_index": int(ref_idx),
                "start_frame": int(start_f),
                "end_frame": int(end_f),
                "score": round(float(score), 4),
                "boxes": boxes,
            }
        )

    json.dump({"tracks": out_tracks, "ref_face_boxes": ref_face_boxes}, sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
