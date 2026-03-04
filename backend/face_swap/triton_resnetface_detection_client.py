"""
Triton gRPC client for face detection via arcface (RetinaFace on hosted Triton).
Used by /ai/v1/uploadtargetface/ (endpoint 2). Calls arcface; uses only boxes, landmarks, scores, batch_index.
Accepts any number of images; chunks into batches of 128 (arcface max_batch_size).
"""
import numpy as np
import cv2
import tritonclient.grpc as grpc_client

from config import (
    TRITON_RESNETFACE_DETECTION_URL,
    MODEL_ARCFACE,
    BBOX_EXPANSION,
    ARCFACE_MAX_BATCH_SIZE,
)

_INPUT_SIZE = (640, 640)
BATCH_SIZE = ARCFACE_MAX_BATCH_SIZE
OUTPUT_NAMES = ["boxes", "landmarks", "scores", "batch_index", "embeddings"]


def _letterbox_image(img):
    """Resize img to fit inside _INPUT_SIZE (640x640), pad to 640x640. Returns (padded image, orig_h, orig_w)."""
    orig_h, orig_w = img.shape[:2]
    im_ratio = float(orig_h) / orig_w
    model_ratio = float(_INPUT_SIZE[1]) / _INPUT_SIZE[0]
    if im_ratio > model_ratio:
        new_height = _INPUT_SIZE[1]
        new_width = int(new_height / im_ratio)
    else:
        new_width = _INPUT_SIZE[0]
        new_height = int(new_width * im_ratio)
    resized = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    det_img = np.zeros((_INPUT_SIZE[1], _INPUT_SIZE[0], 3), dtype=np.uint8)
    det_img[:new_height, :new_width, :] = resized
    return det_img, orig_h, orig_w


def infer_resnetface_detection(img, bbox_expansion=None, url=None):
    """
    Run face detection on one image via Triton arcface (RetinaFace on hosted side).
    Returns (det, kpss) where det is (N, 5) x1,y1,x2,y2,score, kpss is (N, 5, 2).
    bbox_expansion: None = use config BBOX_EXPANSION; 0 = no expansion (raw boxes).
    url: optional Triton server URL; if None, uses TRITON_RESNETFACE_DETECTION_URL (use same URL as crop_faces to avoid 400).
    """
    results = infer_resnetface_detection_batch([img], bbox_expansion=bbox_expansion, url=url)
    return results[0]


def _process_one_chunk(client, batch, orig_sizes, bbox_expansion=None):
    """Run arcface on one batch; return list of (det, kpss) for each image in batch.
    bbox_expansion: None = use config BBOX_EXPANSION; 0 = no expansion (raw boxes)."""
    if bbox_expansion is None:
        bbox_expansion = BBOX_EXPANSION
    inputs = [grpc_client.InferInput("image", batch.shape, "UINT8")]
    inputs[0].set_data_from_numpy(batch)
    outputs = [grpc_client.InferRequestedOutput(n) for n in OUTPUT_NAMES]
    result = client.infer(model_name=MODEL_ARCFACE, inputs=inputs, outputs=outputs)

    boxes = result.as_numpy("boxes")
    landmarks = result.as_numpy("landmarks")
    scores = result.as_numpy("scores")
    batch_index = result.as_numpy("batch_index")

    if boxes is None or len(boxes) == 0:
        return [(np.array([]).reshape(0, 5).astype(np.float32), np.array([]).reshape(0, 5, 2).astype(np.float32)) for _ in range(len(orig_sizes))]

    boxes = np.asarray(boxes, dtype=np.float32)
    landmarks = np.asarray(landmarks, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    batch_index = np.asarray(batch_index, dtype=np.int32).reshape(-1)
    det_all = np.hstack([boxes, scores.reshape(-1, 1)])

    B = len(orig_sizes)
    results = []
    for i in range(B):
        mask = batch_index == i
        if not np.any(mask):
            results.append((np.array([]).reshape(0, 5).astype(np.float32), np.array([]).reshape(0, 5, 2).astype(np.float32)))
            continue
        det = det_all[mask].copy()
        kpss = landmarks[mask].copy()
        orig_h, orig_w = orig_sizes[i]
        scale_x = orig_w / _INPUT_SIZE[0]
        scale_y = orig_h / _INPUT_SIZE[1]
        det[:, 0] *= scale_x
        det[:, 1] *= scale_y
        det[:, 2] *= scale_x
        det[:, 3] *= scale_y
        kpss[:, :, 0] *= scale_x
        kpss[:, :, 1] *= scale_y
        if bbox_expansion > 0 and det.shape[0] > 0:
            widths = det[:, 2] - det[:, 0]
            heights = det[:, 3] - det[:, 1]
            padding_x = widths * bbox_expansion
            padding_y = heights * bbox_expansion
            det[:, 0] = np.maximum(0, det[:, 0] - padding_x)
            det[:, 1] = np.maximum(0, det[:, 1] - padding_y)
            det[:, 2] = np.minimum(orig_w, det[:, 2] + padding_x)
            det[:, 3] = np.minimum(orig_h, det[:, 3] + padding_y)
        results.append((det.astype(np.float32), kpss.astype(np.float32)))
    return results


def infer_resnetface_detection_batch(images, bbox_expansion=None, url=None):
    """
    Run face detection via Triton arcface. Accepts any number of images;
    chunks into batches of 128 and merges results.
    :param images: list of (H, W, 3) UINT8 numpy arrays.
    :param bbox_expansion: None = use config BBOX_EXPANSION; 0 = raw boxes.
    :param url: optional Triton server URL; if None, uses TRITON_RESNETFACE_DETECTION_URL.
    :return: list of (det, kpss) per image, same format as infer_resnetface_detection.
    """
    if not images:
        return []

    for img in images:
        if img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3:
            raise ValueError("each image must be (H, W, 3) UINT8")

    triton_url = url if url is not None else TRITON_RESNETFACE_DETECTION_URL
    client = grpc_client.InferenceServerClient(url=triton_url, verbose=False)
    all_results = []

    for start in range(0, len(images), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(images))
        chunk_images = images[start:end]
        print(f"[DEBUG triton_client] Sending frames to resnetface (detection): indices {start}-{end - 1}, count={len(chunk_images)}", flush=True)
        orig_sizes = [(img.shape[0], img.shape[1]) for img in chunk_images]
        batch_list = []
        for img in chunk_images:
            det_img, _, _ = _letterbox_image(img)
            batch_list.append(det_img)
        batch = np.stack(batch_list, axis=0).astype(np.uint8)
        chunk_results = _process_one_chunk(client, batch, orig_sizes, bbox_expansion=bbox_expansion)
        all_results.extend(chunk_results)

    return all_results
