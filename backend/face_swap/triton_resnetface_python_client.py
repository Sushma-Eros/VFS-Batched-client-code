"""
Triton gRPC client for arcface (RetinaFace + ArcFace on hosted Triton).
Used by crop_faces_quick (1 fps preview) and crop_faces (background full frames).
Accepts any number of frames; chunks into batches of 128 for arcface max_batch_size.
Output: boxes, landmarks, scores, batch_index, embeddings.
"""
import numpy as np
import tritonclient.grpc as grpc_client

from config import TRITON_RESNETFACE_PYTHON_URL, MODEL_ARCFACE, ARCFACE_MAX_BATCH_SIZE

BATCH_SIZE = ARCFACE_MAX_BATCH_SIZE  # arcface max_batch_size


def infer_resnetface_python_single(image, url=None):
    """
    Single image inference: detect face + get embedding via Triton arcface.
    url: optional Triton URL (e.g. TRITON_DETECTION_EMBEDDING_2_URL for uploadnewfaces). Default: TRITON_RESNETFACE_PYTHON_URL.
    Returns format compatible with infer_detection_embedding_2: {"bboxes": (N,5), "keypoints": (N,5,2), "embeddings": (N,512)}
    """
    out = infer_resnetface_python_batch([image], url=url)
    return {
        "bboxes": out["bboxes"],
        "keypoints": out["keypoints"],
        "embeddings": out["embeddings"],
    }


def _infer_arcface_one_batch(client, batch, triton_url):
    """Run one arcface inference for batch of frames (batch.shape[0] <= ARCFACE_MAX_BATCH_SIZE)."""
    output_names = ["boxes", "landmarks", "scores", "batch_index", "embeddings"]
    inputs = [grpc_client.InferInput("image", batch.shape, "UINT8")]
    inputs[0].set_data_from_numpy(batch)
    outputs = [grpc_client.InferRequestedOutput(n) for n in output_names]
    result = client.infer(model_name=MODEL_ARCFACE, inputs=inputs, outputs=outputs)
    return result


def infer_resnetface_python_batch(frames, url=None):
    """
    Call Triton model arcface with a batch of frames. Accepts any number of frames;
    chunks into requests of up to 128 (arcface max_batch_size) and merges results.
    Input: list of (H, W, 3) UINT8 numpy arrays; frames are resized to same shape by caller.
    Output: dict with keys bboxes (N, 5), keypoints (N, 5, 2), embeddings (N, 512), batch_indices (N,) int32.
    """
    if not frames:
        return {
            "bboxes": np.array([]).reshape(0, 5).astype(np.float32),
            "keypoints": np.array([]).reshape(0, 5, 2).astype(np.float32),
            "embeddings": np.array([]).reshape(0, 512).astype(np.float32),
            "batch_indices": np.array([], dtype=np.int32),
        }
    for f in frames:
        if f.dtype != np.uint8 or f.ndim != 3 or f.shape[2] != 3:
            raise ValueError("each frame must be (H, W, 3) UINT8")
    ref_shape = frames[0].shape
    if any(f.shape != ref_shape for f in frames):
        raise ValueError("all frames must have the same shape (H, W, 3)")

    triton_url = url if url is not None else TRITON_RESNETFACE_PYTHON_URL
    client = grpc_client.InferenceServerClient(url=triton_url, verbose=False)

    all_bboxes = []
    all_keypoints = []
    all_embeddings = []
    all_batch_indices = []

    n_frames = len(frames)
    for start in range(0, n_frames, BATCH_SIZE):
        end = min(start + BATCH_SIZE, n_frames)
        chunk = frames[start:end]
        batch = np.stack(chunk, axis=0).astype(np.uint8)
        # Print which frame indices are sent to the model (resnetface detection + arcface embeddings)
        print(f"[DEBUG triton_client] Sending frames to resnetface/arcface: indices {start}-{end - 1}, count={len(chunk)}", flush=True)
        print(f"[DEBUG triton_client] arcface input batch shape: {batch.shape}, dtype: {batch.dtype}", flush=True)
        result = _infer_arcface_one_batch(client, batch, triton_url)

        boxes = result.as_numpy("boxes")
        landmarks = result.as_numpy("landmarks")
        scores = result.as_numpy("scores")
        batch_index = result.as_numpy("batch_index")
        embeddings = result.as_numpy("embeddings")

        if boxes is None or len(boxes) == 0:
            continue

        boxes = np.asarray(boxes, dtype=np.float32)
        landmarks = np.asarray(landmarks, dtype=np.float32)
        scores = np.asarray(scores, dtype=np.float32).reshape(-1)
        batch_index = np.asarray(batch_index, dtype=np.int32).reshape(-1)
        embeddings = np.asarray(embeddings, dtype=np.float32)
        # Offset batch_index so it refers to global frame index
        batch_index = batch_index + start
        bboxes = np.hstack([boxes, scores.reshape(-1, 1)])
        all_bboxes.append(bboxes)
        all_keypoints.append(landmarks)
        all_embeddings.append(embeddings)
        all_batch_indices.append(batch_index)

    if not all_bboxes:
        return {
            "bboxes": np.array([]).reshape(0, 5).astype(np.float32),
            "keypoints": np.array([]).reshape(0, 5, 2).astype(np.float32),
            "embeddings": np.array([]).reshape(0, 512).astype(np.float32),
            "batch_indices": np.array([], dtype=np.int32),
        }

    return {
        "bboxes": np.concatenate(all_bboxes, axis=0),
        "keypoints": np.concatenate(all_keypoints, axis=0),
        "embeddings": np.concatenate(all_embeddings, axis=0),
        "batch_indices": np.concatenate(all_batch_indices, axis=0),
    }
