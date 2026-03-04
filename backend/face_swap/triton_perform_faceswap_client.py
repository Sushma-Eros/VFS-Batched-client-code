"""
Triton gRPC client for perform_faceswap (reswapper + RealESRGAN in one model).
Supports single frame or batch of up to 16 frames per request.
"""
import time
import numpy as np
import tritonclient.grpc as grpc_client

from config import (
    TRITON_PERFORM_FACESWAP_URL,
    MODEL_PERFORM_FACESWAP,
    PERFORM_FACESWAP_BATCH_SIZE,
)

# Max faces per frame when batching (pad to this so batch tensors are rectangular)
MAX_FACES_PER_FRAME = 10
BATCH_SIZE = PERFORM_FACESWAP_BATCH_SIZE


def infer_perform_faceswap(source_embeddings, target_image, target_bboxes, target_keypoints):
    """
    Call Triton perform_faceswap. Returns enhanced image (H, W, 3) UINT8.
    If N==0 (no faces to swap), returns target_image unchanged.
    """
    source_embeddings = np.asarray(source_embeddings, dtype=np.float32)
    target_image = np.asarray(target_image, dtype=np.uint8)
    target_bboxes = np.asarray(target_bboxes, dtype=np.float32)
    target_keypoints = np.asarray(target_keypoints, dtype=np.float32)

    if source_embeddings.ndim == 1:
        source_embeddings = source_embeddings.reshape(1, -1)
    N = source_embeddings.shape[0]
    if N == 0:
        return target_image.copy()

    if source_embeddings.shape[1] != 512:
        raise ValueError("source_embeddings must be (N, 512)")
    if target_image.ndim != 3 or target_image.shape[2] != 3:
        raise ValueError("target_image must be (H, W, 3) UINT8")

    if target_bboxes.ndim == 1:
        target_bboxes = target_bboxes.reshape(1, -1)
    if target_keypoints.ndim == 2:
        target_keypoints = target_keypoints.reshape(1, 5, 2)
    if target_bboxes.shape[0] != N or target_keypoints.shape[0] != N:
        raise ValueError("target_bboxes and target_keypoints must have same batch size N as source_embeddings")

    # Triton config has max_batch_size: 16, so we must prepend batch dim to every input.
    # Shapes sent: (batch=1, ...) for single-frame request.
    source_emb_batch = np.expand_dims(source_embeddings, axis=0).astype(np.float32)   # (1, N, 512)
    target_image_batch = np.expand_dims(target_image, axis=0).astype(np.uint8)       # (1, H, W, 3)
    target_bboxes_batch = np.expand_dims(target_bboxes, axis=0).astype(np.float32)   # (1, N, 5)
    target_keypoints_batch = np.expand_dims(target_keypoints, axis=0).astype(np.float32)  # (1, N, 5, 2)

    client = grpc_client.InferenceServerClient(url=TRITON_PERFORM_FACESWAP_URL, verbose=False)
    inputs = [
        grpc_client.InferInput("source_embeddings", source_emb_batch.shape, "FP32"),
        grpc_client.InferInput("target_images", target_image_batch.shape, "UINT8"),
        grpc_client.InferInput("target_bboxes", target_bboxes_batch.shape, "FP32"),
        grpc_client.InferInput("target_keypoints", target_keypoints_batch.shape, "FP32"),
    ]
    inputs[0].set_data_from_numpy(source_emb_batch)
    inputs[1].set_data_from_numpy(target_image_batch)
    inputs[2].set_data_from_numpy(target_bboxes_batch)
    inputs[3].set_data_from_numpy(target_keypoints_batch)
    outputs = [grpc_client.InferRequestedOutput("enhanced_images")]
    t0 = time.perf_counter()
    result = client.infer(model_name=MODEL_PERFORM_FACESWAP, inputs=inputs, outputs=outputs)
    model_round_trip_sec = time.perf_counter() - t0
    print(f"[TIMING MODEL] time to send request to model and get response back: {model_round_trip_sec:.3f}s (single frame)")
    out = result.as_numpy("enhanced_images")
    if out.ndim == 4:
        out = out[0]
    return out


def infer_perform_faceswap_batch(batch_inputs):
    """
    Run perform_faceswap on up to 16 frames in one Triton request.
    :param batch_inputs: list of (source_embeddings, target_image, target_bboxes, target_keypoints)
                         each same as single-frame API; N can vary per frame (padded to MAX_FACES_PER_FRAME).
    :return: list of (H, W, 3) UINT8 enhanced frames in same order.
    """
    if not batch_inputs:
        return []
    if len(batch_inputs) > BATCH_SIZE:
        raise ValueError(f"perform_faceswap batch supports at most {BATCH_SIZE} frames, got {len(batch_inputs)}")

    ref_h, ref_w = batch_inputs[0][1].shape[:2]
    for _, frame, _, _ in batch_inputs:
        if frame.shape[0] != ref_h or frame.shape[1] != ref_w:
            raise ValueError("all target_image frames must have same (H, W)")

    source_list = []
    bbox_list = []
    kp_list = []
    image_list = []
    for source_embeddings, target_image, target_bboxes, target_keypoints in batch_inputs:
        source_embeddings = np.asarray(source_embeddings, dtype=np.float32)
        target_image = np.asarray(target_image, dtype=np.uint8)
        target_bboxes = np.asarray(target_bboxes, dtype=np.float32)
        target_keypoints = np.asarray(target_keypoints, dtype=np.float32)
        if source_embeddings.ndim == 1:
            source_embeddings = source_embeddings.reshape(1, -1)
        N = source_embeddings.shape[0]
        if N == 0:
            # no faces: pad with zeros so model gets valid input
            source_embeddings = np.zeros((1, 512), dtype=np.float32)
            target_bboxes = np.zeros((1, 5), dtype=np.float32)
            target_keypoints = np.zeros((1, 5, 2), dtype=np.float32)
            N = 1
        if N > MAX_FACES_PER_FRAME:
            source_embeddings = source_embeddings[:MAX_FACES_PER_FRAME]
            target_bboxes = target_bboxes[:MAX_FACES_PER_FRAME]
            target_keypoints = target_keypoints[:MAX_FACES_PER_FRAME]
            N = MAX_FACES_PER_FRAME
        # pad to MAX_FACES_PER_FRAME
        pad = MAX_FACES_PER_FRAME - N
        if pad > 0:
            source_embeddings = np.vstack([
                source_embeddings,
                np.zeros((pad, 512), dtype=np.float32),
            ])
            target_bboxes = np.vstack([
                target_bboxes,
                np.zeros((pad, 5), dtype=np.float32),
            ])
            target_keypoints = np.vstack([
                target_keypoints,
                np.zeros((pad, 5, 2), dtype=np.float32),
            ])
        source_list.append(source_embeddings)
        bbox_list.append(target_bboxes)
        kp_list.append(target_keypoints)
        image_list.append(target_image)

    source_batch = np.stack(source_list, axis=0).astype(np.float32)   # (B, MAX_FACES, 512)
    image_batch = np.stack(image_list, axis=0).astype(np.uint8)        # (B, H, W, 3)
    bbox_batch = np.stack(bbox_list, axis=0).astype(np.float32)        # (B, MAX_FACES, 5)
    kp_batch = np.stack(kp_list, axis=0).astype(np.float32)           # (B, MAX_FACES, 5, 2)

    client = grpc_client.InferenceServerClient(url=TRITON_PERFORM_FACESWAP_URL, verbose=False)
    inputs = [
        grpc_client.InferInput("source_embeddings", source_batch.shape, "FP32"),
        grpc_client.InferInput("target_images", image_batch.shape, "UINT8"),
        grpc_client.InferInput("target_bboxes", bbox_batch.shape, "FP32"),
        grpc_client.InferInput("target_keypoints", kp_batch.shape, "FP32"),
    ]
    inputs[0].set_data_from_numpy(source_batch)
    inputs[1].set_data_from_numpy(image_batch)
    inputs[2].set_data_from_numpy(bbox_batch)
    inputs[3].set_data_from_numpy(kp_batch)
    outputs = [grpc_client.InferRequestedOutput("enhanced_images")]
    t0 = time.perf_counter()
    result = client.infer(model_name=MODEL_PERFORM_FACESWAP, inputs=inputs, outputs=outputs)
    model_round_trip_sec = time.perf_counter() - t0
    print(f"[TIMING MODEL] time to send request to model and get response back: {model_round_trip_sec:.3f}s (batch_size={len(batch_inputs)})")
    out = result.as_numpy("enhanced_images")  # (B, H, W, 3)
    if out.ndim == 3:
        out = np.expand_dims(out, 0)
    return [out[i] for i in range(len(batch_inputs))]
