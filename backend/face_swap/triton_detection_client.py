"""
Triton gRPC client for arcface (first endpoint / uploadvideo).
Provides infer_detection_embedding_1_batch as alias for infer_resnetface_python_batch.
"""
from .triton_resnetface_python_client import infer_resnetface_python_batch as _infer_resnetface_python_batch, BATCH_SIZE

__all__ = ["infer_detection_embedding_1_batch", "BATCH_SIZE"]


def infer_detection_embedding_1_batch(frames):
    """
    Call Triton model arcface with a batch of frames. Accepts any number; chunks internally (max 128 per request).
    Alias for infer_resnetface_python_batch (first endpoint: 1 fps preview, background full frames).
    :param frames: list of (H, W, 3) UINT8 numpy arrays; all must have same shape.
    :return: dict with keys bboxes (N, 5), keypoints (N, 5, 2), embeddings (N, 512), batch_indices (N,) int32.
    """
    return _infer_resnetface_python_batch(frames)
