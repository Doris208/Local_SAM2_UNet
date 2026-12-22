"""Dense ViT-L subset from https://github.com/facebookresearch/dinov2
at 7764ea0f912e53c92e82eb78a2a1631e92725fc8 (Meta, Apache-2.0, see LICENSE).

Local changes: use package-relative imports, dense Block with native Attention
(PyTorch SDPA), postponed annotations in attention.py. Omitted xFormers,
nested/list inputs, causal blocks, SwiGLU and other model sizes. The hub
constructor defaults are supplied by DINOv2UNet.py, with no Hub access.
"""
