"""Minimal stand-in for `mmcv`, used ONLY while importing Metric3D through torch.hub.

Metric3D's mono/utils/comm.py does `from mmcv.utils import collect_env` at import time, for
environment logging that inference never calls. Real mmcv needs a CUDA build (no nvcc here).
Everything else Metric3D needs comes from mmengine.
"""
