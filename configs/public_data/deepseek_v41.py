"""Public single-H200 full SGD recipe with writable BF16 expert and Engram weights."""
_base_ = ["../deepseek_v41/train_offload.py"]
work_dir = "work_dirs/public_data/deepseek_v41"
