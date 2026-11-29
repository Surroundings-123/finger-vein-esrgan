"""统一的 checkpoint 保存/加载工具。

保存格式：{"model_state": OrderedDict, "config": dict}
config 保存模型重建所需的超参数，加载时无需手写网络结构即可还原。
"""
import torch


def save_checkpoint(path, model, config):
    """保存自包含 checkpoint（模型权重 + 重建配置）。"""
    torch.save({"model_state": model.state_dict(), "config": config}, path)


def load_checkpoint(path, device="cpu"):
    """加载 checkpoint，返回 (model_state, config)。"""
    ckpt = torch.load(path, map_location=device)
    return ckpt["model_state"], ckpt["config"]
