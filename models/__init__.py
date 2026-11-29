"""术视智联 —— 专利复现模型包

包含多篇专利的 PyTorch 网络结构：
- IRCNN / MTCNN  ：静脉识别专利（ZL201910620017.X）
- RRDBNet / VGG   ：视频超分专利（ZL201910707218.3，基于 ESRGAN）
- EyeOcclusionNet：眼部遮挡检测专利（ZL201910343779.X）
- NPCNet          ：鼻咽癌多模态分割专利（ZL202210817199.1）
- VaginaTubeSegNet：阴道管协同分割专利（ZL202411915390.5，可训练核心；
                    专利后处理流水线见根目录 vagina_seg_pipeline.py）
"""
from .ir_cnn import IRCNN
from .mtcnn import MTCNN, PNet, RNet, ONet
from .vein_mtcnn import (
    VeinMTCNN, landmark_relative_matrix,
    extract_relative_matrix, build_templates, match_identity,
)
from .esrgan import RRDBNet, VGGStyleDiscriminator
from .eye_occlusion import EyeOcclusionNet, AttentionLocalizationNet, OcclusionClassifier
from .npc_seg import NPCNet, MultiModalFusion, GloReUnit3D
from .vagina_seg import VaginaTubeSegNet

__all__ = [
    "IRCNN",
    "MTCNN", "PNet", "RNet", "ONet",
    "VeinMTCNN", "landmark_relative_matrix",
    "extract_relative_matrix", "build_templates", "match_identity",
    "RRDBNet", "VGGStyleDiscriminator",
    "EyeOcclusionNet", "AttentionLocalizationNet", "OcclusionClassifier",
    "NPCNet", "MultiModalFusion", "GloReUnit3D",
    "VaginaTubeSegNet",
]
