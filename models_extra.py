import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet34, ResNet34_Weights
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn,
    FasterRCNN_ResNet50_FPN_Weights,
    retinanet_resnet50_fpn_v2,
    RetinaNet_ResNet50_FPN_V2_Weights,
)
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

# ============================================================
# CẤU HÌNH DETECTION (Faster R-CNN)
# ============================================================
DETECT_NUM_CLASSES = 2          # background(0) + license_plate(1)
DETECT_IMG_MIN     = 640        # min_size Faster R-CNN
DETECT_IMG_MAX     = 640        # max_size Faster R-CNN

# ============================================================
# CẤU HÌNH OCR (SAR)
# ============================================================
CHARACTERS   = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZĐ "
GO_IDX       = 0                # Token bắt đầu chuỗi
STOP_IDX     = 1                # Token kết thúc / padding
CHAR2IDX     = {ch: i + 2 for i, ch in enumerate(CHARACTERS)}
IDX2CHAR     = {i + 2: ch for i, ch in enumerate(CHARACTERS)}
NUM_CLASSES_OCR = len(CHARACTERS) + 2
MAX_SEQ_LEN  = 20               # Độ dài chuỗi tối đa

# ============================================================
# FASTER R-CNN MODEL
# ============================================================
def build_faster_rcnn_model(num_classes: int = DETECT_NUM_CLASSES) -> nn.Module:
    """
    Khởi tạo Faster R-CNN với ResNet-50 FPN backbone.
    Anchor Generator tùy chỉnh tối ưu cho biển số xe (aspect ratio ngang).
    """
    anchor_sizes  = ((32,), (64,), (128,), (256,), (512,))
    aspect_ratios = ((0.25, 0.5, 1.0),) * len(anchor_sizes)

    custom_anchor_gen = AnchorGenerator(
        sizes=anchor_sizes,
        aspect_ratios=aspect_ratios,
    )

    model = fasterrcnn_resnet50_fpn(
        weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT,
        rpn_anchor_generator=custom_anchor_gen,
        min_size=DETECT_IMG_MIN,
        max_size=DETECT_IMG_MAX,
    )

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    return model


# ============================================================
# RETINANET MODEL
# ============================================================
def build_retinanet_model(num_classes: int) -> nn.Module:
    """
    Khởi tạo RetinaNet FPN V2 giống hệt notebook training fpn-v2.ipynb.
    Checkpoint retinanet_fpn_v2_none_best.pt lưu state_dict trực tiếp (không có key 'model').
    cls_logits.weight shape [27,256,3,3] → 9 anchors × 3 classes → num_classes=3.
    """
    model = retinanet_resnet50_fpn_v2(
        weights=RetinaNet_ResNet50_FPN_V2_Weights.DEFAULT,
    )
    old_head = model.head.classification_head
    in_channels = old_head.conv[0][0].in_channels
    num_anchors = old_head.num_anchors
    from torchvision.models.detection.retinanet import RetinaNetClassificationHead
    model.head.classification_head = RetinaNetClassificationHead(
        in_channels=in_channels,
        num_anchors=num_anchors,
        num_classes=num_classes,
    )
    return model


# ============================================================
# SAR MODEL (Show, Attend and Read)
# ============================================================
class ResNetFeatureExtractor(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        base = resnet34(weights=weights)

        self.conv1   = base.conv1
        self.bn1     = base.bn1
        self.relu    = base.relu
        self.maxpool = base.maxpool
        self.layer1  = base.layer1
        self.layer2  = base.layer2
        self.layer3  = base.layer3
        self.layer4  = base.layer4

        for layer in (self.layer3, self.layer4):
            for module in layer.modules():
                if isinstance(module, nn.Conv2d) and module.stride == (2, 2):
                    module.stride = (1, 1)
                elif isinstance(module, nn.Sequential):
                    for m in module.modules():
                        if isinstance(m, nn.Conv2d) and m.stride == (2, 2):
                            m.stride = (1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x

class SARDecoder(nn.Module):
    def __init__(
        self,
        num_classes: int,
        enc_dim:     int = 512,
        hidden_size: int = 256,
        max_len:     int = MAX_SEQ_LEN,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.hidden_size = hidden_size
        self.max_len     = max_len

        self.embedding = nn.Embedding(num_classes, 256)
        self.rnn_cell  = nn.LSTMCell(enc_dim + 256, hidden_size)

        self.W_f = nn.Linear(enc_dim,     hidden_size, bias=False)
        self.W_h = nn.Linear(hidden_size, hidden_size, bias=False)
        self.V   = nn.Linear(hidden_size, 1,           bias=False)

        self.fc      = nn.Linear(hidden_size, num_classes)
        self.dropout = nn.Dropout(0.2)

    def forward(
        self,
        features:  torch.Tensor,
        targets:   torch.Tensor | None = None,
        is_train:  bool = True,
    ) -> torch.Tensor:
        B, C, H, W = features.shape
        features  = features.view(B, C, -1).permute(0, 2, 1)
        feat_proj = self.W_f(features)

        hx = torch.zeros(B, self.hidden_size, device=features.device)
        cx = torch.zeros(B, self.hidden_size, device=features.device)

        y_prev   = torch.full((B,), GO_IDX, dtype=torch.long, device=features.device)
        outputs  = []
        seq_len  = targets.shape[1] if (is_train and targets is not None) else self.max_len

        for t in range(seq_len):
            hx_proj = self.W_h(hx).unsqueeze(1)
            e       = self.V(torch.tanh(feat_proj + hx_proj)).squeeze(2)
            alpha   = F.softmax(e, dim=1)

            g = torch.bmm(alpha.unsqueeze(1), features).squeeze(1)

            y_emb  = self.embedding(y_prev)
            rnn_in = self.dropout(torch.cat([g, y_emb], dim=1))
            hx, cx = self.rnn_cell(rnn_in, (hx, cx))

            logits = self.fc(self.dropout(hx))
            outputs.append(logits.unsqueeze(1))

            if is_train and targets is not None:
                y_prev = targets[:, t]
            else:
                y_prev = logits.argmax(dim=1)

        return torch.cat(outputs, dim=1)

class SARModel(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        self.encoder = ResNetFeatureExtractor(pretrained=pretrained)
        self.decoder = SARDecoder(num_classes=NUM_CLASSES_OCR)

    def forward(
        self,
        x:       torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> torch.Tensor:
        features = self.encoder(x)
        is_train = targets is not None
        return self.decoder(features, targets, is_train=is_train)

def decode_sar_predictions(logits: torch.Tensor) -> list[str]:
    preds   = logits.argmax(dim=2)
    decoded = []
    for seq in preds:
        text = []
        for idx in seq:
            idx = idx.item()
            if idx == STOP_IDX:
                break
            if idx != GO_IDX:
                text.append(IDX2CHAR.get(idx, ""))
        decoded.append("".join(text))
    return decoded
