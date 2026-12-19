"""
Spectrogram classifiers (judges, downstream models, CAS models).

A checkpoint is self-describing: it stores arch, normalisation mode, class count, the run id
and git SHA. load_classifier() refuses a checkpoint without them.
"""
import timm
import torch
import torch.nn as nn

ARCHS = {
    "effv2s": "tf_efficientnetv2_s.in21k_ft_in1k",   # published InsectSet459 baseline backbone
    "convnext_t": "convnext_tiny.fb_in22k_ft_in1k",   # second architecture family (judge J2)
    "resnet50d": "resnet50d.ra2_in1k",
}


class Classifier(nn.Module):
    def __init__(self, arch: str = "effv2s", num_classes: int = 459, pretrained: bool = True,
                 drop_rate: float = 0.2):
        super().__init__()
        self.arch = arch
        self.backbone = timm.create_model(ARCHS[arch], pretrained=pretrained, in_chans=1,
                                          num_classes=num_classes, drop_rate=drop_rate)

    def forward(self, x):
        return self.backbone(x)

    def features(self, x):
        return self.backbone.forward_head(self.backbone.forward_features(x), pre_logits=True)

    def head(self) -> nn.Module:
        return self.backbone.get_classifier()


def save_classifier(path: str, model: Classifier, norm_mode: str, run_id: str, git_sha: str,
                    extra: dict | None = None) -> None:
    torch.save({"state_dict": model.state_dict(), "arch": model.arch, "norm_mode": norm_mode,
                "num_classes": model.backbone.num_classes, "run_id": run_id, "git_sha": git_sha,
                **(extra or {})}, path)


def load_classifier(path: str, device) -> tuple[Classifier, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    for k in ("arch", "norm_mode", "num_classes", "run_id"):
        if k not in ck:
            raise ValueError(f"{path}: not a v2 classifier checkpoint (missing '{k}')")
    m = Classifier(ck["arch"], ck["num_classes"], pretrained=False)
    m.load_state_dict(ck["state_dict"])
    return m.to(device).eval(), {k: v for k, v in ck.items() if k != "state_dict"}
