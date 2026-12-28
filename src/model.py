"""MobileNetV2 transfer-learning model + Grad-CAM.

The ImageNet-pretrained MobileNetV2 backbone is frozen and used as a
feature extractor (1280-d pooled features); a multinomial logistic-regression
head is trained on top. MobileNetV2 (~3.5M parameters) keeps the whole
pipeline trainable on CPU, which is the point of this baseline: I wanted an
honest, reproducible starting point before reaching for fine-tuning.
Grad-CAM is computed on the final convolutional block against the trained
head, so saliency reflects the exact classifier being evaluated.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMG_SIZE = 224


def build_backbone() -> nn.Module:
    weights = models.MobileNet_V2_Weights.IMAGENET1K_V1
    net = models.mobilenet_v2(weights=weights)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def eval_transform():
    return transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


@torch.no_grad()
def extract_features(net, images, batch_size=32, flip=False):
    """Pooled 1280-d features for a list of PIL images.

    ``flip=True`` extracts features of horizontally flipped copies, which is
    how I apply flip augmentation without storing augmented images.
    """
    tf = eval_transform()
    feats = []
    for i in range(0, len(images), batch_size):
        batch = []
        for img in images[i : i + batch_size]:
            im = img.convert("RGB")
            if flip:
                im = im.transpose(Image.FLIP_LEFT_RIGHT)
            batch.append(tf(im))
        x = torch.stack(batch)
        f = net.features(x)
        f = nn.functional.adaptive_avg_pool2d(f, 1).flatten(1)
        feats.append(f.numpy())
    return np.concatenate(feats)


class GradCAM:
    """Grad-CAM on MobileNetV2's last conv block for a linear multiclass head."""

    def __init__(self, net, head_weight: np.ndarray, head_bias: np.ndarray):
        """head_weight: (n_classes, 1280), head_bias: (n_classes,)."""
        self.net = net
        self.target_layer = net.features[-1]
        self.head = nn.Linear(head_weight.shape[1], head_weight.shape[0])
        with torch.no_grad():
            self.head.weight.copy_(torch.tensor(head_weight, dtype=torch.float32))
            self.head.bias.copy_(torch.tensor(head_bias, dtype=torch.float32))
        self.activations = None
        self.gradients = None
        self.target_layer.register_forward_hook(self._fwd)
        self.target_layer.register_full_backward_hook(self._bwd)

    def _fwd(self, module, inputs, output):
        self.activations = output

    def _bwd(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def __call__(self, image: Image.Image, class_idx: int | None = None):
        """Return (class probabilities, CAM upsampled to image size, class used).

        The CAM is for ``class_idx`` (default: the predicted class).
        """
        img = image.convert("RGB")
        x = eval_transform()(img).unsqueeze(0)
        # Need gradients w.r.t. activations even though the backbone is frozen.
        for p in self.net.parameters():
            p.requires_grad_(True)
        self.net.zero_grad()
        feats = self.net.features(x)
        pooled = nn.functional.adaptive_avg_pool2d(feats, 1).flatten(1)
        logits = self.head(pooled)
        probs = torch.softmax(logits, dim=1)[0].detach().numpy()
        if class_idx is None:
            class_idx = int(np.argmax(probs))
        logits[0, class_idx].backward()
        for p in self.net.parameters():
            p.requires_grad_(False)

        acts = self.activations[0].detach()   # C x h x w
        grads = self.gradients[0].detach()    # C x h x w
        weights = grads.mean(dim=(1, 2))      # C
        cam = torch.relu((weights[:, None, None] * acts).sum(0)).numpy()
        if cam.max() > 0:
            cam = cam / cam.max()
        cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize(
            img.size, Image.BILINEAR
        )
        return probs, np.asarray(cam_img) / 255.0, class_idx
