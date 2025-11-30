import argparse
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

import easyocr
from torchvision.models import resnet18, wide_resnet50_2


# -------------------------
# PaDiM utils
# -------------------------
def build_model(arch, device):
    if arch == "resnet18":
        model = resnet18(pretrained=True, progress=True).to(device).eval()
        t_d = 448
    elif arch == "wide_resnet50_2":
        model = wide_resnet50_2(pretrained=True, progress=True).to(device).eval()
        t_d = 1792
    else:
        raise ValueError("arch must be resnet18 or wide_resnet50_2")
    return model, t_d


def register_hooks(model):
    outputs = []

    def hook(_m, _inp, out):
        outputs.append(out)

    h1 = model.layer1[-1].register_forward_hook(hook)
    h2 = model.layer2[-1].register_forward_hook(hook)
    h3 = model.layer3[-1].register_forward_hook(hook)
    return outputs, (h1, h2, h3)


def embedding_concat(x, y):
    B, C1, H1, W1 = x.size()
    _, C2, H2, W2 = y.size()
    s = int(H1 / H2)

    x_unf = F.unfold(x, kernel_size=s, dilation=1, stride=s)
    x_unf = x_unf.view(B, C1, -1, H2, W2)

    z = torch.zeros(B, C1 + C2, x_unf.size(2), H2, W2, device=x.device, dtype=x.dtype)
    for i in range(x_unf.size(2)):
        z[:, :, i, :, :] = torch.cat((x_unf[:, :, i, :, :], y), dim=1)

    z = z.view(B, -1, H2 * W2)
    z = F.fold(z, kernel_size=s, output_size=(H1, W1), stride=s)
    return z


def normalize01(a):
    a = a.astype(np.float32)
    return (a - a.min()) / (a.max() - a.min() + 1e-8)


def image_score_from_heatmap(hm, q=0.99):
    return float(np.quantile(hm, q))


def heatmap_to_mask(hm, method="otsu", fixed_thr=0.35, morph_ks=5):
    hm01 = normalize01(hm)
    hm_u8 = (hm01 * 255).astype(np.uint8)

    if method == "otsu":
        _, m = cv2.threshold(hm_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        t = int(np.clip(fixed_thr * 255, 0, 255))
        _, m = cv2.threshold(hm_u8, t, 255, cv2.THRESH_BINARY)

    k = np.ones((morph_ks, morph_ks), np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    return hm01, m


# -------------------------
# Preprocess: resize -> EasyOCR -> outside white (NO binarization)
# -------------------------
def preprocess_ocr_whitebg(gray_u8, reader, dilate_ks=7, allowlist=None):
    rgb = cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2RGB)
    results = reader.readtext(rgb, detail=1, paragraph=False, allowlist=allowlist)

    h, w = gray_u8.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    for (bbox, text, conf) in results:
        pts = np.array(bbox, dtype=np.int32)
        cv2.fillPoly(mask, [pts], 255)

    # If OCR finds nothing, keep resized grayscale
    if mask.sum() == 0:
        return gray_u8

    if dilate_ks and dilate_ks > 0:
        k = np.ones((dilate_ks, dilate_ks), np.uint8)
        mask = cv2.dilate(mask, k, iterations=1)

    out = np.full_like(gray_u8, 255)
    out[mask == 255] = gray_u8[mask == 255]
    return out


def to_imagenet_tensor(pre_u8, device):
    x = torch.from_numpy(pre_u8).float() / 255.0
    x = x.unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1)

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    x = (x.to(device) - mean) / std
    return x


def padim_heatmap(pre_u8, stats, model, outputs_list, idx, device, blur_sigma=0.0):
    mu = stats["mu"]            # (D,P) CPU
    inv_cov = stats["inv_cov"]  # (D,D,P) CPU
    H = int(stats["H"])
    W = int(stats["W"])
    P = H * W

    xb = to_imagenet_tensor(pre_u8, device)

    with torch.no_grad():
        _ = model(xb)

    f1, f2, f3 = outputs_list[0], outputs_list[1], outputs_list[2]
    outputs_list.clear()

    emb = embedding_concat(embedding_concat(f1, f2), f3)
    emb = torch.index_select(emb, 1, idx.to(device))  # (1,D,H,W)

    _, D, H_, W_ = emb.shape
    if H_ != H or W_ != W:
        raise RuntimeError(
            f"Feature-map size mismatch. Stats expect {H}x{W}, got {H_}x{W_}. "
            f"Likely img_size mismatch vs the training run."
        )

    emb = emb.reshape(1, D, P).detach().cpu()
    delta = emb - mu.unsqueeze(0)
    dist2 = torch.einsum("bdp,dep,bep->bp", delta, inv_cov, delta).clamp_min(0.0)
    dist = torch.sqrt(dist2 + 1e-12).reshape(H, W).numpy().astype(np.float32)

    img_size = pre_u8.shape[0]
    hm = cv2.resize(dist, (img_size, img_size), interpolation=cv2.INTER_CUBIC)
    if blur_sigma and blur_sigma > 0:
        hm = cv2.GaussianBlur(hm, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)
    return hm


# -------------------------
# Segmentation utilities
# -------------------------
def segment_anomaly_only(pre_u8, mask_u8):
    """Return an image where ONLY anomaly pixels remain; everything else is white."""
    seg = np.full_like(pre_u8, 255)
    seg[mask_u8 == 255] = pre_u8[mask_u8 == 255]
    return seg


def crop_largest_blob(pre_u8, mask_u8, min_area=50):
    """Crop the largest connected component in mask. Returns crop or None."""
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    best = None
    best_area = 0
    for lab in range(1, num):
        x, y, w, h, area = stats[lab]
        if area >= min_area and area > best_area:
            best_area = area
            best = (x, y, w, h)
    if best is None:
        return None
    x, y, w, h = best
    return pre_u8[y:y+h, x:x+w]


# -------------------------
# Main
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--stats_path", required=True)
    ap.add_argument("--threshold_path", required=True)

    ap.add_argument("--dilate_ks", type=int, default=7)
    ap.add_argument("--allowlist", default="0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")

    ap.add_argument("--score_q", type=float, default=0.99)
    ap.add_argument("--blur_sigma", type=float, default=0.0)

    ap.add_argument("--mask_method", choices=["otsu", "fixed"], default="otsu")
    ap.add_argument("--mask_thr", type=float, default=0.35)  # used if fixed
    ap.add_argument("--morph_ks", type=int, default=5)

    ap.add_argument("--min_anom_area", type=int, default=60, help="min pixels for segmentation blob")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")
    print("Device:", device)

    stats = torch.load(args.stats_path, map_location="cpu")
    with open(args.threshold_path, "r") as f:
        threshold = float(f.read().strip())

    arch = stats.get("arch", "resnet18")
    D = int(stats.get("D", 100))

    # Match training img_size implicitly from stats: layer1 fmap ~ img/4
    img_size = int(stats["H"]) * 4

    model, t_d = build_model(arch, device)

    if "idx" in stats:
        idx = torch.tensor(stats["idx"], dtype=torch.long)
    else:
        torch.manual_seed(1024)
        idx = torch.randperm(t_d)[:D].cpu()

    outputs_list, hooks = register_hooks(model)

    allowlist = args.allowlist if args.allowlist != "" else None
    reader = easyocr.Reader(['en'], gpu=torch.cuda.is_available())

    gray = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise RuntimeError(f"Could not read: {args.image}")
    gray = cv2.resize(gray, (img_size, img_size), interpolation=cv2.INTER_AREA)

    pre = preprocess_ocr_whitebg(gray, reader, dilate_ks=args.dilate_ks, allowlist=allowlist)
    hm = padim_heatmap(pre, stats, model, outputs_list, idx, device, blur_sigma=args.blur_sigma)

    score = image_score_from_heatmap(hm, q=args.score_q)
    pred_bad = score > threshold
    label = "BAD" if pred_bad else "GOOD"
    print(f"Pred: {label} | score={score:.6f} | thr={threshold:.6f}")

    # mask
    hm01, mask = heatmap_to_mask(hm, method=args.mask_method, fixed_thr=args.mask_thr, morph_ks=args.morph_ks)

    # Use segmentation only if model says BAD AND mask has a real blob
    seg_img = None
    crop = None
    if pred_bad:
        crop = crop_largest_blob(pre, mask, min_area=args.min_anom_area)
        if crop is not None:
            seg_img = segment_anomaly_only(pre, mask)

    # Visuals
    hm_u8 = (hm01 * 255).astype(np.uint8)
    hm_color = cv2.applyColorMap(hm_u8, cv2.COLORMAP_JET)
    pre_rgb = cv2.cvtColor(pre, cv2.COLOR_GRAY2RGB)
    heat_overlay = cv2.addWeighted(pre_rgb, 0.55, hm_color, 0.45, 0)

    # Plot: Preprocessed | Heat overlay | Mask | Segmented anomaly (or blank)
    plt.figure(figsize=(18, 4))
    plt.suptitle(f"Prediction: {label}   score={score:.6f}   thr={threshold:.6f}", fontsize=12)

    plt.subplot(1, 4, 1)
    plt.title("Preprocessed (OCR ROI)")
    plt.imshow(pre, cmap="gray")
    plt.axis("off")

    plt.subplot(1, 4, 2)
    plt.title("Heatmap overlay")
    plt.imshow(heat_overlay)
    plt.axis("off")

    plt.subplot(1, 4, 3)
    plt.title("Mask")
    plt.imshow(mask, cmap="gray")
    plt.axis("off")

    plt.subplot(1, 4, 4)
    if seg_img is None:
        plt.title("Segmented anomaly")
        blank = np.full_like(pre, 255)
        plt.imshow(blank, cmap="gray")
        plt.text(0.5, 0.5, "No anomaly detected",
                 ha="center", va="center", fontsize=12, color="black",
                 transform=plt.gca().transAxes)
        plt.axis("off")
    else:
        plt.title("Segmented anomaly (only)")
        plt.imshow(seg_img, cmap="gray")
        plt.axis("off")

    plt.tight_layout()
    plt.show()

    # Optional: show the cropped anomaly region if it exists
    if crop is not None:
        plt.figure(figsize=(4, 4))
        plt.title("Largest anomaly crop")
        plt.imshow(crop, cmap="gray")
        plt.axis("off")
        plt.show()

    for h in hooks:
        h.remove()


if __name__ == "__main__":
    main()
