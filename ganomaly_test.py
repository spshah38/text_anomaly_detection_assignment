import os
import argparse
from glob import glob

import cv2
import numpy as np
from PIL import Image

import torch
import torch.nn as nn

import easyocr


# ============================================================
# GANomaly Generator (MUST match training definition)
# ============================================================
def conv_block(in_c, out_c, k=4, s=2, p=1, bn=True):
    layers = [nn.Conv2d(in_c, out_c, k, s, p)]
    if bn:
        layers += [nn.BatchNorm2d(out_c)]
    layers += [nn.LeakyReLU(0.2, inplace=True)]
    return nn.Sequential(*layers)

def deconv_block(in_c, out_c, k=4, s=2, p=1, bn=True):
    layers = [nn.ConvTranspose2d(in_c, out_c, k, s, p)]
    if bn:
        layers += [nn.BatchNorm2d(out_c)]
    layers += [nn.ReLU(inplace=True)]
    return nn.Sequential(*layers)

class Encoder(nn.Module):
    def __init__(self, in_ch=1, z_dim=128, base=64):
        super().__init__()
        self.net = nn.Sequential(
            conv_block(in_ch, base, bn=False),
            conv_block(base, base * 2),
            conv_block(base * 2, base * 4),
            conv_block(base * 4, base * 8),
            conv_block(base * 8, z_dim),
        )

    def forward(self, x):
        return self.net(x)

class Decoder(nn.Module):
    def __init__(self, out_ch=1, z_dim=128, base=64):
        super().__init__()
        self.net = nn.Sequential(
            deconv_block(z_dim, base * 8),
            deconv_block(base * 8, base * 4),
            deconv_block(base * 4, base * 2),
            deconv_block(base * 2, base),
            nn.ConvTranspose2d(base, out_ch, 4, 2, 1),
            nn.Tanh()
        )

    def forward(self, z):
        return self.net(z)

class Generator(nn.Module):
    def __init__(self, in_ch=1, z_dim=128):
        super().__init__()
        self.enc1 = Encoder(in_ch=in_ch, z_dim=z_dim)
        self.dec = Decoder(out_ch=in_ch, z_dim=z_dim)
        self.enc2 = Encoder(in_ch=in_ch, z_dim=z_dim)

    def forward(self, x):
        z = self.enc1(x)
        x_hat = self.dec(z)
        z_hat = self.enc2(x_hat)
        return x_hat, z, z_hat

def latent_score(z, z_hat):
    return torch.mean((z - z_hat) ** 2, dim=[1, 2, 3])


# ============================================================
# Preprocess: resize -> otsu -> OCR mask -> outside becomes white
# ============================================================
def preprocess_image_ocr_mask(path, reader, img_size=128, dilate_ks=5, allowlist=None):
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None

    # 1) resize
    gray = cv2.resize(gray, (img_size, img_size), interpolation=cv2.INTER_AREA)

    # 2) otsu binarize
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 3) easyocr on rgb
    rgb = cv2.cvtColor(bw, cv2.COLOR_GRAY2RGB)
    results = reader.readtext(rgb, detail=1, paragraph=False, allowlist=allowlist)

    # 4) build text mask
    mask = np.zeros((img_size, img_size), dtype=np.uint8)
    for (bbox, text, conf) in results:
        pts = np.array(bbox, dtype=np.int32)
        cv2.fillPoly(mask, [pts], 255)

    # if OCR finds nothing, return binarized (don't wipe everything)
    if mask.sum() == 0:
        return bw

    # 5) dilate mask to not cut strokes
    if dilate_ks and dilate_ks > 0:
        k = np.ones((dilate_ks, dilate_ks), np.uint8)
        mask = cv2.dilate(mask, k, iterations=1)

    # 6) outside mask -> white
    out = np.full_like(bw, 255)
    out[mask == 255] = bw[mask == 255]

    return out


# ============================================================
# Heatmap + Mask
# ============================================================
def to_tensor_1ch(img_u8):
    # HxW uint8 -> [1,1,H,W] float in [-1,1]
    x = torch.from_numpy(img_u8).float() / 255.0
    x = (x - 0.5) / 0.5
    return x.unsqueeze(0).unsqueeze(0)

def normalize01(a):
    a = a.astype(np.float32)
    return (a - a.min()) / (a.max() - a.min() + 1e-8)

def make_heatmap(x, x_hat):
    # x, x_hat: [1,1,H,W] in [-1,1]
    res = (x - x_hat).abs().squeeze().detach().cpu().numpy()  # HxW
    return normalize01(res)  # [0,1]

def heatmap_to_mask(hm01, method="otsu", fixed_thr=0.35, morph_ks=5):
    hm_u8 = (hm01 * 255).clip(0, 255).astype(np.uint8)

    if method == "otsu":
        _, m = cv2.threshold(hm_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        thr = int(np.clip(fixed_thr * 255, 0, 255))
        _, m = cv2.threshold(hm_u8, thr, 255, cv2.THRESH_BINARY)

    k = np.ones((morph_ks, morph_ks), np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    return m


# ============================================================
# Metrics
# ============================================================
def compute_metrics(y_true, y_pred):
    y_true = np.array(y_true, dtype=int)  # 0=good, 1=bad
    y_pred = np.array(y_pred, dtype=int)

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    acc = (tp + tn) / max(1, len(y_true))
    prec = tp / max(1, (tp + fp))
    rec = tp / max(1, (tp + fn))
    f1 = 2 * prec * rec / max(1e-12, (prec + rec))
    return acc, tp, tn, fp, fn, prec, rec, f1


# ============================================================
# Main
# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_dir", required=True, help="test/ with good/ and bad/")
    ap.add_argument("--model_path", required=True, help="best_model.pt")
    ap.add_argument("--threshold_path", default=None, help="threshold.txt (optional)")
    ap.add_argument("--threshold", type=float, default=None, help="or pass threshold directly")
    ap.add_argument("--out_dir", default="./test_outputs")
    ap.add_argument("--img_size", type=int, default=128)
    ap.add_argument("--z_dim", type=int, default=128)

    ap.add_argument("--dilate_ks", type=int, default=5, help="OCR mask dilation kernel size")
    ap.add_argument("--allowlist", default="0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz",
                    help="EasyOCR allowlist. Set '' to disable.")

    ap.add_argument("--mask_method", default="otsu", choices=["otsu", "fixed"])
    ap.add_argument("--mask_thr", type=float, default=0.35)
    ap.add_argument("--morph_ks", type=int, default=5)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")
    print("Device:", device)

    # ---- threshold ----
    thr = args.threshold
    if thr is None and args.threshold_path and os.path.exists(args.threshold_path):
        with open(args.threshold_path, "r") as f:
            thr = float(f.read().strip())
    if thr is None:
        raise FileNotFoundError("No threshold. Provide --threshold_path or --threshold <number>.")
    print("Using threshold:", thr)

    # ---- outputs ----
    pre_dir = os.path.join(args.out_dir, "preprocessed")
    hm_dir = os.path.join(args.out_dir, "heatmap")
    mask_dir = os.path.join(args.out_dir, "mask")
    for d in [pre_dir, hm_dir, mask_dir]:
        os.makedirs(os.path.join(d, "good"), exist_ok=True)
        os.makedirs(os.path.join(d, "bad"), exist_ok=True)

    # ---- model ----
    G = Generator(in_ch=1, z_dim=args.z_dim).to(device)
    ckpt = torch.load(args.model_path, map_location=device)
    G.load_state_dict(ckpt["G"])
    G.eval()

    # ---- OCR ----
    use_gpu = torch.cuda.is_available()
    reader = easyocr.Reader(['en'], gpu=use_gpu)
    allowlist = args.allowlist if args.allowlist != "" else None

    valid_ext = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
    good_paths = [p for p in glob(os.path.join(args.test_dir, "good", "*")) if p.lower().endswith(valid_ext)]
    bad_paths  = [p for p in glob(os.path.join(args.test_dir, "bad", "*"))  if p.lower().endswith(valid_ext)]
    if len(good_paths) == 0 or len(bad_paths) == 0:
        raise RuntimeError("test_dir must contain good/ and bad/ subfolders with images.")

    y_true, y_pred = [], []

    def process_one(path, cls_name, true_label):
        base = os.path.splitext(os.path.basename(path))[0]

        # preprocess + save
        pre_u8 = preprocess_image_ocr_mask(
            path, reader, img_size=args.img_size,
            dilate_ks=args.dilate_ks, allowlist=allowlist
        )
        if pre_u8 is None:
            return

        cv2.imwrite(os.path.join(pre_dir, cls_name, f"{base}_pre.png"), pre_u8)

        # inference
        x = to_tensor_1ch(pre_u8).to(device)
        with torch.no_grad():
            x_hat, z, z_hat = G(x)
            score = latent_score(z, z_hat).item()

        pred_bad = 1 if score > thr else 0
        y_true.append(true_label)
        y_pred.append(pred_bad)

        # heatmap + save
        hm01 = make_heatmap(x, x_hat)
        hm_u8 = (hm01 * 255).astype(np.uint8)
        hm_color = cv2.applyColorMap(hm_u8, cv2.COLORMAP_JET)
        cv2.imwrite(os.path.join(hm_dir, cls_name, f"{base}_hm.png"), hm_color)

        # mask + save
        mask = heatmap_to_mask(hm01, method=args.mask_method, fixed_thr=args.mask_thr, morph_ks=args.morph_ks)
        cv2.imwrite(os.path.join(mask_dir, cls_name, f"{base}_mask.png"), mask)

    print(f"Found images: good={len(good_paths)} bad={len(bad_paths)}")
    print("Processing + saving preprocessed/heatmap/mask...")

    for p in good_paths:
        process_one(p, "good", 0)
    for p in bad_paths:
        process_one(p, "bad", 1)

    acc, tp, tn, fp, fn, prec, rec, f1 = compute_metrics(y_true, y_pred)

    print("\n=== RESULTS ===")
    print(f"Accuracy: {acc:.4f}")
    print(f"Confusion Matrix (bad=positive): TP={tp}  TN={tn}  FP={fp}  FN={fn}")
    print(f"Precision(bad): {prec:.4f}")
    print(f"Recall(bad):    {rec:.4f}")
    print(f"F1(bad):        {f1:.4f}")

    print("\nSaved outputs to:", args.out_dir)
    print(" - preprocessed/good, preprocessed/bad")
    print(" - heatmap/good, heatmap/bad")
    print(" - mask/good, mask/bad")


if __name__ == "__main__":
    main()
