import os
import csv
import argparse
from glob import glob

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import easyocr

# non-interactive backend
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# -------------------------
# Basic helpers
# -------------------------
def valid_images_in(folder):
    valid_ext = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
    return [p for p in glob(os.path.join(folder, "*")) if p.lower().endswith(valid_ext)]


def normalize01(a):
    a = a.astype(np.float32)
    return (a - a.min()) / (a.max() - a.min() + 1e-8)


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


# -------------------------
# OCR + preprocessing (same idea as training)
# -------------------------
def preprocess_ocr_white_bin(gray, reader, img_size=128, dilate_ks=7, allowlist=None):
    """
    1) Resize to img_size x img_size
    2) OCR text detection (EasyOCR)
    3) Build union text bbox -> whiten everything outside
    4) Binarize (Otsu) for GAN (0/255)
    """
    gray_resized = cv2.resize(gray, (img_size, img_size), interpolation=cv2.INTER_AREA)

    rgb = cv2.cvtColor(gray_resized, cv2.COLOR_GRAY2RGB)

    results = reader.readtext(
        rgb,
        detail=1,
        paragraph=False,
        allowlist=allowlist
    )

    mask = np.zeros_like(gray_resized, dtype=np.uint8)
    for (bbox, text, conf) in results:
        pts = np.array(bbox, dtype=np.int32)
        cv2.fillPoly(mask, [pts], 255)

    if mask.sum() == 0:
        mask[:, :] = 255

    if dilate_ks and dilate_ks > 0:
        k = np.ones((dilate_ks, dilate_ks), np.uint8)
        mask = cv2.dilate(mask, k, iterations=1)

    white_bg = np.full_like(gray_resized, 255)
    white_bg[mask == 255] = gray_resized[mask == 255]

    _, binary = cv2.threshold(white_bg, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def cached_preprocess(img_path, cache_dir, split_name, reader, img_size, dilate_ks, allowlist):
    os.makedirs(os.path.join(cache_dir, split_name), exist_ok=True)
    base = os.path.splitext(os.path.basename(img_path))[0]
    out_path = os.path.join(cache_dir, split_name, f"{base}_bin.png")

    if os.path.exists(out_path):
        pre = cv2.imread(out_path, cv2.IMREAD_GRAYSCALE)
        return pre, out_path

    gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None, None

    pre = preprocess_ocr_white_bin(
        gray, reader, img_size=img_size, dilate_ks=dilate_ks, allowlist=allowlist
    )
    cv2.imwrite(out_path, pre)
    return pre, out_path


class PreprocessedFolder(Dataset):
    """
    For eval:
      - apply OCR + white-bg + binarization
      - cache into cache_dir/split_name
      - return tensor (for GAN), original path, and preprocessed path
    """
    def __init__(self, paths, cache_dir, split_name, reader,
                 img_size=128, dilate_ks=7, allowlist=None):
        self.paths = paths
        self.cache_dir = cache_dir
        self.split_name = split_name
        self.reader = reader
        self.img_size = img_size
        self.dilate_ks = dilate_ks
        self.allowlist = allowlist

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        p = self.paths[i]
        pre, pre_path = cached_preprocess(
            p, self.cache_dir, self.split_name, self.reader,
            self.img_size, self.dilate_ks, self.allowlist
        )
        if pre is None:
            pre = np.full((self.img_size, self.img_size), 255, dtype=np.uint8)
            pre_path = ""

        # match GAN training normalization: uint8 -> [0,1] -> [-1,1]
        x = torch.from_numpy(pre).float() / 255.0
        x = x.unsqueeze(0)  # (1,H,W)
        x = (x - 0.5) / 0.5

        return x, p, pre_path


# -------------------------
# Heatmap & mask helpers
# -------------------------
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


def save_panel_figure(pre_u8, hm, mask_u8, pred_label, score, thr, out_path):
    """
    4 panels:
      1) Preprocessed (grayscale)
      2) Heatmap overlay (reconstruction error)
      3) Mask
      4) Segmented anomaly-only
    """
    pre_rgb = cv2.cvtColor(pre_u8, cv2.COLOR_GRAY2RGB)

    hm01 = normalize01(hm)
    hm_u8 = (hm01 * 255).astype(np.uint8)
    hm_color = cv2.applyColorMap(hm_u8, cv2.COLORMAP_JET)
    heat_overlay = cv2.addWeighted(pre_rgb, 0.55, hm_color, 0.45, 0)

    if pred_label == "GOOD":
        seg = np.full_like(pre_u8, 255)
    else:
        seg = np.full_like(pre_u8, 255)
        seg[mask_u8 == 255] = pre_u8[mask_u8 == 255]
    seg_rgb = cv2.cvtColor(seg, cv2.COLOR_GRAY2RGB)

    heat_overlay_rgb = cv2.cvtColor(heat_overlay, cv2.COLOR_BGR2RGB)

    fig = plt.figure(figsize=(16, 4))
    fig.suptitle(f"Pred: {pred_label}  | score={score:.6f}  thr={thr:.6f}", fontsize=12)

    ax1 = plt.subplot(1, 4, 1)
    ax1.set_title("Preprocessed")
    ax1.imshow(pre_u8, cmap="gray")
    ax1.axis("off")

    ax2 = plt.subplot(1, 4, 2)
    ax2.set_title("Reconstruction heatmap")
    ax2.imshow(heat_overlay_rgb)
    ax2.axis("off")

    ax3 = plt.subplot(1, 4, 3)
    ax3.set_title("Mask")
    ax3.imshow(mask_u8, cmap="gray")
    ax3.axis("off")

    ax4 = plt.subplot(1, 4, 4)
    ax4.set_title("Segmented anomaly")
    ax4.imshow(seg_rgb)
    ax4.axis("off")

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# -------------------------
# GAN model (same as training)
# -------------------------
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
            conv_block(in_ch, base, bn=False),      # /2
            conv_block(base, base * 2),             # /4
            conv_block(base * 2, base * 4),         # /8
            conv_block(base * 4, base * 8),         # /16
            conv_block(base * 8, z_dim),            # /32
        )

    def forward(self, x):
        return self.net(x)


class Decoder(nn.Module):
    def __init__(self, out_ch=1, z_dim=128, base=64):
        super().__init__()
        self.net = nn.Sequential(
            deconv_block(z_dim, base * 8),          # x2
            deconv_block(base * 8, base * 4),       # x4
            deconv_block(base * 4, base * 2),       # x8
            deconv_block(base * 2, base),           # x16
            nn.ConvTranspose2d(base, out_ch, 4, 2, 1),  # x32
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


# -------------------------
# Reconstruction error heatmaps
# -------------------------
def batch_recon_maps(xb, G, device, img_size=128, blur_sigma=0.0):
    xb = xb.to(device)

    with torch.no_grad():
        x_hat, z, z_hat = G(xb)

    # L1 reconstruction error per pixel in [-1,1] space
    err = torch.abs(x_hat - xb)  # (B,1,H,W)
    B, C, H, W = err.shape
    err = err.squeeze(1).detach().cpu().numpy().astype(np.float32)  # (B,H,W)

    # optionally blur / resize (here H,W already img_size)
    maps = []
    for i in range(B):
        hm = err[i]
        if blur_sigma and blur_sigma > 0:
            hm = cv2.GaussianBlur(hm, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)
        maps.append(hm.astype(np.float32))

    # also return latent scores for classification threshold
    with torch.no_grad():
        ls = latent_score(z, z_hat).detach().cpu().numpy().astype(np.float32)

    return maps, ls


# -------------------------
# Main eval
# -------------------------
def main():
    ap = argparse.ArgumentParser("GANomaly eval (OCR ROI + white-bg + binarization)")
    ap.add_argument("--run_dir", required=True,
                    help="Directory containing best_model.pt and threshold.txt from training")
    ap.add_argument("--test_dir", required=True,
                    help="Root test dir with good/ and bad/ subfolders (RAW images)")
    ap.add_argument("--out_dir", default=None,
                    help="Output dir; default: <run_dir>/gan_eval")

    ap.add_argument("--img_size", type=int, default=128)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--num_workers", type=int, default=0)

    ap.add_argument("--dilate_ks", type=int, default=7)
    ap.add_argument("--allowlist", default="0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")

    ap.add_argument("--blur_sigma", type=float, default=0.0)
    ap.add_argument("--mask_method", choices=["otsu", "fixed"], default="otsu")
    ap.add_argument("--mask_thr", type=float, default=0.35)
    ap.add_argument("--morph_ks", type=int, default=5)

    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")
    print("Device:", device)

    if args.out_dir is None:
        args.out_dir = os.path.join(args.run_dir, "gan_eval")
    os.makedirs(args.out_dir, exist_ok=True)

    # --- load generator + training args ---
    ckpt_path = os.path.join(args.run_dir, "best_model.pt")
    if not os.path.exists(ckpt_path):
        raise RuntimeError(f"best_model.pt not found in {args.run_dir}")

    ck = torch.load(ckpt_path, map_location=device)
    z_dim = ck.get("args", {}).get("z_dim", 128)

    G = Generator(in_ch=1, z_dim=z_dim).to(device)
    G.load_state_dict(ck["G"])
    G.eval()
    print(f"Loaded G from {ckpt_path} (z_dim={z_dim})")

    thr_path = os.path.join(args.run_dir, "threshold.txt")
    if not os.path.exists(thr_path):
        raise RuntimeError(f"threshold.txt not found in {args.run_dir}")
    with open(thr_path, "r") as f:
        thr = float(f.read().strip())
    print(f"Loaded latent threshold: {thr:.6f}")

    # --- EasyOCR reader ---
    allowlist = args.allowlist if args.allowlist != "" else None
    reader = easyocr.Reader(['en'], gpu=torch.cuda.is_available())

    # --- Set up folders ---
    cache_dir   = os.path.join(args.out_dir, "preprocessed_cache")
    pre_out     = os.path.join(args.out_dir, "preprocessed")
    hm_out      = os.path.join(args.out_dir, "heatmap")
    mask_out    = os.path.join(args.out_dir, "mask")
    results_out = os.path.join(args.out_dir, "results")

    for d in [cache_dir, pre_out, hm_out, mask_out, results_out]:
        os.makedirs(os.path.join(d, "good"), exist_ok=True)
        os.makedirs(os.path.join(d, "bad"), exist_ok=True)

    # --- Collect paths ---
    test_good = valid_images_in(os.path.join(args.test_dir, "good"))
    test_bad  = valid_images_in(os.path.join(args.test_dir, "bad"))

    if len(test_good) == 0 or len(test_bad) == 0:
        raise RuntimeError("--test_dir must contain good/ and bad/ subfolders with images")

    print(f"Test GOOD: {len(test_good)} | Test BAD: {len(test_bad)}")

    # --- Evaluate ---
    saved_rows = [["path", "split", "y_true", "y_pred", "score"]]
    y_true, y_pred = [], []

    def run_split(paths, split, true_label):
        ds = PreprocessedFolder(paths, cache_dir, split, reader,
                                img_size=args.img_size, dilate_ks=args.dilate_ks, allowlist=allowlist)
        dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=False)

        for xb, orig_path, pre_path in dl:
            maps, latent_scores = batch_recon_maps(
                xb, G, device, img_size=args.img_size, blur_sigma=args.blur_sigma
            )

            for i, hm in enumerate(maps):
                p = orig_path[i]
                base = os.path.splitext(os.path.basename(p))[0]

                pre_img = cv2.imread(pre_path[i], cv2.IMREAD_GRAYSCALE) if pre_path[i] else None
                if pre_img is None:
                    pre_img = np.full((args.img_size, args.img_size), 255, dtype=np.uint8)

                # save preprocessed
                cv2.imwrite(os.path.join(pre_out, split, f"{base}_pre.png"), pre_img)

                # latent score and prediction
                score = float(latent_scores[i])
                pred = 1 if score > thr else 0
                pred_label = "BAD" if pred == 1 else "GOOD"

                y_true.append(true_label)
                y_pred.append(pred)
                saved_rows.append([p, split, true_label, pred, score])

                # heatmap (color)
                hm01 = normalize01(hm)
                hm_u8 = (hm01 * 255).astype(np.uint8)
                hm_color = cv2.applyColorMap(hm_u8, cv2.COLORMAP_JET)
                cv2.imwrite(os.path.join(hm_out, split, f"{base}_hm.png"), hm_color)

                # mask
                _, m = heatmap_to_mask(hm, method=args.mask_method,
                                       fixed_thr=args.mask_thr, morph_ks=args.morph_ks)
                cv2.imwrite(os.path.join(mask_out, split, f"{base}_mask.png"), m)

                # panel
                panel_path = os.path.join(results_out, split, f"{base}_panel.png")
                save_panel_figure(pre_img, hm, m, pred_label, score, thr, panel_path)

    run_split(test_good, "good", 0)
    run_split(test_bad,  "bad",  1)

    # --- Metrics ---
    acc, tp, tn, fp, fn, prec, rec, f1 = compute_metrics(y_true, y_pred)
    print("\n=== RESULTS (GANomaly) ===")
    print(f"Accuracy: {acc:.4f}")
    print(f"Confusion Matrix (bad=positive): TP={tp}  TN={tn}  FP={fp}  FN={fn}")
    print(f"Precision(bad): {prec:.4f}")
    print(f"Recall(bad):    {rec:.4f}")
    print(f"F1(bad):        {f1:.4f}")

    # --- CSV ---
    csv_path = os.path.join(args.out_dir, "scores.csv")
    with open(csv_path, "w", newline="") as f:
        csv.writer(f).writerows(saved_rows)

    print("\nSaved outputs to:", args.out_dir)
    print(" - preprocessed/{good,bad}")
    print(" - heatmap/{good,bad}")
    print(" - mask/{good,bad}")
    print(" - results/{good,bad} (panels)")
    print(" - scores.csv")


if __name__ == "__main__":
    main()
