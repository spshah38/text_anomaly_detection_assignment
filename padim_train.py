import os
import csv
import argparse
from glob import glob

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet18, wide_resnet50_2

import easyocr

# IMPORTANT: use non-interactive backend for saving figures
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# -------------------------
# Helpers
# -------------------------
def valid_images_in(folder):
    valid_ext = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
    return [p for p in glob(os.path.join(folder, "*")) if p.lower().endswith(valid_ext)]

def normalize01(a):
    a = a.astype(np.float32)
    return (a - a.min()) / (a.max() - a.min() + 1e-8)

def image_score_from_heatmap(hm, q=0.99):
    return float(np.quantile(hm, q))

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
# ✅ Preprocess: resize -> EasyOCR -> outside white (NO BINARIZATION)
# -------------------------
def preprocess_ocr_whitebg_from_raw(img_path, reader, img_size=128, dilate_ks=7, allowlist=None):
    gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None

    gray = cv2.resize(gray, (img_size, img_size), interpolation=cv2.INTER_AREA)

    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    results = reader.readtext(rgb, detail=1, paragraph=False, allowlist=allowlist)

    mask = np.zeros((img_size, img_size), dtype=np.uint8)
    for (bbox, text, conf) in results:
        pts = np.array(bbox, dtype=np.int32)
        cv2.fillPoly(mask, [pts], 255)

    if mask.sum() == 0:
        return gray

    if dilate_ks and dilate_ks > 0:
        k = np.ones((dilate_ks, dilate_ks), np.uint8)
        mask = cv2.dilate(mask, k, iterations=1)

    out = np.full_like(gray, 255)
    out[mask == 255] = gray[mask == 255]
    return out


def cached_preprocess(img_path, cache_dir, split_name, reader, img_size, dilate_ks, allowlist):
    os.makedirs(os.path.join(cache_dir, split_name), exist_ok=True)
    base = os.path.splitext(os.path.basename(img_path))[0]
    out_path = os.path.join(cache_dir, split_name, f"{base}_pre.png")

    if os.path.exists(out_path):
        pre = cv2.imread(out_path, cv2.IMREAD_GRAYSCALE)
        return pre, out_path

    pre = preprocess_ocr_whitebg_from_raw(
        img_path, reader, img_size=img_size, dilate_ks=dilate_ks, allowlist=allowlist
    )
    if pre is None:
        return None, None
    cv2.imwrite(out_path, pre)
    return pre, out_path


# -------------------------
# Dataset returning ImageNet-normalized 3ch tensor + paths
# -------------------------
class PreprocessedFolder(Dataset):
    def __init__(self, paths, cache_dir, split_name, reader, img_size=128, dilate_ks=7, allowlist=None):
        self.paths = paths
        self.cache_dir = cache_dir
        self.split_name = split_name
        self.reader = reader
        self.img_size = img_size
        self.dilate_ks = dilate_ks
        self.allowlist = allowlist

        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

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

        x = torch.from_numpy(pre).float() / 255.0
        x = x.unsqueeze(0).repeat(3, 1, 1)
        x = (x - self.mean) / self.std

        return x, p, pre_path


# -------------------------
# PaDiM embedding concat (classic)
# -------------------------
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


def build_model(arch, device):
    if arch == "resnet18":
        model = resnet18(pretrained=True, progress=True).to(device).eval()
        t_d = 448
        d_default = 200
    elif arch == "wide_resnet50_2":
        model = wide_resnet50_2(pretrained=True, progress=True).to(device).eval()
        t_d = 1792
        d_default = 300
    else:
        raise ValueError("arch must be resnet18 or wide_resnet50_2")
    return model, t_d, d_default


def register_hooks(model):
    outputs = []

    def hook(_m, _inp, out):
        outputs.append(out)

    h1 = model.layer1[-1].register_forward_hook(hook)
    h2 = model.layer2[-1].register_forward_hook(hook)
    h3 = model.layer3[-1].register_forward_hook(hook)
    return outputs, (h1, h2, h3)


def fit_padim_stats(train_loader, model, outputs_list, idx, eps=0.001):
    sum_x, sum_xx, N_total = None, None, 0
    H = W = None

    for xb, _, _ in train_loader:
        xb = xb.to(next(model.parameters()).device)
        with torch.no_grad():
            _ = model(xb)

        f1, f2, f3 = outputs_list[0], outputs_list[1], outputs_list[2]
        outputs_list.clear()

        emb = embedding_concat(embedding_concat(f1, f2), f3)
        emb = torch.index_select(emb, 1, idx.to(emb.device))  # (B,D,H,W)

        B, D, H, W = emb.shape
        P = H * W
        emb = emb.reshape(B, D, P).detach().cpu()

        if sum_x is None:
            sum_x = torch.zeros((D, P), dtype=torch.float32)
            sum_xx = torch.zeros((D, D, P), dtype=torch.float32)

        sum_x += emb.sum(dim=0)
        sum_xx += torch.einsum("bdp,bep->dep", emb, emb)
        N_total += B

    mu = sum_x / max(1, N_total)
    Exx = sum_xx / max(1, N_total)
    cov = Exx - torch.einsum("dp,ep->dep", mu, mu)

    D = cov.shape[0]
    eye = torch.eye(D, dtype=torch.float32).unsqueeze(-1)
    cov = cov + eps * eye

    cov_p = cov.permute(2, 0, 1).contiguous()  # (P,D,D)
    L = torch.linalg.cholesky(cov_p)
    inv_cov_p = torch.cholesky_inverse(L)
    inv_cov = inv_cov_p.permute(1, 2, 0).contiguous()  # (D,D,P)

    return mu, inv_cov, H, W, N_total


def batch_anomaly_maps(xb, model, outputs_list, idx, mu, inv_cov, H, W, img_size=128, blur_sigma=0.0):
    device = next(model.parameters()).device
    xb = xb.to(device)

    with torch.no_grad():
        _ = model(xb)

    f1, f2, f3 = outputs_list[0], outputs_list[1], outputs_list[2]
    outputs_list.clear()

    emb = embedding_concat(embedding_concat(f1, f2), f3)
    emb = torch.index_select(emb, 1, idx.to(device))  # (B,D,H,W)

    B, D, H_, W_ = emb.shape
    P = H * W
    emb = emb.reshape(B, D, P).detach().cpu()

    delta = emb - mu.unsqueeze(0)
    dist2 = torch.einsum("bdp,dep,bep->bp", delta, inv_cov, delta).clamp_min(0.0)
    dist = torch.sqrt(dist2 + 1e-12).reshape(B, H, W).numpy().astype(np.float32)

    maps = []
    for i in range(B):
        hm = cv2.resize(dist[i], (img_size, img_size), interpolation=cv2.INTER_CUBIC)
        if blur_sigma and blur_sigma > 0:
            hm = cv2.GaussianBlur(hm, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)
        maps.append(hm.astype(np.float32))
    return maps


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
# ✅ Save matplotlib panel
# -------------------------
def save_panel_figure(pre_u8, hm, mask_u8, pred_label, score, thr, out_path):
    """
    4 panels:
      1) Preprocessed (grayscale)
      2) Heatmap overlay
      3) Mask
      4) Segmented anomaly-only (blank if GOOD)
    """
    pre_rgb = cv2.cvtColor(pre_u8, cv2.COLOR_GRAY2RGB)

    hm01 = normalize01(hm)
    hm_u8 = (hm01 * 255).astype(np.uint8)
    hm_color = cv2.applyColorMap(hm_u8, cv2.COLORMAP_JET)
    heat_overlay = cv2.addWeighted(pre_rgb, 0.55, hm_color, 0.45, 0)

    # segmented anomaly-only
    if pred_label == "GOOD":
        seg = np.full_like(pre_u8, 255)
    else:
        seg = np.full_like(pre_u8, 255)
        seg[mask_u8 == 255] = pre_u8[mask_u8 == 255]
    seg_rgb = cv2.cvtColor(seg, cv2.COLOR_GRAY2RGB)

    # Convert BGR->RGB for matplotlib where needed
    heat_overlay_rgb = cv2.cvtColor(heat_overlay, cv2.COLOR_BGR2RGB)

    fig = plt.figure(figsize=(16, 4))
    fig.suptitle(f"Pred: {pred_label}  | score={score:.6f}  thr={thr:.6f}", fontsize=12)

    ax1 = plt.subplot(1, 4, 1)
    ax1.set_title("Preprocessed")
    ax1.imshow(pre_u8, cmap="gray")
    ax1.axis("off")

    ax2 = plt.subplot(1, 4, 2)
    ax2.set_title("Heatmap overlay")
    ax2.imshow(heat_overlay_rgb)
    ax2.axis("off")

    ax3 = plt.subplot(1, 4, 3)
    ax3.set_title("Mask")
    ax3.imshow(mask_u8, cmap="gray")
    ax3.axis("off")

    ax4 = plt.subplot(1, 4, 4)
    ax4.set_title("Segmented anomaly-only")
    ax4.imshow(seg_rgb)
    ax4.axis("off")

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser("PaDiM (OCR ROI white-bg, NO binarization) + results panels")
    ap.add_argument("--good_dir", required=True)
    ap.add_argument("--test_dir", required=True)  # with good/ bad/
    ap.add_argument("--out_dir", default="./padim_run_nobinar")

    ap.add_argument("--arch", choices=["resnet18", "wide_resnet50_2"], default="resnet18")
    ap.add_argument("--D", type=int, default=None)
    ap.add_argument("--eps", type=float, default=0.001)

    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--num_workers", type=int, default=0)  # mac safe
    ap.add_argument("--img_size", type=int, default=128)

    ap.add_argument("--dilate_ks", type=int, default=7)
    ap.add_argument("--allowlist", default="0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")

    ap.add_argument("--calib_percentile", type=float, default=90.0)
    ap.add_argument("--score_q", type=float, default=0.99)

    ap.add_argument("--blur_sigma", type=float, default=0.0)
    ap.add_argument("--mask_method", choices=["otsu", "fixed"], default="otsu")
    ap.add_argument("--mask_thr", type=float, default=0.35)
    ap.add_argument("--morph_ks", type=int, default=5)

    ap.add_argument("--reuse_stats", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")
    print("Device:", device)

    allowlist = args.allowlist if args.allowlist != "" else None
    reader = easyocr.Reader(['en'], gpu=torch.cuda.is_available())

    os.makedirs(args.out_dir, exist_ok=True)

    cache_dir   = os.path.join(args.out_dir, "preprocessed_cache")
    pre_out     = os.path.join(args.out_dir, "preprocessed")
    hm_out      = os.path.join(args.out_dir, "heatmap")
    mask_out    = os.path.join(args.out_dir, "mask")
    results_out = os.path.join(args.out_dir, "results")

    for d in [cache_dir, pre_out, hm_out, mask_out, results_out]:
        os.makedirs(os.path.join(d, "good"), exist_ok=True)
        os.makedirs(os.path.join(d, "bad"), exist_ok=True)

    train_good = valid_images_in(args.good_dir)
    test_good = valid_images_in(os.path.join(args.test_dir, "good"))
    test_bad  = valid_images_in(os.path.join(args.test_dir, "bad"))

    if len(train_good) == 0:
        raise RuntimeError("No images found in --good_dir")
    if len(test_good) == 0 or len(test_bad) == 0:
        raise RuntimeError("--test_dir must contain good/ and bad/ subfolders with images")

    train_ds = PreprocessedFolder(train_good, cache_dir, "good", reader,
                                  img_size=args.img_size, dilate_ks=args.dilate_ks, allowlist=allowlist)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False,
                          num_workers=args.num_workers, pin_memory=False)

    model, t_d, d_default = build_model(args.arch, device)
    D = args.D if args.D is not None else d_default
    torch.manual_seed(1024)
    idx = torch.randperm(t_d)[:D].cpu()

    outputs_list, hooks = register_hooks(model)
    stats_path = os.path.join(args.out_dir, "padim_stats.pt")

    if args.reuse_stats and os.path.exists(stats_path):
        ck = torch.load(stats_path, map_location="cpu")
        mu, inv_cov, H, W = ck["mu"], ck["inv_cov"], ck["H"], ck["W"]
        print("Loaded stats:", stats_path)
    else:
        print("\n[1/3] Fitting PaDiM stats on GOOD...")
        mu, inv_cov, H, W, N = fit_padim_stats(train_dl, model, outputs_list, idx, eps=args.eps)
        torch.save({"mu": mu, "inv_cov": inv_cov, "H": H, "W": W, "arch": args.arch, "D": D}, stats_path)
        print("Saved:", stats_path)
        print(f"Used {N} images | fmap {H}x{W} | D={D}")

    # [2/3] threshold calibration from GOOD
    print("\n[2/3] Calibrating threshold from GOOD scores...")
    calib_scores = []
    calib_ds = PreprocessedFolder(test_good, cache_dir, "good", reader,
                                  img_size=args.img_size, dilate_ks=args.dilate_ks, allowlist=allowlist)
    calib_dl = DataLoader(calib_ds, batch_size=args.batch_size, shuffle=False,
                          num_workers=args.num_workers, pin_memory=False)

    for xb, _, _ in calib_dl:
        maps = batch_anomaly_maps(xb, model, outputs_list, idx, mu, inv_cov, H, W,
                                  img_size=args.img_size, blur_sigma=args.blur_sigma)
        for hm in maps:
            calib_scores.append(image_score_from_heatmap(hm, q=args.score_q))

    thr = float(np.percentile(np.array(calib_scores, dtype=np.float32), args.calib_percentile))
    print(f"Threshold = p{args.calib_percentile} of GOOD scores = {thr:.6f}")
    with open(os.path.join(args.out_dir, "threshold.txt"), "w") as f:
        f.write(f"{thr}\n")

    # [3/3] evaluate + save outputs + save matplotlib panels
    print("\n[3/3] Evaluating + saving preprocessed/heatmap/mask/results panels...")
    saved_rows = [["path", "split", "y_true", "y_pred", "score"]]
    y_true, y_pred = [], []

    def run_split(paths, split, true_label):
        ds = PreprocessedFolder(paths, cache_dir, split, reader,
                                img_size=args.img_size, dilate_ks=args.dilate_ks, allowlist=allowlist)
        dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=False)

        for xb, orig_path, pre_path in dl:
            maps = batch_anomaly_maps(xb, model, outputs_list, idx, mu, inv_cov, H, W,
                                      img_size=args.img_size, blur_sigma=args.blur_sigma)

            for i, hm in enumerate(maps):
                p = orig_path[i]
                base = os.path.splitext(os.path.basename(p))[0]

                pre_img = cv2.imread(pre_path[i], cv2.IMREAD_GRAYSCALE) if pre_path[i] else None
                if pre_img is None:
                    pre_img = np.full((args.img_size, args.img_size), 255, dtype=np.uint8)

                # save preprocessed
                cv2.imwrite(os.path.join(pre_out, split, f"{base}_pre.png"), pre_img)

                # score + pred
                score = image_score_from_heatmap(hm, q=args.score_q)
                pred = 1 if score > thr else 0
                pred_label = "BAD" if pred == 1 else "GOOD"

                y_true.append(true_label)
                y_pred.append(pred)
                saved_rows.append([p, split, true_label, pred, float(score)])

                # heatmap (color)
                hm01 = normalize01(hm)
                hm_u8 = (hm01 * 255).astype(np.uint8)
                hm_color = cv2.applyColorMap(hm_u8, cv2.COLORMAP_JET)
                cv2.imwrite(os.path.join(hm_out, split, f"{base}_hm.png"), hm_color)

                # mask
                _, m = heatmap_to_mask(hm, method=args.mask_method, fixed_thr=args.mask_thr, morph_ks=args.morph_ks)
                cv2.imwrite(os.path.join(mask_out, split, f"{base}_mask.png"), m)

                # ✅ save matplotlib panel
                panel_path = os.path.join(results_out, split, f"{base}_panel.png")
                save_panel_figure(pre_img, hm, m, pred_label, score, thr, panel_path)

    run_split(test_good, "good", 0)
    run_split(test_bad,  "bad",  1)

    acc, tp, tn, fp, fn, prec, rec, f1 = compute_metrics(y_true, y_pred)
    print("\n=== RESULTS (PaDiM) ===")
    print(f"Accuracy: {acc:.4f}")
    print(f"Confusion Matrix (bad=positive): TP={tp}  TN={tn}  FP={fp}  FN={fn}")
    print(f"Precision(bad): {prec:.4f}")
    print(f"Recall(bad):    {rec:.4f}")
    print(f"F1(bad):        {f1:.4f}")

    # save CSV
    csv_path = os.path.join(args.out_dir, "scores.csv")
    with open(csv_path, "w", newline="") as f:
        csv.writer(f).writerows(saved_rows)

    print("\nSaved outputs to:", args.out_dir)
    print(" - preprocessed_cache/{good,bad}")
    print(" - preprocessed/{good,bad}")
    print(" - heatmap/{good,bad}")
    print(" - mask/{good,bad}")
    print(" - results/{good,bad}  (matplotlib panels)")

    for h in hooks:
        h.remove()


if __name__ == "__main__":
    main()
