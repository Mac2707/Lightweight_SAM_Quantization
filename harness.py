import os, pickle, random, time
import numpy as np, cv2, pandas as pd, onnxruntime as ort
from tqdm import tqdm
from pycocotools import mask as mask_utils
from mobile_sam.utils.transforms import ResizeLongestSide

MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)
_T = ResizeLongestSide(1024)


def preprocess_sam(image):
    """resize longest side to 1024, normalise, zero-pad -> (1,3,1024,1024)"""
    x = (_T.apply_image(image).astype(np.float32) - MEAN) / STD
    h, w = x.shape[:2]
    pad = np.zeros((1024, 1024, 3), np.float32)
    pad[:h, :w] = x
    return pad.transpose(2, 0, 1)[None]


def box_from_mask(m):
    """tight box [x0,y0,x1,y1] around the GT mask"""
    ys, xs = np.where(m)
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], np.float32)


def center_point(m):
    """the mask pixel closest to the mask centroid (the centroid itself if inside)"""
    ys, xs = np.where(m)
    cy, cx = ys.mean(), xs.mean()
    iy, ix = int(round(cy)), int(round(cx))
    if m[iy, ix]:
        return np.array([ix, iy], np.float32)
    k = ((ys - cy) ** 2 + (xs - cx) ** 2).argmin()
    return np.array([xs[k], ys[k]], np.float32)


def iou(a, b):
    a, b = a.astype(bool), b.astype(bool)
    u = np.logical_or(a, b).sum()
    return 1.0 if u == 0 else np.logical_and(a, b).sum() / u


def size_bin(area):  # COCO thresholds
    return "small" if area < 32 ** 2 else "medium" if area < 96 ** 2 else "large"


def make_subset(coco, n=1000, seed=0):
    ids = [i for i in sorted(coco.getImgIds())
           if len(coco.getAnnIds(imgIds=i, iscrowd=False)) > 0]
    random.Random(seed).shuffle(ids)
    return sorted(ids[:n])


def decode(dec, emb, prompt_type, prompt, hw):
    if prompt_type == "box":      # two corner points, labels 2 and 3
        coords = prompt.reshape(1, 2, 2)
        labels = np.array([[2, 3]], np.float32)
    else:                         # one click (label 1) + padding point (label -1)
        coords = np.concatenate([prompt.reshape(1, 2), [[0, 0]]], 0)[None]
        labels = np.array([[1, -1]], np.float32)
    coords = _T.apply_coords(coords.astype(np.float32), hw).astype(np.float32)
    out = dec.run(None, {
        "image_embeddings": emb,
        "point_coords": coords,
        "point_labels": labels,
        "mask_input": np.zeros((1, 1, 256, 256), np.float32),
        "has_mask_input": np.zeros(1, np.float32),
        "orig_im_size": np.array(hw, np.float32),
    })
    return out[0][0, 0] > 0


def evaluate(enc_path, dec_path, coco, img_dir, image_ids, tag, out_dir,
             preprocess=preprocess_sam, threads=2, ckpt_every=50):
    """One IoU per (instance, prompt). Resumable. Writes <tag>.csv and <tag>_masks.pkl"""
    os.makedirs(out_dir, exist_ok=True)
    csv_p, pkl_p = f"{out_dir}/{tag}.csv", f"{out_dir}/{tag}_masks.pkl"
    rows = pd.read_csv(csv_p).to_dict("records") if os.path.exists(csv_p) else []
    masks = pickle.load(open(pkl_p, "rb")) if os.path.exists(pkl_p) else {}
    done = {r["image_id"] for r in rows}

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    enc = ort.InferenceSession(enc_path, so, providers=["CPUExecutionProvider"])
    dec = ort.InferenceSession(dec_path, so, providers=["CPUExecutionProvider"])
    in_name = enc.get_inputs()[0].name

    def save():
        pd.DataFrame(rows).to_csv(csv_p, index=False)
        pickle.dump(masks, open(pkl_p, "wb"))

    t_enc = []
    todo = [i for i in image_ids if i not in done]
    for n, iid in enumerate(tqdm(todo)):
        info = coco.loadImgs(iid)[0]
        img = cv2.cvtColor(cv2.imread(f"{img_dir}/{info['file_name']}"), cv2.COLOR_BGR2RGB)
        hw = img.shape[:2]
        t = time.perf_counter()
        emb = enc.run(None, {in_name: preprocess(img)})[0]
        t_enc.append(time.perf_counter() - t)
        for ann in coco.loadAnns(coco.getAnnIds(imgIds=iid, iscrowd=False)):
            gt = coco.annToMask(ann).astype(bool)
            if gt.sum() == 0:
                continue
            for pt, prompt in (("box", box_from_mask(gt)), ("point", center_point(gt))):
                pred = decode(dec, emb, pt, prompt, hw)
                rows.append(dict(tag=tag, image_id=iid, ann_id=ann["id"], prompt=pt,
                                 area=ann["area"], size_bin=size_bin(ann["area"]),
                                 iou_gt=iou(pred, gt)))
                masks[(ann["id"], pt)] = mask_utils.encode(np.asfortranarray(pred.astype(np.uint8)))
        if (n + 1) % ckpt_every == 0:
            save()
    save()
    if t_enc:
        print(f"median encoder time on this run: {np.median(t_enc):.2f} s/image")
    return pd.DataFrame(rows)


def summarize(df):
    print((df.groupby("prompt").iou_gt.mean() * 100).round(2).to_string(), "\n")
    t = df.groupby(["prompt", "size_bin"]).iou_gt.agg(["mean", "count"])
    t["mean"] = (t["mean"] * 100).round(2)
    print(t.to_string())
