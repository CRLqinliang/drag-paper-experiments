"""固定机位的 mp4 做成频闪图。背景只留一份，各时刻只叠机械臂。

  python strobe.py video.mp4 -o strobe.png --count 8 --alpha 0.28 --end-alpha 0.85
  python strobe.py video.mp4 --bg empty.png -o strobe.png --times 1,3,5,8
  python strobe.py video.mp4 -o strobe.jpg --click

相机不要动、不要变焦。--bg 是一张没有要叠姿态的图，这样最干净。
不给 --bg 时，用整段视频的中值当背景，机械臂不要在同一处停太久。
"""
import argparse
from pathlib import Path

import cv2
import numpy as np


def frame_count(cap):
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    assert n > 1, "视频太短"
    return n


def read_at(cap, i):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
    ok, fr = cap.read()
    assert ok, f"读不到第 {i} 帧"
    return fr


def sample_ids(n, k):
    k = max(1, min(int(k), n))
    ids = np.linspace(0, n - 1, k).astype(int)
    return list(dict.fromkeys(ids.tolist()))


def arm_mask(frame, bg, diff, min_area):
    score = cv2.absdiff(frame, bg).max(axis=2)
    mask = (score >= diff).astype(np.uint8) * 255
    small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    big = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, small)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, big)
    h, w = mask.shape
    flood = mask.copy()
    cv2.floodFill(flood, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 255)
    mask = cv2.bitwise_or(mask, cv2.bitwise_not(flood))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    keep = np.zeros(mask.shape, np.uint8)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            keep[labels == i] = 255
    return keep


def median_bg(cap, n, n_bg):
    frames = [read_at(cap, i) for i in sample_ids(n, n_bg)]
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def mask_of(frame, bg, diff, min_area, max_frac):
    if float(frame.mean()) < 15:
        return None
    mask = arm_mask(frame, bg, diff, min_area)
    if mask.mean() / 255.0 > max_frac:
        return None
    return mask


def pick_ids(cap, bg, n, count, diff, min_area, max_frac):
    good = []
    for i in sample_ids(n, max(count * 4, count)):
        fr = read_at(cap, i)
        if mask_of(fr, bg, diff, min_area, max_frac) is None:
            continue
        good.append(i)
    if len(good) > count:
        good = [good[i] for i in sample_ids(len(good), count)]
    assert good, "没有可用的帧"
    return good


def _paint(canvas, frame, mask, alpha):
    soft = cv2.GaussianBlur(mask, (11, 11), 0).astype(np.float32) / 255.0
    a = (soft * alpha)[..., None]
    return frame.astype(np.float32) * a + canvas * (1.0 - a)


def _draw_edge(image, mask, color=(0, 0, 0), thickness=2):
    m = (mask > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(image, contours, -1, color, thickness, lineType=cv2.LINE_AA)


def _sam_predictor():
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    model = build_sam2(
        "configs/sam2.1/sam2.1_hiera_l.yaml",
        "/home/lqin/Desktop/sam2/checkpoints/sam2.1_hiera_large.pt",
        device="cuda",
    )
    return SAM2ImagePredictor(model)


def _points(fr):
    """机械臂蓝色连杆上的点，以及台面上长凳的点。"""
    b, g, r = [c.astype(np.int16) for c in cv2.split(fr)]
    blue = ((b > r + 18) & (b > 60) & (b > g - 5)).astype(np.uint8) * 255
    n, _, stats, cent = cv2.connectedComponentsWithStats(blue)
    arm = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 250:
            continue
        x, y = cent[i]
        if y > 420 or x > 700:
            continue
        arm.append((stats[i, cv2.CC_STAT_AREA], cent[i]))
    arm.sort(reverse=True)
    arm = [c for _, c in arm[:2]]
    assert arm, "找不到机械臂上的蓝色连杆"
    h, w = fr.shape[:2]
    hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
    yy = np.arange(h)[:, None]
    xx = np.arange(w)[None, :]
    block = (hsv[:, :, 1] < 40) & (hsv[:, :, 2] > 190) & (yy > 300) & (yy < 470) & (xx > 380) & (xx < 640)
    bm = block.astype(np.uint8) * 255
    bn, _, bstats, bcent = cv2.connectedComponentsWithStats(bm)
    bench = None
    if bn > 1:
        bi = 1 + int(np.argmax(bstats[1:, cv2.CC_STAT_AREA]))
        bench = bcent[bi]
    return np.asarray(arm, np.float32), None if bench is None else np.asarray(bench, np.float32)


def _one_mask(pred, rgb, pts, neg=None):
    import torch
    pos = np.asarray(pts, np.float32).reshape(-1, 2)
    pts = pos
    labels = [1] * len(pos)
    if neg is not None:
        pts = np.vstack([pos, np.asarray(neg, np.float32).reshape(1, 2)])
        labels.append(0)
    labels = np.asarray(labels, np.int32)
    with torch.inference_mode():
        masks, _, _ = pred.predict(point_coords=pts, point_labels=labels, multimask_output=False)
    m = masks[0].astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    keep = np.zeros(m.shape, np.uint8)
    for p in pos:
        x, y = np.clip(p.astype(int), 0, [m.shape[1] - 1, m.shape[0] - 1])
        k = int(lab[y, x])
        if k:
            keep[lab == k] = 255
    if keep.max() == 0:
        k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        keep[lab == k] = 255
    return keep


def sam_arm_mask(pred, fr):
    rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
    arm, bench = _points(fr)
    pred.set_image(rgb)
    mask = _one_mask(pred, rgb, arm)
    if bench is not None:
        # 负点压在桌面前沿，避免长凳的掩码铺到铝型材桌面上
        mask = cv2.bitwise_or(mask, _one_mask(pred, rgb, bench.reshape(1, 2), neg=(500, 510)))
    h = mask.shape[0]
    mask[int(h * 0.86):, :] = 0
    return mask


def _mask_from_clicks(pred, clicks, shape):
    import torch
    pos = [(x, y) for x, y, lb in clicks if lb == 1]
    neg = [(x, y) for x, y, lb in clicks if lb == 0]
    acc = np.zeros(shape, np.uint8)
    if not pos:
        return acc
    for p in pos:
        pts = np.array([p] + neg, np.float32)
        labels = np.array([1] + [0] * len(neg), np.int32)
        with torch.inference_mode():
            masks, _, _ = pred.predict(point_coords=pts, point_labels=labels, multimask_output=False)
        acc = cv2.bitwise_or(acc, masks[0].astype(np.uint8) * 255)
    return acc


def click_one(pred, fr, title):
    """左键加入，右键排除，u 撤销，r 清空，回车确认。"""
    pred.set_image(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    state = {"clicks": [], "mask": np.zeros(fr.shape[:2], np.uint8)}

    def refresh():
        state["mask"] = _mask_from_clicks(pred, state["clicks"], fr.shape[:2])

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            state["clicks"].append((x, y, 1))
        elif event == cv2.EVENT_RBUTTONDOWN:
            state["clicks"].append((x, y, 0))
        else:
            return
        refresh()

    win = "strobe"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, fr.shape[1], fr.shape[0])
    cv2.setMouseCallback(win, on_mouse)
    print(f"{title}  左键加入  右键排除  u撤销  r清空  回车确认  q退出")
    while True:
        vis = fr.copy()
        m = state["mask"] > 0
        if m.any():
            vis[m] = (0.45 * vis[m] + 0.55 * np.array([0, 0, 255])).astype(np.uint8)
        for x, y, lb in state["clicks"]:
            cv2.circle(vis, (x, y), 6, (0, 255, 0) if lb else (255, 0, 0), -1)
        cv2.putText(vis, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vis, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(win, vis)
        key = cv2.waitKey(30) & 0xFF
        if key in (13, 10, ord("n")):
            if state["mask"].max() == 0:
                print("还没有掩码")
                continue
            cv2.destroyWindow(win)
            return state["mask"]
        if key == ord("u") and state["clicks"]:
            state["clicks"].pop()
            refresh()
        elif key == ord("r"):
            state["clicks"].clear()
            state["mask"][:] = 0
        elif key == ord("q"):
            cv2.destroyAllWindows()
            raise SystemExit(0)


def paint_ready(bg, frames, masks, alphas):
    canvas = bg.astype(np.float32)
    for a, fr, mask in zip(alphas, frames, masks):
        canvas = _paint(canvas, fr, mask, float(a))
    out = np.clip(canvas, 0, 255).astype(np.uint8)
    if masks:
        _draw_edge(out, masks[-1])
    return out


def composite(cap, bg, ids, diff, min_area, max_frac, alpha, end_alpha, ramp=False, sam=None, alphas=None):
    canvas = bg.astype(np.float32)
    frames = []
    for idx in ids:
        fr = read_at(cap, idx)
        mask = sam_arm_mask(sam, fr) if sam is not None else mask_of(fr, bg, diff, min_area, max_frac)
        if mask is None:
            continue
        frames.append((idx, fr, mask))
    assert frames, "没有可用的帧"
    if ramp:
        alphas = np.linspace(alpha, end_alpha, len(frames)) if alphas is None else alphas
        for a, (_, fr, mask) in zip(alphas, frames):
            canvas = _paint(canvas, fr, mask, float(a))
    else:
        mid = frames[1:-1] if len(frames) > 2 else []
        for _, fr, mask in mid:
            canvas = _paint(canvas, fr, mask, alpha)
        for _, fr, mask in (frames[0], frames[-1]):
            canvas = _paint(canvas, fr, mask, end_alpha)
    out = np.clip(canvas, 0, 255).astype(np.uint8)
    _draw_edge(out, frames[-1][2])
    return out, [i for i, _, _ in frames]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("-o", default="strobe.png")
    p.add_argument("--bg", default="", help="空背景图。不给就用视频中值")
    p.add_argument("--count", type=int, default=8, help="均匀取几帧叠上去")
    p.add_argument("--times", default="", help="要叠的时刻，秒，逗号分隔")
    p.add_argument("--n-bg", type=int, default=40)
    p.add_argument("--diff", type=int, default=18, help="和背景差多少算机械臂或物体")
    p.add_argument("--min-area", type=int, default=800)
    p.add_argument("--max-frac", type=float, default=0.35, help="掩码超过画面这个比例就丢掉该帧")
    p.add_argument("--alpha", type=float, default=0.28, help="中间姿态的不透明度。--ramp 时是 init 的不透明度")
    p.add_argument("--end-alpha", type=float, default=0.85, help="init 和 goal 的不透明度。--ramp 时是 goal 的不透明度")
    p.add_argument("--ramp", action="store_true", help="按时间从 init 到 goal 依次升高不透明度")
    p.add_argument("--sam", action="store_true", help="用 SAM2 扣机械臂和长凳")
    p.add_argument("--click", action="store_true", help="起始、中间、结束三帧，自己点击选掩码")
    args = p.parse_args()

    cap = cv2.VideoCapture(args.video)
    assert cap.isOpened(), args.video
    n = frame_count(cap)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if args.bg:
        bg = cv2.imread(args.bg)
        assert bg is not None, args.bg
    else:
        bg = median_bg(cap, n, args.n_bg)
    if args.click:
        ids = [0, n // 2, n - 1]
    elif args.times:
        ids = []
        for t in args.times.split(","):
            i = int(round(float(t) * fps))
            ids.append(min(max(i, 0), n - 1))
    else:
        ids = pick_ids(cap, bg, n, args.count, args.diff, args.min_area, args.max_frac)
    if args.click:
        pred = _sam_predictor()
        frames = [read_at(cap, i) for i in ids]
        names = ["init", "mid", "goal"]
        masks = [click_one(pred, fr, f"{name} {k + 1}/3") for k, (name, fr) in enumerate(zip(names, frames))]
        out = paint_ready(bg, frames, masks, [0.8, 0.9, 0.95])
        used = ids
        cv2.destroyAllWindows()
    else:
        sam = _sam_predictor() if args.sam else None
        out, used = composite(
            cap, bg, ids, args.diff, args.min_area, args.max_frac,
            args.alpha, args.end_alpha, args.ramp, sam,
        )
    cap.release()
    dest = Path(args.o)
    dest.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dest), out)
    cv2.imwrite(str(dest.with_name(dest.stem + "_bg.png")), bg)
    print(f"frames {n}  fps {fps:.2f}  used {used}")
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
