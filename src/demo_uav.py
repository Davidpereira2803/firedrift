import argparse
import math
import re
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from models import FireSpreadCNN

# ImageNet normalization parameters
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Helper function to sort files in natural order
def _natural_key(path: Path):
    parts = re.split(r'(\d+)', path.name)
    return [int(p) if p.isdigit() else p.lower() for p in parts]

# Helper function to compute the centroid of a binary mask
def _centroid(mask: np.ndarray):
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    return float(xs.mean()), float(ys.mean())

# HSV-based fire mask
def _hsv_fire_mask(bgr: np.ndarray, sensitivity: str = 'medium') -> np.ndarray:
    params = {
        'low':    dict(hue=25, sat=120, val=120, close=2),
        'medium': dict(hue=35, sat=70,  val=80,  close=3),
        'high':   dict(hue=40, sat=40,  val=50,  close=4),
    }
    p = params.get(sensitivity, params['medium'])
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lo1 = np.array([0, p['sat'], p['val']], dtype=np.uint8)
    hi1 = np.array([p['hue'], 255, 255], dtype=np.uint8)
    lo2 = np.array([180 - p['hue'], p['sat'], p['val']], dtype=np.uint8)
    hi2 = np.array([180, 255, 255], dtype=np.uint8)
    mask = cv2.bitwise_or(cv2.inRange(hsv, lo1, hi1), cv2.inRange(hsv, lo2, hi2))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=p['close'])
    return (mask > 0).astype(np.float32)

# Helper function to draw an arrow on the visualization given a direction vector (dx, dy)
def _draw_arrow(vis, cx, cy, dx, dy, color, scale=1.0, min_len=30):
    mag = math.hypot(dx, dy)
    if mag < 1e-6:
        return
    length = max(min_len, int(mag * scale))
    ex = int(round(cx + (dx / mag) * length))
    ey = int(round(cy + (dy / mag) * length))
    h, w = vis.shape[:2]
    ok, p1, p2 = cv2.clipLine((0, 0, w, h), (cx, cy), (ex, ey))
    if ok:
        cv2.arrowedLine(vis, p1, p2, color, 2, tipLength=0.25)

# GradCAM based fire detector using the FLAME model
class GradCAMFireDetector:
    # Load FLAME checkpoint and set up hooks to capture activations and gradients
    def __init__(self, flame_checkpoint: str, device: torch.device):
        ckpt = torch.load(flame_checkpoint, map_location=device, weights_only=True)
        self.model = FireSpreadCNN(pretrained=False, in_channels=3, num_outputs=1).to(device)
        self.model.load_state_dict(ckpt['model_state_dict'])
        self.model.eval()
        self.device = device

        self._activations: torch.Tensor | None = None
        self._gradients:   torch.Tensor | None = None

        target = self.model.backbone.layer4[-1]
        target.register_forward_hook(self._fwd_hook)
        target.register_full_backward_hook(self._bwd_hook)

        print(f'GradCAM detector loaded from {flame_checkpoint}')

    # Save forward activations for GradCAM
    def _fwd_hook(self, _module, _inp, out):
        self._activations = out

    # Save backward gradients for GradCAM
    def _bwd_hook(self, _module, _grad_in, grad_out):
        self._gradients = grad_out[0]

    # Compute fire probability and GradCAM heatmap mask for a given input image. Returns a binary mask and the fire probability.
    def get_mask(self, bgr: np.ndarray,
                 fire_threshold: float = 0.3,
                 cam_threshold:  float = 0.4) -> tuple[np.ndarray, float]:
        h, w = bgr.shape[:2]

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img = cv2.resize(rgb, (224, 224))
        img = (img - IMAGENET_MEAN) / IMAGENET_STD
        x   = torch.tensor(img.transpose(2, 0, 1)[None], dtype=torch.float32).to(self.device)

        with torch.enable_grad():
            self.model.zero_grad()
            logit = self.model(x)
            prob  = logit.sigmoid().detach().item()

            if prob < fire_threshold:
                return np.zeros((h, w), dtype=np.float32), prob

            logit[0, 0].backward()

        grads = self._gradients[0]
        acts  = self._activations[0]
        alpha = grads.mean(dim=[1, 2])
        cam   = (alpha[:, None, None] * acts).sum(dim=0)
        cam   = F.relu(cam).detach().cpu().numpy()

        if cam.max() > 1e-8:
            cam = cam / cam.max()

        cam_full = cv2.resize(cam, (w, h), interpolation=cv2.INTER_LINEAR)
        mask = (cam_full > cam_threshold).astype(np.uint8) * 255

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

        return (mask > 0).astype(np.float32), prob

# Main function, loading the models, detect the fire, predict the spread direction and visualize the results 
def run_demo(
    checkpoint_path: str | None = None,
    flame_checkpoint: str | None = None,
    frames_dir: str | None = None,
    masks_dir: str | None = None,
    use_gradcam: bool = False,
    use_hsv: bool = False,
    sensitivity: str  = 'medium',
    cam_threshold: float = 0.4,
    fire_threshold: float = 0.1,
    output_dir: str | None = None,
    output_size: tuple[int, int] = (640, 360),
    arrow_scale: float = 5.0,
    fps: int = 6,
    show: bool = False,
    device: str | None = None,
):
    device_t = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    print(f'Using device: {device_t}')

    root_dir = Path(__file__).resolve().parents[1]

    if checkpoint_path is None:
        checkpoint_path = str(root_dir / 'checkpoints' / 'wildfire_spread.pth')
    if flame_checkpoint is None:
        flame_checkpoint = str(root_dir / 'checkpoints' / 'flame_pretrained.pth')

    frames_path = Path(frames_dir) if frames_dir \
        else root_dir / 'data' / 'Training' / 'Training' / 'Fire'
    masks_path  = Path(masks_dir)  if masks_dir \
        else root_dir / 'data' / 'Masks' / 'Masks'

    out_dir = Path(output_dir) if output_dir else root_dir / 'demo_output'
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load spread model and normalization stats from checkpoint
    ckpt = torch.load(checkpoint_path, map_location=device_t, weights_only=True)
    spread_mean = ckpt['spread_mean'].to(device_t)
    spread_std = ckpt['spread_std'].to(device_t)
    feature_stats = ckpt.get('feature_stats', {})
    mask_mean, mask_std = feature_stats.get('PrevFireMask', (0.0, 1.0))

    in_ch = ckpt.get('in_channels', 1)
    spread_model = FireSpreadCNN(pretrained=False, in_channels=in_ch, num_outputs=2).to(device_t)
    spread_model.load_state_dict(ckpt['model_state_dict'])
    spread_model.eval()

    print(f'Spread model:  {checkpoint_path}')

    fire_detector: GradCAMFireDetector | None = None
    if use_gradcam:
        if not Path(flame_checkpoint).exists():
            raise FileNotFoundError(
                f'FLAME checkpoint not found: {flame_checkpoint}. '
                'Run pretrain_flame.py first or pass --flame-checkpoint.')
        fire_detector = GradCAMFireDetector(flame_checkpoint, device_t)

    # Support both video files and folders of frames. If a video file is detected, it will be processed frame by frame. If a folder is detected, it will look for image files inside it.
    is_video = frames_path.is_file() and frames_path.suffix.lower() in \
               ('.mp4', '.avi', '.mov', '.mkv', '.wmv')

    if is_video:
        if not use_gradcam and not use_hsv:
            print('Video input detected — enabling GradCAM fire detection.')
            if Path(flame_checkpoint).exists():
                use_gradcam = True
                fire_detector = GradCAMFireDetector(flame_checkpoint, device_t)
            else:
                print('FLAME checkpoint not found, falling back to HSV')
                use_hsv = True
        cap = cv2.VideoCapture(str(frames_path))
        if not cap.isOpened():
            raise FileNotFoundError(f'Cannot open video: {frames_path}')
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f'Video: {frames_path.name}  ({total_frames} frames)')
    else:
        cap = None
        frame_files = sorted(
            set(frames_path.glob('*.jpg')) | set(frames_path.glob('*.png')),
            key=_natural_key)
        if not frame_files:
            raise FileNotFoundError(f'No frames found in {frames_path}')

        # Map image frame to correspodning mask PNG if present, if not use GradCAM
        def mask_path_for(frame: Path) -> Path | None:
            m = re.search(r'(\d+)', frame.stem)
            if not m:
                return None
            c = masks_path / f'image_{m.group(1)}.png'
            return c if c.exists() else None

        if not use_gradcam and not use_hsv:
            frame_files = [f for f in frame_files if mask_path_for(f) is not None]

        if len(frame_files) < 2:
            raise RuntimeError(
                f'Need at least 2 frames. Found {len(frame_files)}. '
                'Try --use-gradcam or --use-hsv.')
        print(f'Frames to process: {len(frame_files)}')

    mode = ('GradCAM' if use_gradcam else 'HSV' if use_hsv else 'mask files')
    print(f'Fire detection:  {mode}\n')

    MODEL_INPUT = (224, 224)
    saved_frames = 0

    # Handle on frame to detect fire, predict spread direction and draw overlays
    def process_frame(bgr: np.ndarray, label: str, idx: int, total: int):
        nonlocal saved_frames

        fire_prob = None
        if fire_detector is not None:
            fire_mask, fire_prob = fire_detector.get_mask(
                bgr, fire_threshold=fire_threshold, cam_threshold=cam_threshold)
            if _centroid(fire_mask) is None:
                fire_mask = _hsv_fire_mask(bgr, sensitivity)
        elif use_hsv:
            fire_mask = _hsv_fire_mask(bgr, sensitivity)
        else:
            mp  = mask_path_for(Path(label))
            raw = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
            fire_mask = (raw > 0).astype(np.float32) if raw is not None \
                        else np.zeros(bgr.shape[:2], dtype=np.float32)

        vis = cv2.resize(bgr, output_size, interpolation=cv2.INTER_AREA)
        sx  = output_size[0] / bgr.shape[1]
        sy  = output_size[1] / bgr.shape[0]

        c = _centroid(fire_mask)
        if c is not None:
            mask_norm = (fire_mask - mask_mean) / mask_std
            mask_224  = cv2.resize(mask_norm, MODEL_INPUT, interpolation=cv2.INTER_LINEAR)
            x = torch.tensor(mask_224[None, None], dtype=torch.float32).to(device_t)
            with torch.no_grad():
                pred = (spread_model(x) * spread_std + spread_mean).cpu().numpy()[0]

            dx, dy = float(pred[0]), float(pred[1])
            angle_deg = math.degrees(math.atan2(dy, dx))
            mag = math.hypot(dx, dy)

            mask_vis = cv2.resize((fire_mask * 255).astype(np.uint8), output_size, cv2.INTER_NEAREST)
            overlay = vis.copy()
            overlay[mask_vis > 0] = [0, 100, 255]
            cv2.addWeighted(overlay, 0.35, vis, 0.65, 0, vis)

            cx_px = int(round(c[0] * sx))
            cy_px = int(round(c[1] * sy))
            cv2.circle(vis, (cx_px, cy_px), 5, (0, 255, 255), -1)
            _draw_arrow(vis, cx_px, cy_px, dx, dy, color=(0, 0, 255), scale=arrow_scale, min_len=40)

            info = f'dir: {angle_deg:+.1f} deg   mag: {mag:.2f} px'
            if fire_prob is not None:
                info += f'   fire: {fire_prob:.2f}'
            status = f'dir={angle_deg:+.1f}°  mag={mag:.2f}px'
        else:
            info = 'No fire detected'
            if fire_prob is not None:
                info += f'  (prob: {fire_prob:.2f})'
            status = info

        cv2.putText(vis, info, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(vis, f'detection: {mode}', (8, output_size[1] - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1, cv2.LINE_AA)
        cv2.putText(vis, Path(label).name, (8, output_size[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)

        cv2.imwrite(str(out_dir / f'frame_{saved_frames:04d}.png'), vis)
        if show:
            cv2.imshow('Fire Spread Demo', vis)
            if cv2.waitKey(max(1, int(1000 / fps))) & 0xFF == ord('q'):
                return True

        saved_frames += 1
        if saved_frames % 20 == 1 or idx == total - 1:
            print(f'  [{idx + 1:4d}/{total}]  {Path(label).name}  {status}')
        return False

    if is_video:
        idx = 0
        while True:
            ret, bgr = cap.read()
            if not ret:
                break
            if process_frame(bgr, f'frame_{idx:06d}', idx, total_frames):
                break
            idx += 1
        cap.release()
    else:
        for idx, fp in enumerate(frame_files):
            bgr = cv2.imread(str(fp))
            if bgr is None:
                continue
            if process_frame(bgr, str(fp), idx, len(frame_files)):
                break

    if show:
        cv2.destroyAllWindows()

# CLI argument parsing
if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Fire spread demo on UAV frames')
    p.add_argument('--checkpoint', default=None, help='path to wildfire_spread.pth')
    p.add_argument('--flame-checkpoint', default=None, help='path to flame_pretrained.pth')
    p.add_argument('--frames-dir', default=None, help='video file or folder of frames')
    p.add_argument('--masks-dir', default=None, help='folder of binary mask PNGs')
    p.add_argument('--use-gradcam', action='store_true', help='detect fire with GradCAM from FLAME model')
    p.add_argument('--use-hsv', action='store_true', help='detect fire with HSV colour thresholding')
    p.add_argument('--sensitivity', default='medium', choices=['low', 'medium', 'high'], help='HSV sensitivity')
    p.add_argument('--cam-threshold', type=float, default=0.4, help='GradCAM heatmap threshold for fire mask')
    p.add_argument('--fire-threshold', type=float, default=0.1, help='minimum FLAME fire probability to run GradCAM')
    p.add_argument('--output-dir', default=None)
    p.add_argument('--output-size', nargs=2, type=int, default=[640, 360], metavar=('W', 'H'))
    p.add_argument('--arrow-scale', type=float, default=5.0)
    p.add_argument('--fps', type=int,   default=6)
    p.add_argument('--show', action='store_true', help='display live window')
    p.add_argument('--device', default=None)
    args = p.parse_args()

    run_demo(
        checkpoint_path=args.checkpoint,
        flame_checkpoint=args.flame_checkpoint,
        frames_dir=args.frames_dir,
        masks_dir=args.masks_dir,
        use_gradcam=args.use_gradcam,
        use_hsv=args.use_hsv,
        sensitivity=args.sensitivity,
        cam_threshold=args.cam_threshold,
        fire_threshold=args.fire_threshold,
        output_dir=args.output_dir,
        output_size=tuple(args.output_size),
        arrow_scale=args.arrow_scale,
        fps=args.fps,
        show=args.show,
        device=args.device,
    )
