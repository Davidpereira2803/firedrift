import random
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset
from tfrecord.reader import tfrecord_loader
from pathlib import Path

# Feature channel names and dataset sizes
FEATURE_NAMES = [
    'PrevFireMask', 'NDVI', 'elevation', 'erc', 'pdsi',
    'population', 'pr', 'sph', 'th', 'tmmn', 'tmmx', 'vs',
]
NUM_CHANNELS = len(FEATURE_NAMES)
NATIVE_SIZE = (64, 64)

# Helper function to get TFRecord file paths for a given split
def get_tfrecord_paths(archive_dir, split='train'):
    return sorted(Path(archive_dir).glob(
        f'next_day_wildfire_spread_{split}_*.tfrecord'
    ))

# Dataset that loads TFRecords files, filters small spreads, computes feature stats, and returns normalized features and spread vectors
class WildfireSpreadDataset(Dataset):
    # Load files, compute or accept feature stats, and compute spread mean/std for normalization
    def __init__(self, tfrecord_paths, resize=(224, 224), feature_stats=None, min_spread=1e-3, augment=False):
        self.resize = resize
        self.min_spread = min_spread
        self.augment = augment

        self._features: list[np.ndarray] = []
        self._svecs: list[np.ndarray] = []
        self._centroids: list[np.ndarray] = []

        paths = sorted(tfrecord_paths)
        for i, path in enumerate(paths):
            print(f'  Loading {Path(path).name} ({i + 1}/{len(paths)})…', flush=True)
            self._load_file(str(path))

        print(f'  {len(self)} valid samples loaded.')

        self.feature_stats = feature_stats if feature_stats is not None \
            else self._compute_stats()

        svecs = np.stack(self._svecs)
        self.spread_mean = svecs.mean(axis=0).astype(np.float32)
        self.spread_std = svecs.std(axis=0).clip(1e-6).astype(np.float32)

    # Compute centroid of binary mask, returning None if no pixels are on
    @staticmethod
    def _centroid(mask: np.ndarray):
        ys, xs = np.where(mask > 0)
        if len(xs) == 0:
            return None
        return np.array([xs.mean(), ys.mean()], dtype=np.float32)

    # Read a TFRecord file, extract features and spread vectors, filter small spreads, and store them in lists
    def _load_file(self, path: str):
        for sample in tfrecord_loader(path, None, {}):
            prev = np.frombuffer(sample['PrevFireMask'], dtype=np.float32).reshape(64, 64)
            curr = np.frombuffer(sample['FireMask'], dtype=np.float32).reshape(64, 64)

            c1, c2 = self._centroid(prev), self._centroid(curr)
            if c1 is None or c2 is None:
                continue
            sv = c2 - c1
            if np.linalg.norm(sv) < self.min_spread:
                continue

            feats = np.stack([
                np.frombuffer(sample[name], dtype=np.float32).reshape(64, 64)
                for name in FEATURE_NAMES
            ], axis=0)

            feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
            self._features.append(feats.astype(np.float16))
            self._svecs.append(sv)
            self._centroids.append(c1)

    # Compute per-feature mean/std over laoded samples
    def _compute_stats(self) -> dict:
        sums   = np.zeros(NUM_CHANNELS, dtype=np.float64)
        sum_sq = np.zeros(NUM_CHANNELS, dtype=np.float64)

        for feats in self._features:
            f = feats.astype(np.float64)
            for i in range(NUM_CHANNELS):
                sums[i]   += f[i].mean()
                sum_sq[i] += (f[i] ** 2).mean()

        n = len(self._features)
        means = sums / n
        stds  = np.sqrt(np.maximum(sum_sq / n - means ** 2, 0.0)).clip(1e-6)

        return {name: (float(means[i]), float(stds[i]))
                for i, name in enumerate(FEATURE_NAMES)}

    # Return raw features as float32 numpy array for a given index
    def get_raw_features(self, index: int) -> np.ndarray:
        return self._features[index].astype(np.float32)

    # Random rotation/flip augmentation that also rotates the spread vector accordingly
    @staticmethod
    def _random_augment(feats: np.ndarray, sv: np.ndarray):
        k = random.randint(0, 3)
        if k > 0:
            feats = np.ascontiguousarray(np.rot90(feats, k, axes=(1, 2)))
            dx, dy = float(sv[0]), float(sv[1])
            for _ in range(k):
                dx, dy = dy, -dx
            sv = np.array([dx, dy], dtype=sv.dtype)
        if random.random() < 0.5:
            feats = np.ascontiguousarray(feats[:, :, ::-1])
            sv = np.array([-sv[0], sv[1]], dtype=sv.dtype)
        return feats, sv

    # Number of valid samples
    def __len__(self):
        return len(self._features)

    # Return normalized features and spread vector for a given index, applying augmentation if enabled
    def __getitem__(self, index):
        feats = self._features[index].astype(np.float32)
        sv = self._svecs[index].copy()

        for i, name in enumerate(FEATURE_NAMES):
            mean, std = self.feature_stats[name]
            feats[i] = (feats[i] - mean) / std

        if self.resize is not None and self.resize != NATIVE_SIZE:
            feats = np.stack([
                cv2.resize(feats[i], self.resize, interpolation=cv2.INTER_LINEAR)
                for i in range(NUM_CHANNELS)
            ], axis=0)

        if self.augment:
            feats, sv = self._random_augment(feats, sv)

        return {
            'features': torch.from_numpy(feats),
            'spread_vector': torch.tensor(sv, dtype=torch.float32),
            'centroid': torch.tensor(self._centroids[index], dtype=torch.float32),
        }
