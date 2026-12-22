import copy
from replay.scene.codec import pack_camera, shared_input_memo
import numpy as np
from PIL import Image


def install(dataset_class):
    original = dataset_class.format_infos
    if getattr(original, "_shared_frame_storage", False):
        raise RuntimeError("Camera storage support must be installed once")

    def format_infos(self, split):
        attribute = (
            "train_idxs" if split == "train" else "test_idxs" if split == "test" else "video_idxs"
        )
        indices = list(getattr(self, attribute))
        cache = getattr(self, "_shared_native_frame_cache", None)
        if cache is None:
            cache = self._shared_native_frame_cache = {}
        result = []
        for index in indices:
            if index in cache:
                camera = cache[index]
                memo = shared_input_memo(camera)
                result.append(copy.deepcopy(camera, memo))
            else:
                previous = getattr(self, attribute)
                setattr(self, attribute, [index])
                try:
                    one = original(self, split)
                finally:
                    setattr(self, attribute, previous)
                if len(one) != 1 or one[0].uid != index:
                    raise RuntimeError("Native camera construction did not preserve frame identity")
                pack_camera(one[0])
                cache[index] = one[0]
                result.append(one[0])
        return result

    def calculate_motion_masks(self):
        count = len(self.train_idxs)
        if count == 0:
            raise ValueError("Native motion calculation requires at least one frame")
        gray = None
        for row, index in enumerate(self.train_idxs):
            with Image.open(self.image_paths[index]) as image:
                color = np.array(image) / 255.0
            values = color.mean(axis=-1)
            if gray is None:
                gray = np.empty((count, *values.shape), dtype=values.dtype)
            gray[row] = values
        mean = gray.mean(axis=0)
        np.subtract(gray, mean, out=gray)
        np.abs(gray, out=gray)
        if not gray.any():
            return np.zeros_like(gray, dtype=bool)
        threshold = np.percentile(gray[gray != 0], 95)
        return gray > threshold

    format_infos._shared_frame_storage = True
    dataset_class.format_infos = format_infos
    dataset_class.calculate_motion_masks = calculate_motion_masks
