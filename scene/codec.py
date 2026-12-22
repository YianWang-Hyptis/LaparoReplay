import numpy as np
import torch

_CLASSES = {}
_LUTS = {}


def _lookup(dtype):
    key = np.dtype(dtype).str
    if key not in _LUTS:
        value = (np.arange(256, dtype=np.float64) / 255.0).astype(dtype)
        value.flags.writeable = False
        _LUTS[key] = value
    return _LUTS[key]


def _decode(storage):
    codes, dtype = storage
    return torch.from_numpy(np.take(_lookup(dtype), codes))


def _encode(image):
    if (
        not torch.is_tensor(image)
        or image.device.type != "cpu"
        or image.requires_grad
        or (not image.is_contiguous())
        or (image.ndim != 3)
        or (image.shape[0] != 3)
        or (image.dtype not in (torch.float32, torch.float64))
    ):
        return None
    values = np.ascontiguousarray(image.detach().numpy())
    if not np.isfinite(values).all() or values.size == 0 or values.min() < 0 or (values.max() > 1):
        return None
    codes = np.rint(values * 255.0).astype(np.uint8)
    restored = np.take(_lookup(values.dtype), codes)
    if not np.array_equal(values.view(np.uint8), restored.view(np.uint8)):
        return None
    codes.flags.writeable = False
    return (codes, values.dtype.str)


def _rebuild(original_class, state):
    storage = state.get("_native_rgb_storage")
    if storage is not None:
        storage[0].flags.writeable = False
    camera = object.__new__(_packed_class(original_class))
    camera.__dict__.update(state)
    return camera


class _PackedImageMixin:

    @property
    def original_image(self):
        storage = self.__dict__.get("_native_rgb_storage")
        return _decode(storage) if storage is not None else self.__dict__["_native_rgb_fallback"]

    @original_image.setter
    def original_image(self, image):
        storage = _encode(image)
        self.__dict__["_native_rgb_storage"] = storage
        if storage is None:
            self.__dict__["_native_rgb_fallback"] = image
        else:
            self.__dict__.pop("_native_rgb_fallback", None)

    def __reduce_ex__(self, protocol):
        return (_rebuild, (self._native_rgb_original_class, self.__dict__))


def _packed_class(original_class):
    if original_class not in _CLASSES:
        _CLASSES[original_class] = type(
            "PackedNative" + original_class.__name__,
            (_PackedImageMixin, original_class),
            dict(_native_rgb_original_class=original_class, __module__=__name__),
        )
    return _CLASSES[original_class]


# Share immutable frame storage, not mutable camera transforms.
def pack_camera(camera):
    if isinstance(camera, _PackedImageMixin):
        return camera.__dict__.get("_native_rgb_storage") is not None
    image = camera.original_image
    storage = _encode(image)
    if storage is None:
        return False
    original_class = type(camera)
    assert "original_image" in camera.__dict__, "Only native plain input-tensor cameras are supported"
    camera.__class__ = _packed_class(original_class)
    camera.__dict__.pop("original_image")
    camera.__dict__["_native_rgb_storage"] = storage
    return True


def shared_input_memo(camera):
    names = ("original_depth", "mask")
    if isinstance(camera, _PackedImageMixin):
        names += ("_native_rgb_storage", "_native_rgb_fallback")
    else:
        names += ("original_image",)
    return {
        id(camera.__dict__[name]): camera.__dict__[name] for name in names if name in camera.__dict__
    }
