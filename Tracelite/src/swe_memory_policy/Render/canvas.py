from __future__ import annotations

from functools import lru_cache
from math import ceil, floor
from pathlib import Path

from PIL import Image, ImageColor, ImageDraw


_COMPOSE = r"""
extern "C" __global__
void compose(const int *offsets, const int *indices, const int *commands,
             const unsigned char *alpha, unsigned char *rgb, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    int tile = blockIdx.y * gridDim.x + blockIdx.x;
    int red = 0, green = 0, blue = 0;
    for (int i = offsets[tile]; i < offsets[tile + 1]; ++i) {
        const int *cmd = commands + 8 * indices[i];
        int dx = x - cmd[0], dy = y - cmd[1];
        if (dx < 0 || dy < 0 || dx >= cmd[2] || dy >= cmd[3]) continue;
        int a = cmd[4] < 0 ? 255 : alpha[cmd[4] + dy * cmd[2] + dx];
        red   = (red   * (255 - a) + cmd[5] * a + 127) / 255;
        green = (green * (255 - a) + cmd[6] * a + 127) / 255;
        blue  = (blue  * (255 - a) + cmd[7] * a + 127) / 255;
    }
    int dest = (y * width + x) * 3;
    rgb[dest] = red;
    rgb[dest + 1] = green;
    rgb[dest + 2] = blue;
}
"""

_RESAMPLE = r"""
extern "C" __global__
void resample(const unsigned char *source, unsigned char *dest,
              const int *weights, int taps, int width, int height,
              int source_width, int vertical) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width * height * 3) return;
    int x = (i / 3) % width, y = i / (width * 3);
    const int *row = weights + (vertical ? y : x) * (taps + 2);
    int stride = vertical ? source_width * 3 : 3;
    int start = (vertical ? x : y * source_width) * 3 + i % 3 + row[0] * stride;
    int sum = 1 << 21;
    for (int j = 0; j < row[1]; ++j)
        sum += source[start + j * stride] * row[j + 2];
    dest[i] = min(255, max(0, sum >> 22));
}
"""


def cuda_device(device_id: int):
    try:
        import cupy as cp
    except ImportError as error:
        raise RuntimeError("Install CuPy for your CUDA version to use GPU rendering") from error
    count = cp.cuda.runtime.getDeviceCount()
    if type(device_id) is not int or not 0 <= device_id < count:
        raise ValueError(f"CUDA device {device_id} is unavailable ({count} visible)")
    return cp.cuda.Device(device_id)


@lru_cache(maxsize=32)
def _coefficients(source: int, target: int):
    import numpy as np

    scale = source / target
    radius = 3 * scale
    centers = (np.arange(target) + 0.5) * scale
    left = np.maximum(0, (centers - radius + 0.5).astype(np.int32))
    right = np.minimum(source, (centers + radius + 0.5).astype(np.int32))
    taps = int((right - left).max())
    positions = left[:, None] + np.arange(taps)
    distances = (positions + 0.5 - centers[:, None]) / scale
    weights = np.sinc(distances) * np.sinc(distances / 3)
    weights[positions >= right[:, None]] = 0
    weights /= weights.sum(axis=1, keepdims=True)
    fixed = np.rint(weights * (1 << 22)).astype(np.int32)
    return np.column_stack((left, right - left, fixed))


def _resize(rgb, width: int, height: int):
    import cupy as cp

    kernel = cp.RawKernel(_RESAMPLE, "resample")
    for axis, length in ((1, width), (0, height)):
        if length == rgb.shape[axis]:
            continue
        weights = cp.asarray(_coefficients(rgb.shape[axis], length))
        shape = list(rgb.shape)
        shape[axis] = length
        result = cp.empty(shape, dtype=cp.uint8)
        kernel(((result.size + 255) // 256,), (256,),
               (rgb, result, weights, weights.shape[1] - 2, shape[1], shape[0],
                rgb.shape[1], int(axis == 0)))
        rgb = result
    return rgb


class GPUCanvas:
    def __init__(self, width, height, background, *, device_id=0):
        self.device = cuda_device(device_id)
        self.size = width, height
        self.columns = (width + 31) // 32
        self.rows = (height + 7) // 8
        self.tiles = [[] for _ in range(self.columns * self.rows)]
        self.commands = []
        self.masks = bytearray()
        self._queue(0, 0, width, height, -1, background)

    def _queue(self, x, y, width, height, offset, color):
        index = len(self.commands)
        self.commands.append((x, y, width, height, offset, *ImageColor.getrgb(color)))
        for row in range(max(0, y // 8), min(self.rows, (y + height + 7) // 8)):
            start = row * self.columns
            for col in range(max(0, x // 32), min(self.columns, (x + width + 31) // 32)):
                self.tiles[start + col].append(index)

    def bitmap(self, xy, bitmap, fill):
        self._queue(*xy, *bitmap.size, len(self.masks), fill)
        self.masks.extend(bitmap.tobytes())

    def text(self, xy, text, *, font, fill):
        x, y = xy
        mask, offset = font.getmask2(text, "L", start=(x - int(x), y - int(y)))
        if all(mask.size):
            self._queue(int(x) + offset[0], int(y) + offset[1],
                        *mask.size, len(self.masks), fill)
            self.masks.extend(bytes(mask))

    def rectangle(self, box, *, fill):
        left, top, right, bottom = box
        self._queue(left, top, right - left + 1, bottom - top + 1, -1, fill)

    def rounded_rectangle(self, box, *, radius, fill, outline=None, width=1):
        if radius == 0 and outline is None:
            self.rectangle(box, fill=fill)
            return
        left, top = floor(box[0]), floor(box[1])
        size = ceil(box[2]) - left + 1, ceil(box[3]) - top + 1
        local = (box[0] - left, box[1] - top, box[2] - left, box[3] - top)
        mask = Image.new("L", size)
        ImageDraw.Draw(mask).rounded_rectangle(local, radius=radius, fill=255)
        self.bitmap((left, top), mask, fill)
        if outline is not None:
            border = Image.new("L", size)
            ImageDraw.Draw(border).rounded_rectangle(local, radius=radius, outline=255, width=width)
            self.bitmap((left, top), border, outline)

    def to_image(self, size):
        import cupy as cp
        import numpy as np
        from itertools import chain

        width, height = self.size
        offsets = np.zeros(len(self.tiles) + 1, dtype=np.int32)
        np.cumsum([len(tile) for tile in self.tiles], out=offsets[1:])
        indices = np.fromiter(chain.from_iterable(self.tiles), dtype=np.int32, count=int(offsets[-1]))
        with self.device:
            pixels = cp.empty((height, width, 3), dtype=cp.uint8)
            kernel = cp.RawKernel(_COMPOSE, "compose")
            kernel((self.columns, self.rows), (32, 8),
                   (cp.asarray(offsets), cp.asarray(indices), cp.asarray(self.commands, dtype=cp.int32),
                    cp.asarray(np.frombuffer(self.masks, dtype=np.uint8)), pixels, width, height))
            return Image.fromarray(cp.asnumpy(_resize(pixels, *size)))

    def save(self, path: Path, **options):
        self.to_image(self.size).save(path, **options)
