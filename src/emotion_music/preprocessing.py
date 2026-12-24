# preparing face image for model
# steps: crop face -> resize to 48x48 -> divide by 255 -> shape (1, 48, 48, 1)
# only numpy is used here, no opencv needed for this part

import numpy as np

from .config import IMAGE_SIZE


def largest_face(faces):
    # if many faces are there, take the biggest one
    # box is (x, y, w, h) so area is w*h
    boxes = [tuple(int(v) for v in box) for box in faces]
    if not boxes:
        return None
    return max(boxes, key=lambda b: b[2] * b[3])


def crop_roi(gray_image, box):
    # cut face part from full image
    if gray_image.ndim != 2:
        raise ValueError(f"Expected a 2-D grayscale image, got shape {gray_image.shape}")
    x, y, w, h = (int(v) for v in box)
    height, width = gray_image.shape
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(width, x + w), min(height, y + h)
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"Face box {box} is outside the image {gray_image.shape}")
    return gray_image[y0:y1, x0:x1]


def resize_gray(image, size=IMAGE_SIZE):
    # resize gray image to size x size using bilinear interpolation
    # i wrote this with numpy so we don't depend on opencv for resizing
    if image.ndim != 2:
        raise ValueError(f"Expected a 2-D grayscale image, got shape {image.shape}")
    if image.shape == (size, size):
        return image.astype(np.float32, copy=False)

    src_h, src_w = image.shape
    ys = (np.arange(size) + 0.5) * (src_h / size) - 0.5
    xs = (np.arange(size) + 0.5) * (src_w / size) - 0.5
    ys = np.clip(ys, 0, src_h - 1)
    xs = np.clip(xs, 0, src_w - 1)

    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    y1 = np.minimum(y0 + 1, src_h - 1)
    x1 = np.minimum(x0 + 1, src_w - 1)
    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]

    img = image.astype(np.float32)
    top = img[np.ix_(y0, x0)] * (1 - wx) + img[np.ix_(y0, x1)] * wx
    bottom = img[np.ix_(y1, x0)] * (1 - wx) + img[np.ix_(y1, x1)] * wx
    return (top * (1 - wy) + bottom * wy).astype(np.float32)


def preprocess_roi(roi, size=IMAGE_SIZE):
    # convert face crop to model input format
    if roi is None or roi.size == 0:
        raise ValueError("Empty face region of interest")
    if roi.ndim == 3:
        roi = roi.mean(axis=2)   # colour image given by mistake, make it gray

    resized = resize_gray(roi, size)
    normalised = resized.astype(np.float32) / 255.0
    normalised = np.clip(normalised, 0.0, 1.0)
    return normalised.reshape(1, size, size, 1)


def preprocess_face(gray_image, box, size=IMAGE_SIZE):
    # crop + preprocess in one step
    return preprocess_roi(crop_roi(gray_image, box), size)
