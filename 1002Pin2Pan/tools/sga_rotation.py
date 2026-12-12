"""Rotate an ERP panorama as if the camera had been tilted: the 16 test situations of the SGA validation.

A situation is (pitch, roll, yaw) in degrees: pitch 0 or 5, roll 0 or 5, yaw 0, 90, 180 or 270.
In the ERP frame of ``cross_projection.erp_directions`` (x right, y forward, z up) the camera turns by
R = Rz(yaw) Rx(pitch) Ry(roll); output pixel with ray d shows what the original panorama shows along R d.
RGB is resampled with INTER_LINEAR, labels and raw depth with INTER_NEAREST. Depth is the distance along
the ray, so a rotated depth map is the depth map of the tilted camera.
A pure yaw is a whole-column shift and is done with ``np.roll``, so (0, 0, 0) returns the input unchanged.
"""

import cv2
import numpy as np

PITCHES = (0, 5)
ROLLS = (0, 5)
YAWS = (0, 90, 180, 270)
SITUATIONS = tuple((pitch, roll, yaw) for pitch in PITCHES for roll in ROLLS for yaw in YAWS)


def situation_name(rotation):
    return "b{}_g{}_a{}".format(*rotation)


def check_situation(rotation):
    rotation = tuple(int(value) for value in rotation)
    if rotation not in SITUATIONS:
        raise ValueError("{} is not one of the 16 situations (pitch 0/5, roll 0/5, yaw 0/90/180/270)".format(
            rotation))
    return rotation


def rotation_matrix(pitch_deg, roll_deg, yaw_deg):
    p, r, y = np.radians([pitch_deg, roll_deg, yaw_deg])
    rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    ry = np.array([[np.cos(r), 0, np.sin(r)], [0, 1, 0], [-np.sin(r), 0, np.cos(r)]])
    rz = np.array([[np.cos(y), np.sin(y), 0], [-np.sin(y), np.cos(y), 0], [0, 0, 1]])  # towards higher columns
    return rz @ rx @ ry


def source_map(height, width, rotation):
    """Source column and row (float32) of every output pixel; None for a pure yaw."""
    pitch, roll, yaw = rotation
    if pitch == 0 and roll == 0:
        return None
    u = np.arange(width)[np.newaxis, :]
    v = np.arange(height)[:, np.newaxis]
    phi = (u / width) * 2 * np.pi - np.pi
    theta = (0.5 - v / height) * np.pi
    rays = np.stack(np.broadcast_arrays(np.cos(theta) * np.sin(phi), np.cos(theta) * np.cos(phi),
                                        np.sin(theta)), axis=2)
    x, y, z = np.moveaxis(rays @ rotation_matrix(pitch, roll, yaw).T, 2, 0)
    columns = ((np.arctan2(x, y) + np.pi) / (2 * np.pi) * width) % width
    rows = (0.5 - np.arcsin(np.clip(z, -1, 1)) / np.pi) * height
    return columns.astype(np.float32), rows.astype(np.float32)


def rotate(image, rotation, mapping, interpolation):
    """``image`` under ``rotation``; ``mapping`` is ``source_map`` of its size and that rotation."""
    if mapping is None:
        width = image.shape[1]
        shift = rotation[2] * width // 360
        if shift * 360 != rotation[2] * width:
            raise ValueError("yaw {} is not a whole number of columns".format(rotation[2]))
        return np.roll(image, -shift, axis=1)
    wrapped = cv2.copyMakeBorder(image, 0, 0, 0, 1, cv2.BORDER_WRAP)  # column W is column 0
    return cv2.remap(wrapped, mapping[0], mapping[1], interpolation, borderMode=cv2.BORDER_REPLICATE)
