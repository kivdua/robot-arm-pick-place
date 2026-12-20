"""Find the cube from an RGB-D camera: colour segmentation, then back-projection
of the top-face pixels into world coordinates. Works for the fixed overhead
camera and for the camera on the wrist."""
import numpy as np

from .kinematics import forward_kinematics
from .model import (CAM_FOVY, CAM_POS, CUBE_HALF, TOOL_OFFSET, WRIST_CAM_FOVY,
                    WRIST_CAM_OFFSET)

# MuJoCo cameras look along their own -z axis, with +x right and +y up in the image.
OVERHEAD_R = np.eye(3)
WRIST_R_IN_TOOL = np.diag([1.0, -1.0, -1.0])


def segment_red(rgb):
    r, g, b = (rgb[..., i].astype(np.int32) for i in range(3))
    return (r > 70) & (r > 2 * g) & (r > 2 * b)


def deproject(us, vs, depth, shape, cam_pos, cam_R, fovy):
    """Pixel coordinates plus metric depth -> world points (pinhole camera model)."""
    h, w = shape
    f = (h / 2) / np.tan(np.radians(fovy) / 2)
    in_cam = np.stack([(us - (w - 1) / 2) / f * depth,
                       -(vs - (h - 1) / 2) / f * depth,
                       -depth], axis=1)
    return cam_pos + in_cam @ cam_R.T


def min_area_yaw(xy):
    """Yaw of a square from its top-face points: the rotation in [-45, 45) degrees
    that gives the smallest axis-aligned bounding box."""
    best, best_area = 0.0, np.inf
    centred = xy - xy.mean(axis=0)
    for yaw in np.radians(np.arange(-45.0, 45.0, 0.5)):
        c, s = np.cos(yaw), np.sin(yaw)
        u = centred @ np.array([c, s])
        v = centred @ np.array([-s, c])
        area = (u.max() - u.min()) * (v.max() - v.min())
        if area < best_area:
            best, best_area = yaw, area
    return float(best)


def detect_cube(rgb, depth, cam_pos=CAM_POS, cam_R=OVERHEAD_R, fovy=CAM_FOVY):
    """Return (xyz of cube centre, yaw) or None if no cube is visible."""
    mask = segment_red(rgb)
    if mask.sum() < 30:
        return None
    vs, us = np.nonzero(mask)
    d = depth[vs, us]
    top = d < d.min() + 0.005          # keep the top face, drop the visible side faces
    pts = deproject(us[top], vs[top], d[top], rgb.shape[:2], cam_pos, cam_R, fovy)
    centre = pts.mean(axis=0)
    centre[2] -= CUBE_HALF
    return centre, min_area_yaw(pts[:, :2])


def wrist_camera_pose(q):
    """Where the wrist camera is, from our own forward kinematics."""
    tool_pos, R = forward_kinematics(q)
    return tool_pos + R @ (WRIST_CAM_OFFSET - TOOL_OFFSET), R @ WRIST_R_IN_TOOL


def detect_cube_from_wrist(env):
    size = (env.WRIST_RES, env.WRIST_RES)
    cam_pos, cam_R = wrist_camera_pose(env.q)
    return detect_cube(env.render("wrist", size=size), env.render("wrist", depth=True, size=size),
                       cam_pos, cam_R, WRIST_CAM_FOVY)
