"""Orange cone baseline detector. No actor positions or semantic labels used."""
import cv2
import numpy as np
from cone_racing.settings import defaults

_PERCEPTION=defaults('perception')


def decode_depth(bgra):
    b = bgra.astype(np.float32)
    return (b[:, :, 2] + 256 * b[:, :, 1] + 65536 * b[:, :, 0]) * (1000.0 / 16777215)


class ConeDetector:
    def __init__(self, width=_PERCEPTION['width'], height=_PERCEPTION['height'],
                 fov=_PERCEPTION['fov'], max_range=_PERCEPTION['max_range'], hsv_lower=None, hsv_upper=None):
        self.width, self.height, self.max_range = width, height, max_range
        self.focal = width / (2 * np.tan(np.radians(fov) / 2))
        self.boxes = []
        self.hsv_lower = np.array(hsv_lower if hsv_lower is not None else _PERCEPTION['hsv_lower'])
        self.hsv_upper = np.array(hsv_upper if hsv_upper is not None else _PERCEPTION['hsv_upper'])

    def detect(self, bgra, depth_bgra, sensor_to_ego):
        """Return [ego x, ego y, confidence]; x forward, y right, units metres."""
        hsv = cv2.cvtColor(bgra[:, :, :3], cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.hsv_lower, self.hsv_upper)
        # Bridge the reflective white stripe, retaining narrow distant cones.
        joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 3), np.uint8))
        contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        depth = decode_depth(depth_bgra)
        detections, self.boxes = [], []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if h < 4 or w < 2 or h < 0.6 * w or h > 6 * w or w > self.width * 0.2:
                continue
            yy, xx = np.nonzero(mask[y:y+h, x:x+w])
            if len(xx) < 4:
                continue
            xx, yy = xx + x, yy + y
            values = depth[yy, xx]
            valid = (values > 0.3) & (values < self.max_range)
            if valid.sum() < 3:
                continue
            z = float(np.median(values[valid]))
            u, v = float(np.median(xx[valid])), float(np.median(yy[valid]))
            # CARLA camera: x forward, y right, z up. Depth is optical-axis depth.
            point = np.array([z, (u-self.width/2)*z/self.focal,
                              -(v-self.height/2)*z/self.focal, 1.0])
            ego = np.asarray(sensor_to_ego) @ point
            if ego[0] < -1 or np.linalg.norm(ego[:2]) > self.max_range or not -1 < ego[2] < 1.5:
                continue
            confidence = float(np.clip(len(xx) / max(w*h, 1), 0.2, 1))
            detections.append([ego[0], ego[1], confidence])
            self.boxes.append((x, y, w, h))
        return np.asarray(detections, dtype=np.float32).reshape(-1, 3)


class ConeMemory:
    """Carry sensor detections for <=0.2 s; coordinates updated with ego motion."""
    def __init__(self, ttl=_PERCEPTION['memory_seconds'], max_range=_PERCEPTION['max_range']):
        self.ttl = ttl
        self.max_range = max_range
        self.points = []

    def update(self, detections, ego_matrix, now):
        matrix = np.asarray(ego_matrix)
        self.points = [(p, c, t) for p, c, t in self.points if now - t <= self.ttl]
        for x, y, confidence in detections:
            p = matrix @ np.array([x, y, 0.0, 1.0])
            distances = [np.linalg.norm(p[:2] - old[:2]) for old, _, _ in self.points]
            if distances and min(distances) < 0.6:
                self.points[int(np.argmin(distances))] = (p, confidence, now)
            else:
                self.points.append((p, confidence, now))
        inverse = np.linalg.inv(matrix)
        rows = []
        for p, confidence, timestamp in self.points:
            local = inverse @ p
            if -1 < local[0] < self.max_range and abs(local[1]) < self.max_range:
                rows.append([local[0], local[1], confidence * np.exp(-(now-timestamp)/self.ttl)])
        return np.asarray(rows, dtype=np.float32).reshape(-1, 3)


def pack_cones(detections, count=_PERCEPTION['cone_count'], max_range=_PERCEPTION['max_range']):
    result = np.zeros((count, 4), dtype=np.float32)
    if len(detections):
        distances = np.linalg.norm(detections[:, :2], axis=1)
        valid = detections[(detections[:, 0] > -1) & (distances < max_range)]
        order = np.lexsort((valid[:, 1], valid[:, 0]))
        valid = valid[order[:count]]
        result[:len(valid), :2] = np.clip(valid[:, :2] / max_range, -1, 1)
        result[:len(valid), 2] = np.clip(valid[:, 2], 0, 1)
        result[:len(valid), 3] = 1
    return result.ravel()
