import cv2
import numpy as np


def texture_score(gray):
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())


def measure(previous, current, aggregation):
    flow = cv2.calcOpticalFlowFarneback(previous, current, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    vx, vy = cv2.split(flow)
    magnitude = float(np.median(cv2.magnitude(vx, vy)))
    if aggregation == "median":
        vertical = np.median(vy)
    else:
        cut = vy.size // 10
        vertical = np.partition(vy.ravel(), (cut, vy.size - cut))[cut:-cut].mean()
    return float(vertical), magnitude
