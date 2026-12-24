import cv2
import numpy as np


def texture_score(gray):
    # Light blur stops dim-light camera grain from faking high shirt texture
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    return float(cv2.Laplacian(blurred, cv2.CV_32F).var())


def measure(previous, current, aggregation="median", border_margin=6):
    if aggregation not in ("median", "trimmed_mean"):
        raise ValueError("aggregation must be 'median' or 'trimmed_mean'")

    flow = cv2.calcOpticalFlowFarneback(previous, current, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    vx, vy = cv2.split(flow)

    # Ignore outer padding border where Farneback flow is noisy
    if border_margin > 0 and vy.shape[0] > 2 * border_margin + 4 and vy.shape[1] > 2 * border_margin + 4:
        vx = vx[border_margin:-border_margin, border_margin:-border_margin]
        vy = vy[border_margin:-border_margin, border_margin:-border_margin]

    magnitude = float(np.median(cv2.magnitude(vx, vy)))

    if aggregation == "median":
        vertical = np.median(vy)
    else:
        cut = vy.size // 10
        if cut == 0:
            vertical = vy.mean()
        else:
            vertical = np.partition(vy.ravel(), (cut, vy.size - cut))[cut:-cut].mean()

    return float(vertical), magnitude