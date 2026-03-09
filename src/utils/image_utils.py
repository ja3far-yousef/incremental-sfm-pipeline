import numpy as np
import cv2
from collections import defaultdict
import os
from pathlib import Path

def make_absolute(path):
    return Path(path).expanduser().resolve()


def resize_image(img, target_width=800):

    h, w = img.shape[:2]
    if w <= target_width:
        return img  # no resize needed

    scale = target_width / w
    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(
        img,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA
    )
    
    return resized


def load_images(diretory):
    diretory = make_absolute(diretory)
    images = [ cv2.imread(os.path.join(diretory, path), cv2.IMREAD_GRAYSCALE) for path in os.listdir(diretory) ]
    return [ resize_image(image) for image in images ]


def show_image(img, label = 'frame', time = 1000):

    cv2.imshow(label, img)
    cv2.waitKey(time)



def build_point_tracks(observations):
    point_tracks = defaultdict(list)

    for (fid, kp_idx), pid in observations.items():
        point_tracks[pid].append((fid, kp_idx))

    return point_tracks

