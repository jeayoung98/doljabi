"""COLMAP dense 결과 읽기 도우미 (깊이맵, 왜곡 보정 카메라)."""
import os
import numpy as np
from hold_relief import qvec2rot


def read_depth(p):
    with open(p, "rb") as f:
        hdr = b""; n = 0
        while n < 3:
            ch = f.read(1); hdr += ch; n += ch == b"&"
        w, h, c = map(int, hdr.decode().split("&")[:3]); a = np.fromfile(f, np.float32)
    return a.reshape((w, h, c), order="F").transpose(1, 0, 2).squeeze()


def load_views(txt):
    """dense/sparse 를 TXT 로 바꾼 폴더 → [{name, R, t, cam=(W,H,(fx,fy,cx,cy))}]"""
    cams = {}
    for l in open(os.path.join(txt, "cameras.txt")):
        if l.startswith("#") or not l.strip(): continue
        t = l.split(); cams[t[0]] = (int(t[2]), int(t[3]), np.array(t[4:8], float))
    L = [l for l in open(os.path.join(txt, "images.txt")) if not l.startswith("#")]
    return [dict(name=t[9], R=qvec2rot(np.array(t[1:5], float)), t=np.array(t[5:8], float), cam=cams[t[8]])
            for t in (l.split() for l in L[::2])]
