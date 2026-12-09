# LatentSync output (green screen, 960x1664) -> side-by-side colour|matte MP4 with audio for the app.
import sys, subprocess, numpy as np, cv2
src, out = sys.argv[1], sys.argv[2]
CROP = [160, 0, 896, 1664]                                 # same figure window as render_move.py
def key(f):
    x = f.astype(np.float32); b, g, r = x[..., 0], x[..., 1], x[..., 2]
    d = g - np.maximum(r, b); a = 1 - np.clip((d - 18) / 45, 0, 1); a = cv2.GaussianBlur(a, (3, 3), 0)
    g2 = np.minimum(g, np.maximum(r, b) * 1.02)
    return np.clip(np.stack([b, g2, r], -1), 0, 255).astype(np.uint8), (a * 255).astype(np.uint8)
cap = cv2.VideoCapture(src); fps = cap.get(cv2.CAP_PROP_FPS) or 25
x0, y0, x1, y1 = CROP; cw, ch = x1 - x0, y1 - y0
ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{cw*2}x{ch}", "-r", str(fps), "-i", "-",
                       "-i", src, "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "21", "-preset", "veryfast",
                       "-c:a", "aac", "-b:a", "96k", "-shortest", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
n = 0
while True:
    ok, f = cap.read()
    if not ok: break
    if f.shape[:2] != (1664, 960): f = cv2.resize(f, (960, 1664), interpolation=cv2.INTER_LANCZOS4)
    c, a = key(f[y0:y1, x0:x1]); ff.stdin.write(np.hstack([c, cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)]).tobytes()); n += 1
ff.stdin.close(); ff.wait(); print("post frames", n, "fps", fps)
sys.exit(0 if n > 10 and ff.returncode == 0 else 1)
