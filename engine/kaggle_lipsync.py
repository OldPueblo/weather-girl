# Weather girl lip sync on Kaggle's free GPU (LatentSync 1.5, Apache-2.0).
# GitHub Actions fills in AUDIO_B64 (the report's voice) and pushes this script as a Kaggle kernel.
import base64, os, subprocess, sys, time
AUDIO_B64 = "__AUDIO_B64__"
W = "/kaggle/working"; T = "/tmp/ls"
def sh(c):
    print("+", c[:160], flush=True); r = subprocess.run(c, shell=True, stdin=subprocess.DEVNULL)
    if r.returncode: print("exit", r.returncode, flush=True)
    return r.returncode
t0 = time.time()
os.makedirs(T, exist_ok=True); os.chdir(T)
open("voice.mp3", "wb").write(base64.b64decode(AUDIO_B64))
sh("git clone -q --depth 1 https://github.com/bytedance/LatentSync.git LS")
os.chdir(T + "/LS")
sh('pip install -q decord mediapipe "face-alignment==1.4.1" insightface "DeepCache==0.1.1" "kornia==0.8.0" python_speech_features '
   'ffmpeg-python omegaconf scenedetect lpips "diffusers==0.32.2" "transformers==4.48.0" accelerate imageio-ffmpeg einops 2>&1 | grep -i "^error" | tail -3')
sh("huggingface-cli download ByteDance/LatentSync-1.5 whisper/tiny.pt latentsync_unet.pt --local-dir checkpoints > /dev/null 2>&1")
sh("ffmpeg -y -v error -nostdin -i ../voice.mp3 -ac 1 -ar 16000 a.wav")
# sharp (2x, face-upscaled) body loop published by the last GitHub run; raw clip as fallback
if sh("wget -q -O src.mp4 https://oldpueblo.github.io/weather-girl/v2/talk_src_hd.mp4") or os.path.getsize("src.mp4") < 100000:
    sh("wget -q -O src.mp4 https://github.com/OldPueblo/weather-girl/raw/main/engine/talk_src.mp4")
dur = subprocess.run("ffprobe -v error -show_entries format=duration -of csv=p=0 a.wav", shell=True, capture_output=True, text=True).stdout.strip()
sh(f'ffmpeg -y -v error -nostdin -stream_loop -1 -i src.mp4 -t {dur} -vf "scale=960:1664:flags=lanczos,fps=25" -c:v libx264 -crf 14 -an in.mp4')
print("setup done", round(time.time() - t0), "s", flush=True)
rc = sh("python -m scripts.inference --unet_config_path configs/unet/stage2.yaml --inference_ckpt_path checkpoints/latentsync_unet.pt "
        "--inference_steps 20 --guidance_scale 1.5 --enable_deepcache --video_path in.mp4 --audio_path a.wav "
        f"--video_out_path {W}/talk_ls.mp4 2>&1 | tail -5")
print("total", round(time.time() - t0), "s", flush=True)
if not os.path.exists(f"{W}/talk_ls.mp4"): sys.exit(1)
