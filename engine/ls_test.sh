set -x
cd /kaggle/working && rm -rf LS && git clone -q https://github.com/bytedance/LatentSync.git LS && cd LS
pip install -q decord mediapipe "face-alignment==1.4.1" insightface onnxruntime-gpu "DeepCache==0.1.1" "kornia==0.8.0" python_speech_features ffmpeg-python omegaconf scenedetect lpips "diffusers==0.32.2" "transformers==4.48.0" accelerate imageio-ffmpeg einops 2>&1 | grep -i error | tail -5; python -c "import decord,mediapipe,insightface;print('deps ok')"
huggingface-cli download ByteDance/LatentSync-1.5 whisper/tiny.pt latentsync_unet.pt --local-dir checkpoints 2>&1 | tail -1
wget -q -O src.mp4 https://github.com/OldPueblo/weather-girl/raw/main/engine/talk_src.mp4
wget -q -O v2.mp4 https://oldpueblo.github.io/weather-girl/v2/talk.mp4
ffmpeg -y -v error -i v2.mp4 -vn -ac 1 -ar 16000 a.wav
ffmpeg -y -v error -stream_loop -1 -i src.mp4 -i a.wav -map 0:v -shortest -vf "scale=960:1664:flags=lanczos,fps=25" -c:v libx264 -crf 16 in.mp4
nvidia-smi --query-gpu=name,memory.total --format=csv
time python -m scripts.inference --unet_config_path configs/unet/stage2.yaml --inference_ckpt_path checkpoints/latentsync_unet.pt --inference_steps 20 --guidance_scale 1.5 --enable_deepcache --video_path in.mp4 --audio_path a.wav --video_out_path /kaggle/working/out.mp4 2>&1 | tail -25
ls -la /kaggle/working
