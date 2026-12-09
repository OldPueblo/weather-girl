# Weather girl full-body talking render (MuseTalk v1.5, MIT) on a looping motion clip.
# Output: stacked-alpha MP4 (top = colour, bottom = matte) + audio.
import os, sys, time, json, subprocess, numpy as np, cv2, torch
here=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,here)
from key import stacked
wav, clip, track_json, out = [os.path.abspath(a) for a in sys.argv[1:5]]
MT=os.environ.get("MT_DIR",os.path.expanduser("~/WeatherGirl/MuseTalk")); sys.path.insert(0,MT); os.chdir(MT)
from musetalk.utils.utils import load_all_model, datagen
from musetalk.utils.audio_processor import AudioProcessor
from transformers import WhisperModel
FFMPEG=os.environ.get("FFMPEG","ffmpeg")
T=json.load(open(track_json)); FPS=T["fps"]; crop=T["crop"]; track=T["track"]
t0=time.time(); dev=torch.device("cpu")
torch.set_num_threads(os.cpu_count() or 4)
vae,unet,pe=load_all_model(unet_model_path="models/musetalkV15/unet.pth",vae_type="sd-vae",unet_config="models/musetalkV15/musetalk.json",device=dev)
ap=AudioProcessor(feature_extractor_path="models/whisper")
wh=WhisperModel.from_pretrained("models/whisper").to(dev).eval()
feat,ln=ap.get_audio_feature(wav)
chunks=ap.get_whisper_chunk(feat,dev,unet.model.dtype,wh,ln,fps=FPS,audio_padding_length_left=2,audio_padding_length_right=2)
cap=cv2.VideoCapture(clip); frames=[]
while True:
    ok,f=cap.read()
    if not ok: break
    frames.append(f)
frames=frames[:-1]; track=track[:len(frames)]          # last frame == first: seamless loop
H=frames[0].shape[0]
boxes=[]; lats=[]
for f,(x1,y1,x2,y2) in zip(frames,track):
    y2=min(y2+5,H); boxes.append((x1,y1,x2,y2))
    lats.append(vae.get_latents_for_unet(cv2.resize(f[y1:y2,x1:x2],(256,256),interpolation=cv2.INTER_LANCZOS4)))
print("ready",round(time.time()-t0,1),"s; frames",len(chunks),flush=True)
masks={}
def mask(h,w):
    if (h,w) not in masks:
        m=np.zeros((h,w),np.float32); cv2.ellipse(m,(w//2,int(h*0.72)),(int(w*0.36),int(h*0.27)),0,0,360,1,-1)
        masks[(h,w)]=cv2.GaussianBlur(m,(0,0),max(2,w/18))[...,None]
    return masks[(h,w)]
cw,ch=crop[2]-crop[0],crop[3]-crop[1]
ff=subprocess.Popen([FFMPEG,"-y","-v","error","-f","rawvideo","-pix_fmt","bgr24","-s",f"{cw}x{ch*2}","-r",str(FPS),"-i","-","-i",wav,
    "-c:v","libx264","-pix_fmt","yuv420p","-crf","20","-preset","veryfast","-c:a","aac","-b:a","96k","-shortest","-movflags","+faststart",out],stdin=subprocess.PIPE)
ts=torch.tensor([0]); n=0; N=len(frames)
with torch.no_grad():
    for wb,lb in datagen(chunks,lats,batch_size=8,device=dev):
        rec=vae.decode_latents(unet.model(lb,ts,encoder_hidden_states=pe(wb)).sample)
        for r in rec:
            i=n%N; x1,y1,x2,y2=boxes[i]; h,w=y2-y1,x2-x1
            f=frames[i].copy(); m=mask(h,w)
            r=cv2.resize(r.astype(np.uint8),(w,h)); reg=f[y1:y2,x1:x2].astype(np.float32)
            f[y1:y2,x1:x2]=(r*m+reg*(1-m)).astype(np.uint8)
            ff.stdin.write(stacked(f,crop).tobytes()); n+=1
        if n%80<8: print("frames",n,round(time.time()-t0,1),"s",flush=True)
ff.stdin.close(); ff.wait()
print("RENDER DONE",n,"frames",round(time.time()-t0,1),"s",flush=True)
