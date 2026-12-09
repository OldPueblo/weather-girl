# Weather girl lip-sync renderer (MuseTalk v1.5, MIT). Renders only the mouth patch.
import os, sys, time, json, subprocess, numpy as np, cv2, torch
E=os.environ.get("WG_HOME",os.path.expanduser("~/WeatherGirl")); MT=os.environ.get("MT_DIR",E+"/MuseTalk")
wav, img_path, out = [os.path.abspath(a) for a in sys.argv[1:4]]
sys.path.insert(0, MT); os.chdir(MT)
from musetalk.utils.utils import load_all_model, datagen
from musetalk.utils.audio_processor import AudioProcessor
from transformers import WhisperModel
preview = len(sys.argv)>4
FPS=int(os.environ.get("FPS","19"))
FFMPEG=os.environ.get("FFMPEG","ffmpeg")
cfg=json.load(open(os.environ.get("FACE_JSON",E+"/face.json")))      # {"bbox":[x1,y1,x2,y2],"patch":[x1,y1,x2,y2]}
t0=time.time()
dev=torch.device("mps" if torch.backends.mps.is_available() else "cpu")
vae,unet,pe=load_all_model(unet_model_path="models/musetalkV15/unet.pth",vae_type="sd-vae",unet_config="models/musetalkV15/musetalk.json",device=dev)
pe=pe.to(dev); vae.vae=vae.vae.to(dev); unet.model=unet.model.to(dev)
ap=AudioProcessor(feature_extractor_path="models/whisper")
wh=WhisperModel.from_pretrained("models/whisper").to(dev).eval()
feat,ln=ap.get_audio_feature(wav)
chunks=ap.get_whisper_chunk(feat,dev,unet.model.dtype,wh,ln,fps=FPS,audio_padding_length_left=2,audio_padding_length_right=2)
rgba=cv2.imread(img_path,cv2.IMREAD_UNCHANGED); frame=rgba[:,:,:3].copy()
x1,y1,x2,y2=cfg["bbox"]; y2=min(y2+10,frame.shape[0])
crop=cv2.resize(frame[y1:y2,x1:x2],(256,256),interpolation=cv2.INTER_LANCZOS4)
lat=vae.get_latents_for_unet(crop)
print("models+audio ready",round(time.time()-t0,1),"s; frames",len(chunks),flush=True)
# feathered mask over lower face
h,w=y2-y1,x2-x1; m=np.zeros((h,w),np.float32)
cv2.ellipse(m,(w//2,int(h*0.72)),(int(w*0.36),int(h*0.27)),0,0,360,1,-1)
m=cv2.GaussianBlur(m,(0,0),max(3,w/18))[...,None]
px1,py1,px2,py2=cfg["patch"]
pw,ph=px2-px1,py2-py1
args=[FFMPEG,"-y","-v","error","-f","rawvideo","-pix_fmt","bgr24","-s",f"{pw}x{ph}","-r",str(FPS),"-i","-","-i",wav,
      "-c:v","libx264","-pix_fmt","yuv420p","-crf","18","-preset","veryfast","-c:a","aac","-b:a","96k","-shortest","-movflags","+faststart",out]
ff=subprocess.Popen(args,stdin=subprocess.PIPE)
pv=None
if preview:
    H,W=frame.shape[:2]; W=W//2*2; pv=subprocess.Popen([FFMPEG,"-y","-v","error","-f","rawvideo","-pix_fmt","bgr24","-s",f"{W}x{720}","-r",str(FPS),"-i","-","-i",wav,"-c:v","libx264","-pix_fmt","yuv420p","-crf","20","-preset","veryfast","-c:a","aac","-shortest",out.replace(".mp4","-preview.mp4")],stdin=subprocess.PIPE)
    al=rgba[:,:,3:4]/255.
ts=torch.tensor([0],device=dev); n=0
with torch.no_grad():
  for wb,lb in datagen(chunks,[lat],batch_size=8,device=dev):
    wb=wb.to(dev); lb=lb.to(dev,dtype=unet.model.dtype)
    rec=vae.decode_latents(unet.model(lb,ts,encoder_hidden_states=pe(wb)).sample)
    for r in rec:
        r=cv2.resize(r.astype(np.uint8),(w,h))
        f=frame.copy(); reg=f[y1:y2,x1:x2].astype(np.float32)
        f[y1:y2,x1:x2]=(r*m+reg*(1-m)).astype(np.uint8)
        ff.stdin.write(np.ascontiguousarray(f[py1:py2,px1:px2]).tobytes())
        if pv:
            c=(f*al+255*(1-al)).astype(np.uint8)[0:720,0:W]; pv.stdin.write(np.ascontiguousarray(c).tobytes())
        n+=1
    if n%50<4: print("frames",n,round(time.time()-t0,1),"s",flush=True)
ff.stdin.close(); ff.wait()
if pv: pv.stdin.close(); pv.wait()
print("RENDER DONE frames",n,"total seconds",round(time.time()-t0,1),flush=True)
