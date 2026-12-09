# Weather girl full-body talking render v2 (MuseTalk v1.5 MIT, Real-ESRGAN x2 BSD-3, BiSeNet face parsing MIT).
# One-time prep per clip (cached): 2x upscale, face track, face-parsing masks. Per report: lip sync at FPS, side-by-side alpha MP4.
import os, sys, time, json, hashlib, subprocess, numpy as np, cv2, torch
here=os.path.dirname(os.path.abspath(__file__))
wav, talk_clip, idle_clip, out_talk, out_idle = [os.path.abspath(a) for a in sys.argv[1:6]]
MT=os.environ["MT_DIR"]; CACHE=os.path.expanduser(os.environ.get("WG_CACHE","~/wgprep")); FFMPEG="ffmpeg"
FPS=int(os.environ.get("FPS","19")); SRC_FPS=16
REL=[-0.12834264,0.13308047,1.1442889,1.0485659]          # MuseTalk box relative to YuNet face box
CROP=[160,0,896,1664]                                      # figure window in 2x frames
sys.path.insert(0,MT); os.chdir(MT)
torch.set_num_threads(os.cpu_count() or 4)
t0=time.time()
def log(*a): print(f"[{time.time()-t0:6.1f}s]",*a,flush=True)
def read(p):
    cap=cv2.VideoCapture(p); fs=[]
    while True:
        ok,f=cap.read()
        if not ok: break
        fs.append(f)
    return fs[:-1]                                         # last frame == first: seamless loop
_up=None
def esr(img):
    global _up
    if _up is None:
        from spandrel import ModelLoader
        _up=ModelLoader().load_from_file(os.path.expanduser("~/wgmodels/RealESRGAN_x2plus.pth")).model.eval()
    with torch.no_grad():
        x=torch.from_numpy(img[:,:,::-1].copy()).permute(2,0,1)[None].float()/255
        y=_up(x).clamp(0,1)[0].permute(1,2,0).numpy()[:,:,::-1]
    return (y*255+.5).astype(np.uint8)
def faces(fs):
    H,W=fs[0].shape[:2]; det=cv2.FaceDetectorYN.create(os.path.join(here,"yunet.onnx"),"",(W,H),0.6,0.3,5000); B=[]
    for f in fs:
        n,fc=det.detect(f); B.append(list(max(fc,key=lambda z:z[14])[:4]) if fc is not None else (B[-1] if B else [W/2-30,40,60,80]))
    B=np.array(B,float); k=np.array([1,2,3,2,1.]); k/=k.sum()
    return np.stack([np.convolve(np.r_[B[-2:,i],B[:,i],B[:2,i]],k,"valid") for i in range(4)],1)
def upscale(fs,S):
    """2x Lanczos for the whole frame, Real-ESRGAN 2x only on the head region (fast on CPU)."""
    out=[]; H,W=fs[0].shape[:2]
    for i,(f,(x,y,w,h)) in enumerate(zip(fs,S)):
        big=cv2.resize(f,(W*2,H*2),interpolation=cv2.INTER_LANCZOS4)
        cx,cy=x+w/2,y+h*0.55; r=int(max(w,h)*1.15)
        x0,y0,x1,y1=max(0,int(cx-r)),max(0,int(cy-r)),min(W,int(cx+r)),min(H,int(cy+r))
        up=esr(f[y0:y1,x0:x1]); hh,ww=up.shape[:2]
        m=np.ones((hh,ww),np.float32); e=max(6,ww//10)
        ramp=np.linspace(0,1,e,dtype=np.float32)
        m[:e,:]*=ramp[:,None]; m[-e:,:]*=ramp[::-1][:,None]; m[:,:e]*=ramp[None,:]; m[:,-e:]*=ramp[::-1][None,:]
        reg=big[y0*2:y0*2+hh,x0*2:x0*2+ww].astype(np.float32); m=m[...,None]
        big[y0*2:y0*2+hh,x0*2:x0*2+ww]=(up*m+reg*(1-m)).astype(np.uint8)
        out.append(big)
        if i%20==0: log("upscaled",i,"/",len(fs))
    return out
def key(f):
    x=f.astype(np.float32); b,g,r=x[...,0],x[...,1],x[...,2]
    d=g-np.maximum(r,b); a=1-np.clip((d-18)/45,0,1); a=cv2.GaussianBlur(a,(3,3),0)
    g2=np.minimum(g,np.maximum(r,b)*1.02)
    return np.clip(np.stack([b,g2,r],-1),0,255).astype(np.uint8),(a*255).astype(np.uint8)
def sbs(f):                                                # [colour | matte]
    x0,y0,x1,y1=CROP; c,a=key(f[y0:y1,x0:x1]); return np.hstack([c,cv2.cvtColor(a,cv2.COLOR_GRAY2BGR)])
def h(p): return hashlib.sha1(open(p,"rb").read()).hexdigest()[:12]
def prep(clip,face):
    d=os.path.join(CACHE,("talk-" if face else "idle-")+h(clip)+"-v4"); os.makedirs(d,exist_ok=True)
    fs=None
    if os.path.exists(d+"/done"):
        import glob
        fs=[cv2.imread(p) for p in sorted(glob.glob(d+"/*.png"))]
    else:
        fs0=read(clip); S=faces(fs0); fs=upscale(fs0,S)
        for i,f in enumerate(fs): cv2.imwrite(f"{d}/{i:03d}.png",f)
        if face:
            H=fs[0].shape[0]
            boxes=[[int(round(2*(x+REL[0]*w))),int(round(2*(y+REL[1]*hh))),int(round(2*(x+REL[2]*w))),min(H,int(round(2*(y+REL[3]*hh)))+10)] for x,y,w,hh in S]
            json.dump(boxes,open(d+"/boxes.json","w"))
            masks=[];crops=[]
            try:
                import functools
                _tl=torch.load; torch.load=functools.partial(_tl,weights_only=False)   # official MuseTalk face-parse weights (legacy format)
                from musetalk.utils.face_parsing import FaceParsing
                from musetalk.utils.blending import get_image_prepare_material
                fp=FaceParsing(left_cheek_width=90,right_cheek_width=90)
                for f,b in zip(fs,boxes):
                    m,cb=get_image_prepare_material(f,b,upper_boundary_ratio=0.5,expand=1.5,fp=fp,mode="jaw"); masks.append(m); crops.append(cb)
                np.save(d+"/masks.npy",np.array(masks,dtype=object),allow_pickle=True); json.dump(crops,open(d+"/crops.json","w"))
                torch.load=_tl; log("face parsing masks ok")
            except Exception as e: log("face parsing unavailable, using oval mask:",e)
        open(d+"/done","w").write("1")
        log("prep done",d)
    return d,fs
# ---- idle loop (no audio) ----
_,idle=prep(idle_clip,False)
if not os.path.exists(out_idle):
    p=subprocess.Popen([FFMPEG,"-y","-v","error","-f","rawvideo","-pix_fmt","bgr24","-s",f"{(CROP[2]-CROP[0])*2}x{CROP[3]-CROP[1]}","-r",str(SRC_FPS),"-i","-",
        "-c:v","libx264","-pix_fmt","yuv420p","-crf","21","-preset","veryfast","-movflags","+faststart",out_idle],stdin=subprocess.PIPE)
    for f in idle: p.stdin.write(sbs(f).tobytes())
    p.stdin.close(); p.wait(); log("idle written")
# ---- talking ----
d,frames=prep(talk_clip,True)
if os.environ.get("WG_IDLE_ONLY"):                         # cloud lip sync: just publish the sharp body loop for Kaggle
    hd=os.environ.get("WG_HD_OUT")
    if hd:
        H,W=frames[0].shape[:2]
        p=subprocess.Popen([FFMPEG,"-y","-v","error","-f","rawvideo","-pix_fmt","bgr24","-s",f"{W}x{H}","-r",str(SRC_FPS),"-i","-",
            "-c:v","libx264","-pix_fmt","yuv420p","-crf","14","-preset","veryfast",os.path.abspath(hd)],stdin=subprocess.PIPE)
        for f in frames: p.stdin.write(np.ascontiguousarray(f).tobytes())
        p.stdin.close(); p.wait(); log("hd loop written",hd)
    sys.exit(0)
if not os.environ.get("WG_CHILD"):                         # render in a fresh process (clean torch/OpenMP state after prep)
    del frames, idle; log("render in fresh process")
    sys.exit(subprocess.run([sys.executable,os.path.abspath(sys.argv[0]) if os.path.isabs(sys.argv[0]) else os.path.join(here,os.path.basename(sys.argv[0])),wav,talk_clip,idle_clip,out_talk,out_idle],env={**os.environ,"WG_CHILD":"1"}).returncode)
import faulthandler; faulthandler.dump_traceback_later(300,repeat=True)
boxes=json.load(open(d+"/boxes.json")); N=len(frames)
masks=crops=None
if os.path.exists(d+"/masks.npy"): masks=list(np.load(d+"/masks.npy",allow_pickle=True)); crops=json.load(open(d+"/crops.json"))
from musetalk.utils.utils import load_all_model, datagen
from musetalk.utils.audio_processor import AudioProcessor
from musetalk.utils.blending import get_image_blending
from transformers import WhisperModel
dev=torch.device("cpu")
vae,unet,pe=load_all_model(unet_model_path="models/musetalkV15/unet.pth",vae_type="sd-vae",unet_config="models/musetalkV15/musetalk.json",device=dev)
log("models loaded")
ap=AudioProcessor(feature_extractor_path="models/whisper")
wh=WhisperModel.from_pretrained("models/whisper").to(dev).eval()
feat,ln=ap.get_audio_feature(wav)
chunks=ap.get_whisper_chunk(feat,dev,unet.model.dtype,wh,ln,fps=FPS,audio_padding_length_left=2,audio_padding_length_right=2)
log("audio chunks",len(chunks))
src=[int(i*SRC_FPS/FPS)%N for i in range(len(chunks))]    # body plays at its real speed
need=sorted(set(src)); lat={}
for i in need:
    x1,y1,x2,y2=boxes[i]; lat[i]=vae.get_latents_for_unet(cv2.resize(frames[i][y1:y2,x1:x2],(256,256),interpolation=cv2.INTER_LANCZOS4))
lat_seq=[lat[i] for i in src]
log("ready; frames",len(chunks))
def oval(h,w):
    m=np.zeros((h,w),np.float32); cv2.ellipse(m,(w//2,int(h*0.72)),(int(w*0.36),int(h*0.27)),0,0,360,1,-1)
    return cv2.GaussianBlur(m,(0,0),max(2,w/18))[...,None]
cw,ch=CROP[2]-CROP[0],CROP[3]-CROP[1]
ff=subprocess.Popen([FFMPEG,"-y","-v","error","-f","rawvideo","-pix_fmt","bgr24","-s",f"{cw*2}x{ch}","-r",str(FPS),"-i","-","-i",wav,
    "-c:v","libx264","-pix_fmt","yuv420p","-crf","21","-preset","veryfast","-c:a","aac","-b:a","96k","-shortest","-movflags","+faststart",out_talk],stdin=subprocess.PIPE)
ts=torch.tensor([0]); n=0
with torch.no_grad():
    for wb,lb in datagen(chunks,lat_seq,batch_size=8,device=dev):
        rec=vae.decode_latents(unet.model(lb,ts,encoder_hidden_states=pe(wb)).sample)
        for r in rec:
            i=src[n]; x1,y1,x2,y2=boxes[i]; f=frames[i]
            r=cv2.resize(r.astype(np.uint8),(x2-x1,y2-y1))
            if masks is not None: f=get_image_blending(f,r,[x1,y1,x2,y2],masks[i],crops[i])
            else:
                f=f.copy(); m=oval(y2-y1,x2-x1); reg=f[y1:y2,x1:x2].astype(np.float32); f[y1:y2,x1:x2]=(r*m+reg*(1-m)).astype(np.uint8)
            ff.stdin.write(np.ascontiguousarray(sbs(f)).tobytes()); n+=1
        if n%96<8: log("frames",n)
ff.stdin.close(); ff.wait()
log("RENDER DONE",n)
