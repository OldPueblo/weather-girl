# Builds tonight's Tucson weather script, records it in Heart's voice (Kokoro, Apache-2.0).
import json, math, os, sys, datetime as dt, urllib.request, soundfile as sf
from zoneinfo import ZoneInfo
from kokoro_onnx import Kokoro
OUT=sys.argv[1]; M=sys.argv[2]
tz=ZoneInfo("America/Phoenix"); now=dt.datetime.now(tz)
url=("https://api.open-meteo.com/v1/forecast?latitude=32.2226&longitude=-110.9747"
     "&current=temperature_2m,weather_code,wind_speed_10m&daily=temperature_2m_max,temperature_2m_min,"
     "precipitation_probability_max,weather_code&temperature_unit=fahrenheit&wind_speed_unit=mph"
     "&timezone=America%2FPhoenix&forecast_days=3")
d=json.load(urllib.request.urlopen(url,timeout=30))
C={0:"clear",1:"mostly clear",2:"partly cloudy",3:"cloudy",45:"foggy",48:"foggy",51:"drizzly",53:"drizzly",55:"drizzly",
   61:"rainy",63:"rainy",65:"rainy, with heavy rain",71:"snowy",73:"snowy",75:"snowy",80:"showery",81:"showery",82:"stormy",95:"stormy",96:"stormy",99:"stormy"}
def cond(c): return C.get(c,"changeable")
def n(x): return f"{round(x)}"
cur=d["current"]; day=d["daily"]
t=cur["temperature_2m"]; w=cur["wind_speed_10m"]
gh=(now+dt.timedelta(minutes=25)).hour   # she is heard ~20 min after recording
greet="Good morning" if gh<12 else "Good afternoon" if gh<17 else "Good evening"
s=[f"{greet}, Tucson. Right now it's {cond(cur['weather_code'])} and {n(t)} degrees."]
if w>=15: s.append(f"Winds are picking up, around {n(w)} miles an hour.")
if gh<15:
    s.append(f"Today, {cond(day['weather_code'][0])} with a high near {n(day['temperature_2m_max'][0])}, and a low tonight around {n(day['temperature_2m_min'][1])}.")
else:
    s.append(f"Tonight we drop to about {n(day['temperature_2m_min'][1])}.")
    s.append(f"Tomorrow, {cond(day['weather_code'][1])} with a high near {n(day['temperature_2m_max'][1])}.")
p=max(day["precipitation_probability_max"][0:2])
s.append(f"Rain chances are up to {p} percent, so keep an umbrella handy." if p>=30 else "No rain worth worrying about.")
# moon
ref=dt.datetime(2000,1,6,18,14,tzinfo=dt.timezone.utc); syn=29.530588853
age=((now-ref).total_seconds()/86400)%syn; lit=round((1-math.cos(2*math.pi*age/syn))/2*100)
names=[(1.0,"a new moon"),(6.4,"a waxing crescent"),(8.4,"a first quarter moon"),(13.8,"a waxing gibbous"),(15.8,"a full moon"),
       (21.1,"a waning gibbous"),(23.1,"a last quarter moon"),(28.5,"a waning crescent"),(30,"a new moon")]
ph=next(nm for lim,nm in names if age<lim)
s.append(f"Tonight's moon is {ph}, about {lit} percent lit.")
s.append("That's your Tucson weather. See you next time.")
text=" ".join(s)
k=Kokoro(f"{M}/kokoro.onnx",f"{M}/voices.bin")
spoken=text.replace("Tucson","Toosahn")  # say TOO-sahn, not Tuck-son
a,sr=k.create(spoken,voice="af_heart",speed=1.0,lang="en-us")
sf.write(OUT,a,sr)
json.dump({"text":text,"made":now.isoformat(),"seconds":round(len(a)/sr,1)},open(os.path.join(os.path.dirname(OUT),"latest.json"),"w"))
print(text, len(a)/sr)
