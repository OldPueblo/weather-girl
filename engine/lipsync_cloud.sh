#!/usr/bin/env bash
# Send the report voice to Kaggle (free GPU), wait for LatentSync, download the result.
# usage: lipsync_cloud.sh voice.wav out_dir      -> out_dir/talk_ls.mp4 (exit 1 on failure)
set -u
WAV=$1; OUT=$2; K=oldpueblobarbershop/weather-girl-lipsync
D=$(mktemp -d); mkdir -p "$OUT"
ffmpeg -y -v error -nostdin -i "$WAV" -ac 1 -b:a 64k "$D/v.mp3" || exit 1
python - "$D" <<'PY'
import base64, sys, os
d = sys.argv[1]; here = os.path.dirname(os.path.abspath("engine/kaggle_lipsync.py"))
src = open("engine/kaggle_lipsync.py").read().replace("__AUDIO_B64__", base64.b64encode(open(d + "/v.mp3", "rb").read()).decode())
open(d + "/run.py", "w").write(src)
open(d + "/kernel-metadata.json", "w").write('{"id":"oldpueblobarbershop/weather-girl-lipsync","title":"weather-girl-lipsync","code_file":"run.py",'
  '"language":"python","kernel_type":"script","is_private":true,"enable_gpu":true,"enable_internet":true,"machine_shape":"NvidiaTeslaT4",'
  '"dataset_sources":[],"competition_sources":[],"kernel_sources":[]}')
PY
kaggle --version || exit 1
OK=0; for i in 1 2 3; do kaggle kernels push -p "$D" && { OK=1; break; }; sleep 20; done; [ $OK = 1 ] || exit 1
sleep 60
for i in $(seq 1 90); do                                   # up to ~45 min
  S=$(kaggle kernels status $K 2>&1 | tail -1); echo "[$i] $S"
  case "$S" in *COMPLETE*|*complete*) break;; *ERROR*|*rror*|*CANCEL*|*cancel*|*nauthori*|*403*|*401*) kaggle kernels output $K -p "$OUT" >/dev/null 2>&1; cat "$OUT"/*.log 2>/dev/null | tail -c 3000; exit 1;; esac
  sleep 30
done
kaggle kernels output $K -p "$OUT" > /dev/null 2>&1
ls -la "$OUT"; [ -s "$OUT/talk_ls.mp4" ]
