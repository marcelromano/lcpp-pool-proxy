#!/bin/bash
# ckpt.sh: save/restore de slot COM checkpoints (patch ml-slot-ckpt-persist) no 27B; pedido que ramifica perto do fim
export PATH=/usr/local/sbin:/usr/local/bin:$PATH
B=${MLB:-/opt/ml-3090-ckp/all}
M=/models/qwen3.8-27b-gsqrco-iq3xxs-mtp/Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf
mkdir -p /kvck; rm -f /kvck/*
systemctl stop nvidia-ik-watchdog; nvidia-ik-recover stop >/dev/null 2>&1; sleep 3
$B/llama-server --host 127.0.0.1 --port 8031 -m $M -ngl 99 -fa on -c 32768 -np 1 -ctk q8_0 -ctv q4_0 --cache-ram 0 \
  -ctxcp 8 --spec-type draft-mtp --spec-draft-n-max 2 --slot-save-path /kvck --reasoning off > /tmp/ck.log 2>&1 &
pid=$!; for i in $(seq 120); do curl -sf localhost:8031/health >/dev/null && break; sleep 1; done
python3 - <<'PY'
import json,time,urllib.request
U="http://127.0.0.1:8031"
def post(p,b):
    r=urllib.request.Request(U+p,json.dumps(b).encode(),{"Content-Type":"application/json"})
    t=time.time(); d=json.load(urllib.request.urlopen(r,timeout=600)); return d,round(time.time()-t,2)
doc=open("/root/ppl-corpus.txt",errors="ignore").read()[:12000]
base=[{"role":"user","content":doc+"\n\nResuma."}]
d,t=post("/v1/chat/completions",{"messages":base+[{"role":"assistant","content":"ok"},{"role":"user","content":"Pergunta A: qual o tema?"}],"max_tokens":8,"temperature":0})
print("aquece", t, d["timings"]["prompt_n"])
for i,(nm,mut) in enumerate([("com-ckpt",None),("sem-ckpt","rm")]):
    s,ts=post("/slots/0?action=save",{"filename":"t.bin"}); print(nm,"save",ts,"s n_ckpt",s.get("n_checkpoints"),"n_saved",s.get("n_saved"))
    post("/slots/0?action=erase",{})
    if mut: import os; os.remove("/kvck/t.bin.ckpt")
    r,tr=post("/slots/0?action=restore",{"filename":"t.bin"}); print(nm,"restore",tr,"s n_ckpt",r.get("n_checkpoints"))
    d,t=post("/v1/chat/completions",{"messages":base+[{"role":"assistant","content":"ok"},{"role":"user","content":"Pergunta B: qual o autor?"}],"max_tokens":8,"temperature":0})
    print(nm,"ramifica", t,"s cache_n",d["timings"]["cache_n"],"prompt_n",d["timings"]["prompt_n"])
    # devolve o slot ao estado da Pergunta A para a 2a rodada
    post("/v1/chat/completions",{"messages":base+[{"role":"assistant","content":"ok"},{"role":"user","content":"Pergunta A: qual o tema?"}],"max_tokens":8,"temperature":0})
PY
ls -la /kvck; grep -i -E "side file|WRN.*ckpt|restored context checkpoint" /tmp/ck.log | head -5 | cut -c1-200
kill $pid; wait $pid 2>/dev/null; rm -f /kvck/*
systemctl reset-failed nvidia-ik; nvidia-ik-recover restart >/dev/null 2>&1; systemctl start nvidia-ik-watchdog
sleep 30; systemctl is-active nvidia-ik nvidia-ik-watchdog
