#!/bin/bash
# rt3090.sh: router mainline (m27/m35, sem autoload, slot-save-path) na 3090 por ate 900 s ou ate /tmp/rt.stop; devolve producao
export PATH=/usr/local/sbin:/usr/local/bin:$PATH
B=/opt/ml-3090-pen-20261006
mkdir -p /kvrt; rm -f /tmp/rt.stop /kvrt/*
cat > /root/rt.ini <<'INI'
version = 1
[*]
n-gpu-layers = 999
flash-attn = on
cache-ram = 0
stop-timeout = 30
slot-save-path = /kvrt
parallel = 1
[m27]
model = /models/qwen3.8-27b-gsqrco-iq3xxs-mtp/Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf
ctx-size = 32768
cache-type-k = q8_0
cache-type-v = q4_0
spec-type = draft-mtp
spec-draft-n-max = 2
ctx-checkpoints = 8
[m35]
model = /models/qwen3.6-35b-a3b-iq4xs/Qwen3.6-35B-A3B-IQ4_XS-4.19bpw.gguf
ctx-size = 16384
cache-type-k = q8_0
cache-type-v = q8_0
spec-type = draft-mtp
INI
systemctl stop nvidia-ik-watchdog; nvidia-ik-recover stop >/dev/null 2>&1; sleep 3
$B/llama-server --host 0.0.0.0 --port 8014 --models-preset /root/rt.ini --models-max 1 --no-models-autoload --reasoning off > /tmp/rt.log 2>&1 &
pid=$!
for i in $(seq 900); do [ -f /tmp/rt.stop ] && break; sleep 1; done
kill $pid; wait $pid 2>/dev/null
grep -i -E "slot (save|restore)|error|loaded|unload" /tmp/rt.log | tail -15 | cut -c1-180
systemctl reset-failed nvidia-ik; nvidia-ik-recover restart >/dev/null 2>&1; systemctl start nvidia-ik-watchdog
sleep 30; systemctl is-active nvidia-ik nvidia-ik-watchdog
