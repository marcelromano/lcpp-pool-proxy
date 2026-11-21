import json,time,urllib.request,concurrent.futures as cf
U="http://127.0.0.1:8100"
doc=open(__file__.replace("drive-switch.py","doc.txt")  # doc.txt: ~9 KB de texto qualquer,encoding="utf-8").read()
def chat(model,msgs,mt=24):
    b={"model":model,"messages":msgs,"max_tokens":mt,"temperature":0}
    t=time.time()
    r=urllib.request.Request(U+"/v1/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json"})
    with urllib.request.urlopen(r,timeout=300) as h: d=json.load(h)
    tm=d.get("timings",{})
    return (round(time.time()-t,2), tm.get("cache_n"), tm.get("prompt_n")), d["choices"][0]["message"]["content"]
conv=[{"role":"system","content":"Responda curto."},{"role":"user","content":doc+"\n\nResuma em uma frase."}]
for q in ["Resuma em uma frase.","E o titulo?"]:
    if q!="Resuma em uma frase.": conv.append({"role":"user","content":q})
    m,a=chat("qwen3.8-27b",conv); print("27B antes    ",m); conv.append({"role":"assistant","content":a})
time.sleep(11)
with cf.ThreadPoolExecutor(4) as ex:
    fs=[]
    for i in range(3):
        fs.append(ex.submit(chat,"qwen3.6-35b",[{"role":"user","content":f"Diga um primo maior que {i*10}."}])); time.sleep(2)
    for f in fs: print("35B          ",f.result()[0])
time.sleep(11)
with cf.ThreadPoolExecutor(4) as ex:
    fs=[]
    for i in range(3):
        fs.append(ex.submit(chat,"qwen3.8-27b",conv+[{"role":"user","content":"Qual o tema principal?"}])); time.sleep(2.5)
    for f in fs: print("27B depois   ",f.result()[0])
