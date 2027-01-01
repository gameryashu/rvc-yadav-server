import inspect, os, subprocess, tempfile, threading, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch
torch.set_num_threads(4)
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.responses import Response
import core

app = FastAPI()
lock = threading.Lock()
PTH = "/app/Applio/logs/SardarYadav/SardarYadav.pth"
IDX = "/app/Applio/logs/SardarYadav/SardarYadav.index"
VALID = set(inspect.signature(core.run_infer_script).parameters.keys())

@app.get("/health")
def health():
    return {"status": "ok", "model": "SardarYadav"}

@app.post("/convert")
async def convert(file: UploadFile = File(...), pitch: int = Form(0)):
    t0 = time.time()
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "Empty audio")
    with tempfile.TemporaryDirectory() as td:
        src, wi, wo = f"{td}/in", f"{td}/in.wav", f"{td}/out.wav"
        open(src, "wb").write(raw)
        subprocess.run(["ffmpeg", "-y", "-i", src, "-ar", "44100", "-ac", "1", wi],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        kw = dict(pitch=pitch, index_rate=0.65, volume_envelope=1.0, protect=0.33,
                  f0_method="rmvpe", input_path=wi, output_path=wo, pth_path=PTH,
                  index_path=IDX, export_format="WAV", embedder_model="contentvec",
                  proposed_pitch=True, proposed_pitch_threshold=155.0, sid=0,
                  f0_autotune=False, f0_autotune_strength=1.0, split_audio=False,
                  clean_audio=False, clean_strength=0.5, post_process=False)
        with lock:
            core.run_infer_script(**{k: v for k, v in kw.items() if k in VALID})
        if not os.path.exists(wo):
            raise HTTPException(500, "Conversion failed")
        data = open(wo, "rb").read()
    return Response(content=data, media_type="audio/wav",
                    headers={"X-Convert-Seconds": f"{time.time()-t0:.2f}"})
