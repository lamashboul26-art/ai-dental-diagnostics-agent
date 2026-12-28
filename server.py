import os
import socket
from typing import List

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import agent

APP_DIR = os.path.dirname(os.path.abspath(__file__))

app = FastAPI(title="DentalVision AI")
agent.load_detector()  # load best.pt once at startup

EXPIRED = "This analysis expired (the server was restarted). Run the analysis again."


class Decision(BaseModel):
    id: int
    decision: str
    note: str = ""


class ReportRequest(BaseModel):
    analysis_id: str
    include_images: bool = True


class ReviseRequest(BaseModel):
    analysis_id: str
    decisions: List[Decision] = []
    notes: str = ""


class PatientSummaryRequest(BaseModel):
    boxes: List[dict] = []
    decisions: List[dict] = []
    image_type: str = ""


class SaveRequest(BaseModel):
    analysis_id: str
    dentist: str = ""
    notes: str = ""
    decisions: List[Decision] = []
    patient_code: str = ""


def _dump(decisions):
    return [d.model_dump() for d in decisions]


app.mount("/static", StaticFiles(directory=os.path.join(APP_DIR, "static")), name="static")


@app.get("/sw.js")
def service_worker():
    # served from the root so the worker controls the whole app
    return FileResponse(os.path.join(APP_DIR, "static", "sw.js"), media_type="application/javascript",
                        headers={"Cache-Control": "no-cache"})


@app.get("/")
def index():
    return FileResponse(os.path.join(APP_DIR, "index.html"))


def _lan_ips():
    ips = []
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))     # no packet is sent; picks the active network card
        ips.append(s.getsockname()[0]); s.close()
    except Exception:
        pass
    try:
        for ip in socket.gethostbyname_ex(socket.gethostname())[2]:
            if ip not in ips and not ip.startswith("127."):
                ips.append(ip)
    except Exception:
        pass
    return ips


@app.get("/api/lan")
def lan(request: Request):
    port = request.url.port or 80
    return {"urls": [f"http://{ip}:{port}" for ip in _lan_ips()]}


@app.get("/api/qr")
def qr(text: str):
    """QR code (SVG) so a phone can scan the address instead of typing it."""
    if len(text) > 300:
        raise HTTPException(400, "Text too long.")
    try:
        import io
        import segno
        buf = io.BytesIO()
        segno.make(text, error="m").save(buf, kind="svg", scale=8, border=2, dark="#0b1430", light="#ffffff")
        return Response(buf.getvalue(), media_type="image/svg+xml")
    except ImportError:
        raise HTTPException(501, "QR code library not installed (pip install segno).")


@app.get("/api/status")
def status():
    return agent.status()


@app.post("/api/detect")
def detect(file: UploadFile = File(...), threshold: float = Form(0.25), image_type: str = Form("auto"),
           clahe: bool = Form(False), send_images: bool = Form(True)):
    data = file.file.read()
    try:
        return agent.analyze_image(data, file.filename or "image", threshold, image_type, clahe, send_images)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/report")
def report(req: ReportRequest):
    try:
        return agent.draft_report(req.analysis_id, req.include_images)
    except KeyError:
        raise HTTPException(status_code=404, detail=EXPIRED)


@app.post("/api/revise")
def revise(req: ReviseRequest):
    try:
        return agent.revise_report(req.analysis_id, _dump(req.decisions), req.notes)
    except KeyError:
        raise HTTPException(status_code=404, detail=EXPIRED)


@app.post("/api/decision")
def save_decision(req: SaveRequest):
    try:
        return agent.save_decision(req.analysis_id, _dump(req.decisions), req.dentist, req.notes, req.patient_code)
    except KeyError:
        raise HTTPException(status_code=404, detail=EXPIRED)


@app.get("/api/image/{sid}")
def view_image(sid: str):
    try:
        png = agent.get_view(sid)
    except KeyError:
        raise HTTPException(status_code=404, detail=EXPIRED)
    if not png:
        raise HTTPException(status_code=404, detail="No converted image for this analysis.")
    return Response(content=png, media_type="image/png")


@app.get("/api/history")
def history():
    return {"rows": agent.read_history(10)}


@app.get("/api/records")
def records():
    return {"rows": agent.list_records()}


@app.get("/api/records/{sid}")
def record(sid: str):
    try:
        return agent.get_record(sid)
    except KeyError:
        raise HTTPException(status_code=404, detail="Record not found.")


@app.get("/api/records/{sid}/image")
def record_image(sid: str):
    try:
        return FileResponse(agent.record_image_path(sid))
    except KeyError:
        raise HTTPException(status_code=404, detail="Record image not found.")


@app.get("/api/models")
def models():
    return agent.models_info()


@app.get("/api/stats")
def stats():
    return agent.report_stats()


@app.post("/api/patient_summary")
def patient_summary(req: PatientSummaryRequest):
    return agent.patient_summary(req.boxes[:60], req.decisions[:60], req.image_type)


@app.get("/api/heatmap/{sid}")
def heatmap(sid: str):
    try:
        png = agent.heatmap_png(sid)
    except KeyError:
        raise HTTPException(status_code=404, detail=EXPIRED)
    except agent.HeatmapUnavailable as e:
        raise HTTPException(status_code=503, detail=str(e))
    return Response(content=png, media_type="image/png", headers={"Cache-Control": "no-store"})


@app.post("/api/demo_mark")
async def demo_mark(request: Request):
    """Timeline marks from the automatic demo tour (used to edit the demo video)."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    import json as _json, time as _time
    os.makedirs(os.path.join(APP_DIR, "video_tools"), exist_ok=True)
    with open(os.path.join(APP_DIR, "video_tools", "marks.jsonl"), "a", encoding="utf-8") as f:
        f.write(_json.dumps({"name": str(body.get("name", ""))[:80], "page_t": body.get("t"), "wall": _time.time()}) + "\n")
    return {"ok": True}
