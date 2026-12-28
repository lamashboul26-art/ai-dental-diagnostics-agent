"""AI Diagnostics Agent for Dentistry: pipeline and orchestration.

Pipeline (each stage is a LangGraph node):
  route   -> decides the image type (bitewing / panoramic / intraoral photo)
             and which specialised detection modules to run
  detect  -> YOLOv8 modules find suspected findings (boxes + confidence)
  segment -> SAM 2 turns every box into a precise boundary (coloured mask)
  crops   -> crops of every finding and a resized full image
  draft   -> multimodal LLM (Gemini) drafts a structured review from the
             full image, the crops and the findings
  revise  -> the LLM rewrites the draft from the dentist's per-finding
             decisions (Accept / Modify / Reject)

Rejected and modified findings are logged to an isolated active-learning
dataset (active_learning/) for future model training.

This is a decision-support tool. The dentist makes every decision.
"""
import csv
import datetime
import io
import json
import os
import re
import threading
import time
import uuid
from collections import OrderedDict
from typing import Any, TypedDict

import numpy as np
from PIL import Image
from langgraph.graph import END, START, StateGraph

APP_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(APP_DIR, "decisions_v3.csv")
AL_DIR = os.path.join(APP_DIR, "active_learning")
AL_IMAGES = os.path.join(AL_DIR, "images")
AL_CASES = os.path.join(AL_DIR, "cases.jsonl")
LOG_FIELDS = ["timestamp", "analysis_id", "image_name", "threshold", "areas",
              "accepted", "modified", "rejected", "dentist", "notes", "report_source"]

GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
MAX_LLM_FINDINGS = 8
MAX_SESSIONS = 20

# Specialised detection modules (YOLOv8s). "label" overrides the class name (single-class models).
MODEL_SPECS = {
    # Trained on the Roboflow "dental-caries" set, which holds panoramic X-rays, so it runs on panoramic images.
    "bitewing": {"file": "best.pt", "imgsz": 640, "title": "Panoramic caries model (dental-caries set)"},
    "periapical": {"file": "best_perio.pt", "imgsz": 800, "title": "Periapical model (lesions, caries, restorations)"},
    "panoramic_disease": {"file": "best_dentex.pt", "imgsz": 960, "title": "Panoramic disease model (DENTEX)"},
    "panoramic_bone": {"file": "best_bone.pt", "imgsz": 960, "title": "Panoramic bone loss model", "label": "Bone loss"},
    # Module B (intraoral photos)
    "photo_crack": {"file": "best_crack.pt", "imgsz": 960, "title": "Intraoral microfracture model", "label": "Microfracture"},
    "photo_wear": {"file": "best_wear.pt", "imgsz": 960, "title": "Intraoral tooth wear model (AlphaDent)", "label": "Bruxism wear"},
    # Locates fillings and crowns; its crops go to the LLM for the marginal gap check (not shown as findings)
    "photo_restoration": {"file": "best_fc.pt", "imgsz": 960, "title": "Filling and crown locator (AlphaDent)"},
    "panoramic_teeth": {"file": "best_teeth.pt", "imgsz": 960, "title": "Tooth numbering model (DENTEX, FDI)"},
}
# Which modules run for each image type.
ROUTES = {
    "bitewing": ["periapical"],          # no bitewing-trained model: the intraoral X-ray (periapical) model is the closest
    "periapical": ["periapical"],
    "xray": ["periapical"],               # auto: close-up intraoral X-ray (bitewing or periapical)
    "panoramic": ["panoramic_disease", "bitewing", "panoramic_bone"],  # two caries models, duplicates merged
    "photo": ["photo_crack", "photo_wear"],
}
MODALITY_TITLES = {"bitewing": "Bitewing X-ray", "periapical": "Periapical X-ray",
                   "xray": "Intraoral X-ray (bitewing / periapical)", "panoramic": "Panoramic X-ray",
                   "photo": "Intraoral photo"}
SAM_WEIGHTS = os.environ.get("SAM_MODEL", "sam2.1_t.pt")   # SAM 2.1 tiny: runs on a normal PC
SAM_ENABLED = os.environ.get("SAM_ENABLED", "1") != "0"
MAX_SAM_BOXES = 40
DECISIONS = ("Accept", "Modify", "Reject")
DISCLAIMER = "Decision support only. Final diagnosis by the dentist."

# ----------------------------------------------------------------------------
# Detector (YOLOv8)
# ----------------------------------------------------------------------------
_detector = None          # test override: fn(image, conf, key) -> [(x1,y1,x2,y2,conf,label,class_id)]
_missing_for_tests = set()
_yolo_cache = {}
_detect_lock = threading.Lock()


def set_detector(fn, missing=()):
    """Used by tests: replace the YOLO modules with a fake function."""
    global _detector, _missing_for_tests
    _detector = fn
    _missing_for_tests = set(missing)


def model_path(key):
    return os.path.join(APP_DIR, MODEL_SPECS[key]["file"])


def model_available(key):
    if _detector is not None:
        return key not in _missing_for_tests
    return os.path.exists(model_path(key))


def models_status():
    return {key: model_available(key) for key in MODEL_SPECS}


def _label_for(key, names, cls_id):
    spec = MODEL_SPECS[key]
    if spec.get("label"):
        return spec["label"]
    name = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(names[cls_id])
    return str(name).replace("_", " ").title()


def _run_model(image, conf, key):
    """Run one detection module. Returns [(x1, y1, x2, y2, conf, label, class_id)]."""
    if _detector is not None:
        return list(_detector(image, conf, key))
    if key not in _yolo_cache:
        from ultralytics import YOLO
        _yolo_cache[key] = YOLO(model_path(key))
    yolo = _yolo_cache[key]
    result = yolo.predict(image, conf=conf, imgsz=MODEL_SPECS[key]["imgsz"], verbose=False)[0]
    out = []
    if result.boxes is not None and len(result.boxes) > 0:
        xyxy = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        clss = result.boxes.cls.cpu().numpy()
        for (x1, y1, x2, y2), c, k in zip(xyxy, confs, clss):
            k = int(k)
            out.append((float(x1), float(y1), float(x2), float(y2), float(c), _label_for(key, result.names, k), k))
    return out


def load_detector():
    """Load every module whose weights file exists (so the first request is fast)."""
    for key in MODEL_SPECS:
        if model_available(key) and _detector is None and key not in _yolo_cache:
            from ultralytics import YOLO
            _yolo_cache[key] = YOLO(model_path(key))


def classify_modality(image):
    """Very simple image-type router: colour photo / panoramic X-ray / intraoral X-ray (bitewing or periapical)."""
    w, h = image.size
    small = image.convert("RGB").resize((96, max(8, int(96 * h / max(w, 1)))))
    a = np.asarray(small).astype("int16")
    colour = float((np.abs(a[..., 0] - a[..., 1]) + np.abs(a[..., 1] - a[..., 2])).mean())
    if colour > 14:
        return "photo"
    return "panoramic" if w / max(h, 1) >= 1.6 else "xray"


def position_label(cx, cy):
    col = "left" if cx < 33.4 else ("right" if cx > 66.6 else "center")
    row = "upper" if cy < 33.4 else ("lower" if cy > 66.6 else "middle")
    if row == "middle" and col == "center":
        return "center of the image"
    return f"{row} {col} of the image"


def _clamp(v, lo=0.0, hi=100.0):
    return max(lo, min(hi, v))


def _jpeg(img, max_side, quality=88):
    img = img.copy()
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


# ----------------------------------------------------------------------------
# LLM (Gemini)
# ----------------------------------------------------------------------------
class LLMUnavailable(Exception):
    pass


_llm_override = None


def set_llm(fn):
    """fn(system, parts) -> str. Used by tests."""
    global _llm_override
    _llm_override = fn


def llm_configured():
    return _llm_override is not None or bool(os.environ.get("GEMINI_API_KEY"))


def _short(e):
    msg = " ".join(str(e).split())
    key = os.environ.get("GEMINI_API_KEY", "")
    if key:
        msg = msg.replace(key, "***")
    return msg[:220]


def _parse_json(text):
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S).strip()
    try:
        obj = json.loads(text)
    except ValueError:
        a, b = text.find("{"), text.rfind("}")
        if a == -1 or b <= a:
            raise ValueError("The LLM reply was not JSON")
        obj = json.loads(text[a:b + 1])
    if not isinstance(obj, dict):
        raise ValueError("The LLM reply was not a JSON object")
    return obj


def call_llm_json(system, parts):
    """parts: list of str or {"data": bytes, "mime": "image/jpeg"}."""
    if _llm_override is not None:
        return _parse_json(_llm_override(system, parts))
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise LLMUnavailable("GEMINI_API_KEY is not set")
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=key)
    contents = []
    for p in parts:
        if isinstance(p, str):
            contents.append(p)
        else:
            contents.append(types.Part.from_bytes(data=p["data"], mime_type=p.get("mime", "image/jpeg")))
    cfg = types.GenerateContentConfig(system_instruction=system,
                                      response_mime_type="application/json",
                                      temperature=0.2)
    last = None
    for attempt in range(2):
        try:
            resp = client.models.generate_content(model=GEMINI_MODEL, contents=contents, config=cfg)
            return _parse_json(resp.text)
        except Exception as e:  # network, quota, bad JSON ...
            last = e
            msg = str(e)
            transient = any(t in msg for t in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE"))
            if attempt == 0 and transient:
                time.sleep(4)
                continue
            break
    raise LLMUnavailable(_short(last))


SYSTEM_PROMPT = """You are a clinical documentation assistant inside a dental image decision-support tool.
Computer-vision models (YOLOv8) have flagged areas of a dental X-ray or intraoral photograph that may show caries, impacted teeth, periapical lesions, bone loss, microfractures (cracks) or tooth wear (bruxism).
A licensed dentist reviews every flag and makes all decisions. Your job is to write a short, structured review for the dentist.

Rules:
- Use only the detections and the dentist inputs you are given. Never invent findings, tooth numbers, measurements, patient details or history.
- When a finding has "fdi_teeth", name those teeth in its location with the FDI number (for example "tooth 36 (FDI)"). They come from a separate tooth numbering model, so add "as numbered by the model" once in the explanation. When a finding has no "fdi_teeth", do not give a tooth number.
- "position_in_image" is the side of the IMAGE as seen on screen, not the patient's side. On panoramic, bitewing and periapical X-rays the patient's right is on the image's left. Never call an image side the patient's left or right; write it as given (for example "lower right of the image").
- Use cautious wording such as "suspected", "possible" and "appears". Never state a diagnosis.
- You may describe what is visible in the supplied image or crops, but say clearly when the image or a crop does not allow a judgment.
- A finding labelled Restoration is an existing filling, crown, amalgam or implant. It is context, not a disease: never describe it as a problem.
- A finding labelled Marginal gap comes from a separate image-based check of a filling or crown crop, not from a trained detector. Its box marks the whole restoration, not the gap itself. Describe it as possible, with low certainty.
- Do not comment on conditions that are not in the findings list, except to say they were not assessed.
- Recommendations are limited to suggestions for the dentist's own verification (for example clinical examination, comparison with earlier images, additional imaging if the dentist considers it appropriate). Do not recommend specific treatments or drugs.
- Structure: the summary names the image type and lists the finding types found, most clinically important first (for example caries and periapical lesions before restoration context).
- Each observation says what is visible in the crop or image (shape, position relative to neighbouring teeth or bone, contrast) in 1-2 plain sentences, then what the dentist should check. Do not repeat the same sentence for several findings.
- Each confidence_comment explains the score in plain words: a score is the model's own confidence in its detection, not the probability that the disease is present. Scores below 0.40 are weak and should be called weak.
- The explanation says in simple language what the models did (found areas, outlined them) and how to read the scores and colours.
- Give 3 to 5 recommendations, each tied to the finding types actually present (for example: "check the flagged area clinically and with a probe", "compare with an earlier image if one exists", "consider an additional view if the dentist finds the image unclear"). No generic filler.
- The limitations always mention that the result is a suggestion from AI models, that image quality or angle can affect it, and that only the listed conditions were assessed.
- Keep the text concise and in plain English.
- Reply with one JSON object only, exactly in the schema you are given."""

SCHEMA_TEXT = """JSON schema (reply with this object and nothing else):
{
  "summary": "1-2 sentences",
  "findings": [
    {"id": <number from the findings list>, "location": "approximate location in the image",
     "observation": "1-2 sentences", "confidence_comment": "short comment on the confidence score"}
  ],
  "explanation": "2-4 sentences explaining what the model detected and how to read the scores",
  "recommendations": ["short suggestion for the dentist's verification", "..."],
  "limitations": "1-2 sentences"
}"""


def _findings_payload(boxes):
    return [{"id": b["id"], "class": b["label"], "confidence": b["conf"], "position_in_image": b["position"],
             "box_percent_of_image": {"x": b["x"], "y": b["y"], "w": b["w"], "h": b["h"]},
             **({"note": b["note"]} if b.get("note") else {}),
             **({"fdi_teeth": b["teeth"]} if b.get("teeth") else {})}
            for b in boxes[:MAX_LLM_FINDINGS]]


# ----------------------------------------------------------------------------
# Report helpers
# ----------------------------------------------------------------------------
def _txt(v, n=700):
    return str(v).strip()[:n] if v is not None else ""


def _clean_decisions(decisions, boxes):
    ids = {b["id"] for b in boxes}
    out = []
    for d in decisions or []:
        try:
            fid = int(d.get("id"))
        except (TypeError, ValueError):
            continue
        dec = str(d.get("decision", "")).strip().capitalize()
        if fid in ids and dec in DECISIONS:
            out.append({"id": fid, "decision": dec, "note": _txt(d.get("note", ""), 300)})
    return out


def _dec_map(decisions):
    return {d["id"]: d for d in (decisions or [])}


STATUS = {"Accept": "confirmed", "Modify": "modified"}

TEMPLATE_EXPLANATION = ("The detection models (YOLOv8) mark areas of the image that may show the listed findings. "
                        "Each score is the model's confidence between 0 and 1. A higher score means the model is more "
                        "sure, but it is not a diagnosis.")
TEMPLATE_LIMITATIONS = ("The models detect only the listed classes and do not identify tooth numbers or other conditions. "
                        "They have not been clinically validated.")
TEMPLATE_RECS = ["Verify every flagged area clinically and on the original image.",
                 "Compare with earlier images if they are available.",
                 "Record your decision for each finding."]


def _label_counts(boxes):
    counts = {}
    for b in boxes:
        counts[b["label"]] = counts.get(b["label"], 0) + 1
    return ", ".join(f"{n} {name}" for name, n in counts.items())


def template_report(boxes, thr, decisions=None):
    """Fixed-template report. Used when the LLM is unavailable or there are no findings."""
    dm = _dec_map(decisions)
    findings, dismissed = [], []
    for b in boxes:
        d = dm.get(b["id"])
        dec = d["decision"] if d else None
        if dec == "Reject":
            dismissed.append(b["id"])
            continue
        obs = f"Area flagged by the detection model as {b['label']} with confidence {b['conf']:.2f}."
        if dec == "Modify" and d["note"]:
            obs = f"Modified by the dentist: {d['note']}"
        findings.append({"id": b["id"], "location": b["position"], "observation": obs,
                         "confidence_comment": "", "status": STATUS.get(dec, "pending"),
                         "dentist_note": d["note"] if d else ""})
    n = len(boxes)
    if n == 0:
        summary = f"No suspected areas were found above the {thr:.2f} confidence threshold."
    elif dm:
        c = sum(1 for d in dm.values() if d["decision"] == "Accept")
        m = sum(1 for d in dm.values() if d["decision"] == "Modify")
        r = sum(1 for d in dm.values() if d["decision"] == "Reject")
        summary = (f"The dentist reviewed {len(dm)} of {n} flagged area(s): "
                   f"{c} confirmed, {m} modified, {r} dismissed.")
    else:
        summary = (f"The models flagged {n} suspected area(s) ({_label_counts(boxes)}) above the "
                   f"{thr:.2f} confidence threshold.")
    return {"summary": summary, "findings": findings, "dismissed": dismissed,
            "explanation": TEMPLATE_EXPLANATION, "recommendations": list(TEMPLATE_RECS),
            "limitations": TEMPLATE_LIMITATIONS}


def normalize_report(raw, boxes, decisions=None):
    """Validate the LLM JSON and enforce the dentist's decisions in code."""
    dm = _dec_map(decisions)
    ids = {b["id"] for b in boxes}
    by_id = {b["id"]: b for b in boxes}
    findings, seen = [], set()
    raw_f = raw.get("findings")
    for f in raw_f if isinstance(raw_f, list) else []:
        if not isinstance(f, dict):
            continue
        try:
            fid = int(f.get("id"))
        except (TypeError, ValueError):
            continue
        if fid not in ids or fid in seen:
            continue
        d = dm.get(fid)
        dec = d["decision"] if d else None
        if dec == "Reject":
            continue
        seen.add(fid)
        findings.append({"id": fid,
                         "location": _txt(f.get("location"), 60) or by_id[fid]["position"],
                         "observation": _txt(f.get("observation")),
                         "confidence_comment": _txt(f.get("confidence_comment"), 300),
                         "status": STATUS.get(dec, "pending"),
                         "dentist_note": d["note"] if d else ""})
    dismissed = []
    for b in boxes:
        d = dm.get(b["id"])
        dec = d["decision"] if d else None
        if dec == "Reject":
            dismissed.append(b["id"])
        elif b["id"] not in seen:
            findings.append({"id": b["id"], "location": b["position"],
                             "observation": "Flagged by the detection model. No AI comment was written for this area.",
                             "confidence_comment": "", "status": STATUS.get(dec, "pending"),
                             "dentist_note": d["note"] if d else ""})
    findings.sort(key=lambda f: f["id"])
    recs = raw.get("recommendations")
    if isinstance(recs, str):
        recs = [recs]
    recs = [_txt(r, 300) for r in recs if str(r).strip()] if isinstance(recs, list) else []
    return {"summary": _txt(raw.get("summary")) or "No summary was written.",
            "findings": findings, "dismissed": dismissed,
            "explanation": _txt(raw.get("explanation")) or TEMPLATE_EXPLANATION,
            "recommendations": recs[:8] or list(TEMPLATE_RECS),
            "limitations": _txt(raw.get("limitations")) or TEMPLATE_LIMITATIONS}


# ----------------------------------------------------------------------------
# Graph nodes
# ----------------------------------------------------------------------------
class AgentState(TypedDict, total=False):
    image: Any
    threshold: float
    boxes: list
    crops: dict
    full_jpeg: bytes
    include_images: bool
    report: dict
    report_source: str
    llm_error: str
    previous: dict
    decisions: list
    notes: str
    image_type: str
    modality: str
    models_used: list
    route_notes: list
    teeth_map: list


def route_node(state):
    """Image routing: pick the image type, unless the user chose one."""
    chosen = str(state.get("image_type") or "auto").lower()
    modality = chosen if chosen in ROUTES else classify_modality(state["image"])
    return {"modality": modality}


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def dedupe_detections(dets, iou_thr=0.5):
    """Merge duplicates: same class from different models on the same area -> keep the most confident."""
    kept = []
    for d in sorted(dets, key=lambda d: -d[4]):
        if any(k[5] == d[5] and k[-1] != d[-1] and _iou(k, d) >= iou_thr for k in kept):
            continue
        kept.append(d)
    return kept


def detect_node(state):
    image = state["image"]
    w, h = image.size
    thr, modality = float(state["threshold"]), state["modality"]
    dets, used, notes = [], [], []
    for key in ROUTES.get(modality, []):
        if not model_available(key):
            notes.append(f"{MODEL_SPECS[key]['title']} skipped: {MODEL_SPECS[key]['file']} was not found.")
            continue
        with _detect_lock:
            found = _run_model(image, thr, key)
        used.append(MODEL_SPECS[key]["title"])
        dets += [d + (key,) for d in found]
    if modality == "photo":
        notes.append("Module B (photos) covers microfractures and bruxism wear detection.")
    dets = dedupe_detections(dets)
    dets.sort(key=lambda d: -d[4])
    if modality in ("xray", "bitewing"):
        notes.append("Bitewing and other intraoral X-rays are analysed with the intraoral (periapical) X-ray model.")
    if modality in ("xray", "periapical", "bitewing"):
        notes.append("Restoration means an existing filling, crown, amalgam or implant. It is shown for context and is not a disease.")
    boxes = []
    for i, (x1, y1, x2, y2, c, label, cls_id, key) in enumerate(dets, 1):
        x, y = _clamp(x1 / w * 100), _clamp(y1 / h * 100)
        bw = _clamp((x2 - x1) / w * 100, 0.0, 100.0 - x)
        bh = _clamp((y2 - y1) / h * 100, 0.0, 100.0 - y)
        boxes.append({"id": i, "x": round(x, 3), "y": round(y, 3), "w": round(bw, 3),
                      "h": round(bh, 3), "conf": round(float(c), 4), "label": label,
                      "class_id": int(cls_id), "model": key,
                      "position": position_label(x + bw / 2, y + bh / 2)})
    return {"boxes": boxes, "models_used": used, "route_notes": notes}


# ----------------------------------------------------------------------------
# Tooth numbering (panoramic X-rays): FDI number for each finding
# ----------------------------------------------------------------------------
TEETH_CONF = 0.30
MAX_TEETH_PER_FINDING = 4
MIN_TEETH_FOR_FILTER = 10  # only filter when the tooth model clearly worked on this image


def assign_teeth(boxes, teeth):
    """boxes: findings in percent; teeth: [(x1, y1, x2, y2, conf, label)] in percent. Adds b["teeth"]."""
    for b in boxes:
        bx1, by1, bx2, by2 = b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]
        area_b = max(b["w"] * b["h"], 1e-6)
        hits = []
        for (tx1, ty1, tx2, ty2, c, lab) in teeth:
            iw, ih = min(bx2, tx2) - max(bx1, tx1), min(by2, ty2) - max(by1, ty1)
            if iw <= 0 or ih <= 0:
                continue
            inter = iw * ih
            area_t = max((tx2 - tx1) * (ty2 - ty1), 1e-6)
            if inter / area_b >= 0.25 or inter / area_t >= 0.5:
                hits.append((inter / area_b + inter / area_t, str(lab)))
        hits.sort(reverse=True)
        nums = []
        for sc, lab in hits:
            if sc < 0.5 * hits[0][0]:  # keep only teeth that overlap about as much as the best one
                break
            if lab.isdigit() and lab not in nums:
                nums.append(lab)
        if nums:
            b["teeth"] = sorted(nums[:MAX_TEETH_PER_FINDING], key=int)
    return boxes


def teeth_node(state):
    if state.get("modality") != "panoramic" or not state.get("boxes"):
        return {}
    notes = list(state.get("route_notes", []))
    if not model_available("panoramic_teeth"):
        return {}
    image = state["image"]
    w, h = image.size
    with _detect_lock:
        found = _run_model(image, TEETH_CONF, "panoramic_teeth")
    teeth = [(x1 / w * 100, y1 / h * 100, x2 / w * 100, y2 / h * 100, c, lab) for (x1, y1, x2, y2, c, lab, _) in found]
    boxes = assign_teeth([dict(b) for b in state["boxes"]], teeth)
    removed = 0
    if len(teeth) >= MIN_TEETH_FOR_FILTER:
        # A caries, lesion or impaction box that touches no tooth at all is almost always a false alarm.
        kept = [b for b in boxes if b.get("teeth") or b.get("model") not in ("panoramic_disease", "bitewing")]
        removed = len(boxes) - len(kept)
        boxes = kept
        for i, b in enumerate(boxes, 1):
            b["id"] = i
    n = sum(1 for b in boxes if b.get("teeth"))
    notes.append(f"Tooth numbers (FDI) added to {n} of {len(boxes)} findings by the tooth numbering model; check them on the image.")
    if removed:
        notes.append(f"{removed} disease area(s) that did not touch any tooth were removed as likely false alarms.")
    used = list(state.get("models_used", [])) + [MODEL_SPECS["panoramic_teeth"]["title"]]
    return {"boxes": boxes, "route_notes": notes, "models_used": used, "teeth_map": teeth}


# ----------------------------------------------------------------------------
# Marginal gap check (Module B): locate fillings/crowns, ask the LLM about each crop
# ----------------------------------------------------------------------------
GAP_RESTORATION_CONF = 0.35
MAX_GAP_CROPS = 6
GAP_CONF = {"low": 0.40, "medium": 0.60, "high": 0.80}
GAP_SYSTEM = """You assist a dentist who reviews intraoral photographs.
Each image is a close-up crop of one existing filling or crown. Decide whether a marginal gap is visible: a dark line, step, open space or chipped edge between the restoration and the tooth at the restoration margin.
Be conservative. Answer "no" for normal margins, shadows, saliva reflections, gum lines and colour differences. Answer "unclear" when the crop is too small, blurred or dark.
Never describe other conditions. Reply with one JSON object only."""
GAP_TASK = ('Check each crop and reply exactly in this schema: {"results": [{"id": <crop number>, "gap": "yes" | "no" | "unclear", '
            '"certainty": "low" | "medium" | "high", "note": "at most 15 words"}]}')


def gap_flags(raw, kept):
    """kept: [(crop_id, (x1, y1, x2, y2), label)]. Returns the crops the LLM flagged as having a gap."""
    by_id = {k[0]: k for k in kept}
    out = []
    results = raw.get("results") if isinstance(raw, dict) else None
    for r in (results if isinstance(results, list) else []):
        if not isinstance(r, dict):
            continue
        try:
            cid = int(r.get("id"))
        except (TypeError, ValueError):
            continue
        if cid in by_id and str(r.get("gap", "")).strip().lower() == "yes":
            cert = str(r.get("certainty", "low")).strip().lower()
            out.append((by_id[cid][1], by_id[cid][2], cert if cert in GAP_CONF else "low", _txt(r.get("note"), 120)))
    return out


def gapcheck_node(state):
    """Marginal gaps: a filling/crown locator plus an LLM check of each crop. Photos only."""
    if state.get("modality") != "photo":
        return {}
    notes = list(state.get("route_notes", []))

    def done(msg):
        notes.append(msg)
        return {"route_notes": notes}

    if not model_available("photo_restoration"):
        return done("Marginal gaps were not assessed: best_fc.pt (filling and crown locator) was not found.")
    if not llm_configured():
        return done("Marginal gaps were not assessed: the LLM (Gemini) is not configured.")
    if not state.get("include_images", True):
        return done("Marginal gaps were not assessed: sending images to Gemini is turned off.")
    image = state["image"]
    w, h = image.size
    with _detect_lock:
        found = _run_model(image, GAP_RESTORATION_CONF, "photo_restoration")
    found = sorted(found, key=lambda d: -d[4])[:MAX_GAP_CROPS]
    if not found:
        return done("Marginal gap check: no filling or crown was located in the photo.")
    parts, kept = [GAP_TASK], []
    for i, (x1, y1, x2, y2, c, label, cls_id) in enumerate(found, 1):
        pad = 0.20 * max(x2 - x1, y2 - y1) + 6
        box = (max(0, int(x1 - pad)), max(0, int(y1 - pad)), min(w, int(x2 + pad) + 1), min(h, int(y2 + pad) + 1))
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        kept.append((i, (x1, y1, x2, y2), label))
        parts.append(f"Crop {i} ({label}):")
        parts.append({"data": _jpeg(image.crop(box), 512), "mime": "image/jpeg"})
    if not kept:
        return done("Marginal gap check: no usable crop.")
    try:
        raw = call_llm_json(GAP_SYSTEM, parts)
    except Exception as e:                      # never block the analysis
        return done("Marginal gap check failed: " + _short(e))
    boxes = state.get("boxes", [])
    next_id = max([b["id"] for b in boxes], default=0) + 1
    flagged = gap_flags(raw, kept)
    for (x1, y1, x2, y2), label, cert, note in flagged:
        x, y = _clamp(x1 / w * 100), _clamp(y1 / h * 100)
        bw, bh = _clamp((x2 - x1) / w * 100, 0.0, 100.0 - x), _clamp((y2 - y1) / h * 100, 0.0, 100.0 - y)
        boxes.append({"id": next_id, "x": round(x, 3), "y": round(y, 3), "w": round(bw, 3), "h": round(bh, 3),
                      "conf": GAP_CONF[cert], "label": "Marginal gap", "class_id": 0, "model": "gap_llm",
                      "position": position_label(x + bw / 2, y + bh / 2),
                      "note": f"LLM check of a {label.lower()} crop ({cert} certainty). {note}".strip()})
        next_id += 1
    notes.append(f"Marginal gap check (LLM on filling and crown crops): {len(flagged)} of {len(kept)} flagged. "
                 "The box marks the whole restoration, the score is a rough LLM estimate, and the dentist must verify it.")
    return {"boxes": boxes, "route_notes": notes}


# ----------------------------------------------------------------------------
# Normalisation: DICOM -> PNG and CLAHE contrast enhancement
# ----------------------------------------------------------------------------
def _is_dicom(data, filename):
    return str(filename).lower().endswith((".dcm", ".dicom")) or data[128:132] == b"DICM"


def _to_uint8(arr, window=None):
    """Scale a 2-D array to 0..255. window=(centre, width) uses the DICOM window, else 0.5-99.5 percentiles."""
    a = arr.astype("float64")
    if window and window[1] > 1:
        lo, hi = window[0] - window[1] / 2.0, window[0] + window[1] / 2.0
    else:
        lo, hi = np.percentile(a, 0.5), np.percentile(a, 99.5)
    if hi <= lo:
        hi = lo + 1.0
    return (np.clip((a - lo) / (hi - lo), 0, 1) * 255).astype("uint8")


def dicom_array_to_image(arr, photometric="MONOCHROME2", slope=1.0, intercept=0.0, window=None):
    """Pure-numpy part of the DICOM conversion (kept separate so it can be tested)."""
    arr = np.asarray(arr)
    if arr.ndim == 3 and arr.shape[-1] == 3:                       # colour DICOM
        return Image.fromarray(_to_uint8(arr).astype("uint8"), "RGB")
    if arr.ndim == 3:                                               # multi-frame: first frame
        arr = arr[0]
    arr = arr.astype("float64") * float(slope) + float(intercept)
    gray = _to_uint8(arr, window)
    if str(photometric).upper() == "MONOCHROME1":                   # inverted scale
        gray = 255 - gray
    return Image.fromarray(gray, "L").convert("RGB")


def dicom_to_image(data):
    try:
        import pydicom
    except ImportError:
        raise ValueError("DICOM support needs the pydicom package (pip install pydicom).")
    try:
        ds = pydicom.dcmread(io.BytesIO(data), force=True)
        arr = ds.pixel_array
    except Exception:
        raise ValueError("The DICOM file could not be read.")

    def first(v, default):
        try:
            return float(v[0] if hasattr(v, "__len__") and not isinstance(v, (str, bytes)) else v)
        except Exception:
            return default
    window = None
    if hasattr(ds, "WindowCenter") and hasattr(ds, "WindowWidth"):
        window = (first(ds.WindowCenter, 0.0), first(ds.WindowWidth, 0.0))
    return dicom_array_to_image(arr, getattr(ds, "PhotometricInterpretation", "MONOCHROME2"),
                                first(getattr(ds, "RescaleSlope", 1.0), 1.0),
                                first(getattr(ds, "RescaleIntercept", 0.0), 0.0), window)


def load_image(data, filename):
    """Returns (RGB image, was_dicom)."""
    if _is_dicom(data, filename):
        return dicom_to_image(data), True
    try:
        return Image.open(io.BytesIO(data)).convert("RGB"), False
    except Exception:
        raise ValueError("The file is not a readable image")


def apply_clahe(image, clip=2.0, tiles=8):
    """CLAHE on the lightness channel only (colours stay the same). Returns the image, or None if OpenCV is missing."""
    try:
        import cv2
    except ImportError:
        return None
    lab = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(lab[..., 0])
    return Image.fromarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))


def _png_bytes(image):
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


# ----------------------------------------------------------------------------
# SAM 2: precise boundaries for the detected boxes
# ----------------------------------------------------------------------------
_segmenter = None         # test override: fn(image, boxes_xyxy) -> [list of (x, y) pixel points or None]
_sam_cache = {}
_sam_state = {"error": ""}


def set_segmenter(fn):
    global _segmenter
    _segmenter = fn


def _simplify(points, w, h, max_points=60):
    """Shrink a mask outline to at most max_points and convert it to percent coordinates."""
    pts = [(float(x), float(y)) for x, y in points]
    if len(pts) < 3:
        return None
    step = max(1, len(pts) // max_points)
    pts = pts[::step]
    return [[round(_clamp(x / w * 100), 2), round(_clamp(y / h * 100), 2)] for x, y in pts]


def _run_sam(image, boxes_xyxy):
    """Returns one outline (list of pixel points) or None for every input box."""
    if _segmenter is not None:
        return list(_segmenter(image, boxes_xyxy))
    if "m" not in _sam_cache:
        from ultralytics import SAM
        _sam_cache["m"] = SAM(SAM_WEIGHTS)       # weights download automatically the first time
    res = _sam_cache["m"](image, bboxes=[list(map(float, b)) for b in boxes_xyxy], verbose=False)[0]
    outlines = []
    xy = res.masks.xy if res.masks is not None else []
    for i in range(len(boxes_xyxy)):
        outlines.append(xy[i] if i < len(xy) and len(xy[i]) >= 3 else None)
    return outlines


def sam_available():
    return SAM_ENABLED and not _sam_state["error"]


def segment_node(state):
    """SAM 2 boundaries. If SAM 2 fails the boxes stay and a note explains why."""
    boxes = state.get("boxes", [])
    notes = list(state.get("route_notes", []))
    if not boxes or not SAM_ENABLED:
        return {}
    image = state["image"]
    w, h = image.size
    todo = boxes[:MAX_SAM_BOXES]
    xyxy = [(b["x"] / 100 * w, b["y"] / 100 * h, (b["x"] + b["w"]) / 100 * w, (b["y"] + b["h"]) / 100 * h)
            for b in todo]
    try:
        with _detect_lock:
            outlines = _run_sam(image, xyxy)
        used = 0
        for b, o in zip(todo, outlines):
            poly = _simplify(o, w, h) if o is not None else None
            if poly:
                b["poly"] = poly
                used += 1
        _sam_state["error"] = ""
        notes.append(f"SAM 2 outlined {used} of {len(boxes)} areas.")
    except Exception as e:                      # never block the analysis
        _sam_state["error"] = _short(e)
        notes.append("SAM 2 is not available, so boxes are shown instead of masks.")
    return {"boxes": boxes, "route_notes": notes}


def crops_node(state):
    image = state["image"]
    w, h = image.size
    crops = {}
    for b in state.get("boxes", [])[:MAX_LLM_FINDINGS]:
        x1, y1 = b["x"] / 100 * w, b["y"] / 100 * h
        x2, y2 = x1 + b["w"] / 100 * w, y1 + b["h"] / 100 * h
        pad = 0.35 * max(x2 - x1, y2 - y1) + 8
        box = (max(0, int(x1 - pad)), max(0, int(y1 - pad)), min(w, int(x2 + pad) + 1), min(h, int(y2 + pad) + 1))
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        crops[b["id"]] = _jpeg(image.crop(box), 384)
    return {"crops": crops, "full_jpeg": _jpeg(image, 1024)}


def draft_node(state):
    boxes, thr = state.get("boxes", []), float(state["threshold"])
    if not boxes:
        return {"report": template_report(boxes, thr), "report_source": "template (no findings)"}
    use_images = bool(state.get("include_images", True))
    intro = ("TASK: DRAFT the review.\n"
             f"Image type: {MODALITY_TITLES.get(state.get('modality'), 'dental image')}.\n"
             f"Detection confidence threshold: {thr:.2f}\n"
             "Findings from the detection model:\n"
             + json.dumps(_findings_payload(boxes), indent=1) + "\n")
    if len(boxes) > MAX_LLM_FINDINGS:
        intro += (f"{len(boxes) - MAX_LLM_FINDINGS} more lower-confidence area(s) are not listed here.\n")
    parts = [intro + SCHEMA_TEXT]
    if use_images and state.get("full_jpeg"):
        parts.append("Full image:")
        parts.append({"data": state["full_jpeg"], "mime": "image/jpeg"})
        for fid, data in (state.get("crops") or {}).items():
            parts.append(f"Crop of finding #{fid}:")
            parts.append({"data": data, "mime": "image/jpeg"})
    else:
        parts.append("No images are attached. Write the review from the findings list only.")
    try:
        raw = call_llm_json(SYSTEM_PROMPT, parts)
        return {"report": normalize_report(raw, boxes), "report_source": f"Gemini ({GEMINI_MODEL})"}
    except Exception as e:
        return {"report": template_report(boxes, thr), "report_source": "template (LLM unavailable)",
                "llm_error": _short(e)}


def revise_node(state):
    boxes, thr = state.get("boxes", []), float(state["threshold"])
    decisions, notes = state.get("decisions", []), _txt(state.get("notes", ""), 500)
    if not boxes:
        return {"report": template_report(boxes, thr, decisions), "report_source": "template (no findings)"}
    prompt = ("TASK: REVISE the report using the dentist's review.\n"
              "Findings from the detection model:\n" + json.dumps(_findings_payload(boxes), indent=1) + "\n\n"
              "Previous draft:\n" + json.dumps(state.get("previous") or {}, indent=1) + "\n\n"
              "Dentist decisions per finding (id, decision, note):\n" + json.dumps(decisions, indent=1) + "\n\n"
              f"Dentist general notes: {notes or '(none)'}\n\n"
              "How to apply the decisions:\n"
              "- Accept: keep the finding and say the dentist confirmed it.\n"
              "- Modify: follow the dentist's note exactly. If there is no note, say it was marked as modified without details.\n"
              "- Reject: remove the finding from the findings list. Mention in the summary that it was dismissed by the dentist. "
              "Do not describe a dismissed area as caries.\n"
              "- Findings without a decision stay as pending.\n"
              "- The dentist's notes override the model's observations.\n"
              "- Do not add findings that are not in the findings list.\n\n" + SCHEMA_TEXT)
    try:
        raw = call_llm_json(SYSTEM_PROMPT, [prompt])
        return {"report": normalize_report(raw, boxes, decisions), "report_source": f"Gemini ({GEMINI_MODEL})"}
    except Exception as e:
        return {"report": template_report(boxes, thr, decisions), "report_source": "template (LLM unavailable)",
                "llm_error": _short(e)}


def _build_graph(nodes):
    g = StateGraph(AgentState)
    prev = START
    for name, fn in nodes:
        g.add_node(name, fn)
        g.add_edge(prev, name)
        prev = name
    g.add_edge(prev, END)
    return g.compile()


DETECT_GRAPH = _build_graph([("route", route_node), ("detect", detect_node), ("teeth", teeth_node), ("segment", segment_node),
                            ("gapcheck", gapcheck_node), ("crops", crops_node)])
REPORT_GRAPH = _build_graph([("draft", draft_node)])
REVISE_GRAPH = _build_graph([("revise", revise_node)])

# ----------------------------------------------------------------------------
# Sessions and public functions (used by server.py)
# ----------------------------------------------------------------------------
SESSIONS = OrderedDict()
_sessions_lock = threading.Lock()


def get_session(sid):
    with _sessions_lock:
        return SESSIONS[sid]  # KeyError if unknown


def analyze_image(data, filename, threshold, image_type="auto", clahe=False, send_images=True):
    image, was_dicom = load_image(data, filename)
    prep = []
    base_png = None
    if was_dicom:
        base_png = _png_bytes(image)
        data = base_png
        filename = os.path.splitext(filename)[0] + ".png"
        prep.append("DICOM converted to PNG.")
    if clahe:
        enhanced = apply_clahe(image)
        if enhanced is None:
            prep.append("CLAHE was skipped because OpenCV is not installed.")
        else:
            image = enhanced
            prep.append("CLAHE contrast enhancement applied before detection.")
    state = DETECT_GRAPH.invoke({"image": image, "threshold": float(threshold), "image_type": image_type,
                                 "include_images": bool(send_images)})
    sid = uuid.uuid4().hex[:12]
    session = {"id": sid, "filename": filename, "data": data, "size": image.size,
               "threshold": float(threshold), "boxes": state["boxes"],
               "crops": state.get("crops", {}), "full_jpeg": state.get("full_jpeg"),
               "modality": state["modality"], "report": None, "report_source": "",
               "view": _png_bytes(image) if (was_dicom or clahe) else None,
               "models": state.get("models_used", []), "notes": prep + state.get("route_notes", []),
               "image_type_title": MODALITY_TITLES[state["modality"]]}
    with _sessions_lock:
        SESSIONS[sid] = session
        while len(SESSIONS) > MAX_SESSIONS:
            SESSIONS.popitem(last=False)
    return {"analysis_id": sid, "image_name": filename, "width": image.size[0],
            "height": image.size[1], "threshold": float(threshold), "boxes": state["boxes"],
            "image_type": state["modality"], "image_type_title": MODALITY_TITLES[state["modality"]],
            "models": state.get("models_used", []), "notes": prep + state.get("route_notes", []),
            "view_url": f"/api/image/{sid}" if session["view"] else ""}


def get_view(sid):
    """PNG shown in the browser when the upload cannot be shown as it is (DICOM or CLAHE)."""
    return get_session(sid).get("view")


def draft_report(sid, include_images=True):
    s = get_session(sid)
    out = REPORT_GRAPH.invoke({"boxes": s["boxes"], "threshold": s["threshold"], "modality": s["modality"],
                               "crops": s["crops"], "full_jpeg": s["full_jpeg"],
                               "include_images": bool(include_images)})
    s["report"], s["report_source"] = out["report"], out["report_source"]
    return {"report": out["report"], "report_source": out["report_source"],
            "llm_error": out.get("llm_error", "")}


def revise_report(sid, decisions, notes=""):
    s = get_session(sid)
    clean = _clean_decisions(decisions, s["boxes"])
    out = REVISE_GRAPH.invoke({"boxes": s["boxes"], "threshold": s["threshold"],
                               "previous": s["report"], "decisions": clean, "notes": notes})
    s["report"], s["report_source"] = out["report"], out["report_source"]
    return {"report": out["report"], "report_source": out["report_source"],
            "llm_error": out.get("llm_error", "")}


def _yolo_label(b):
    cx, cy = (b["x"] + b["w"] / 2) / 100, (b["y"] + b["h"] / 2) / 100
    return f"{b.get('class_id', 0)} {cx:.6f} {cy:.6f} {b['w'] / 100:.6f} {b['h'] / 100:.6f}"


def save_decision(sid, decisions, dentist="", notes="", patient_code=""):
    s = get_session(sid)
    clean = _clean_decisions(decisions, s["boxes"])
    counts = {d: sum(1 for x in clean if x["decision"] == d) for d in DECISIONS}
    now = datetime.datetime.now()

    new_file = not os.path.exists(LOG_PATH)
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(LOG_FIELDS)
        w.writerow([now.strftime("%Y-%m-%d %H:%M:%S"), sid, s["filename"], f"{s['threshold']:.2f}",
                    len(s["boxes"]), counts["Accept"], counts["Modify"], counts["Reject"],
                    _txt(dentist, 40), _txt(notes, 500), s.get("report_source", "")])

    try:
        _save_record(sid, s, clean, dentist, notes, now, patient_code)
    except Exception as e:  # a record that cannot be written must not block saving the decision
        print("Could not save patient record:", _short(e))

    by_id = {b["id"]: b for b in s["boxes"]}
    cases = [d for d in clean if d["decision"] in ("Modify", "Reject")]
    if cases:
        os.makedirs(AL_IMAGES, exist_ok=True)
        ext = os.path.splitext(s["filename"])[1].lower()
        ext = ext if ext in (".png", ".jpg", ".jpeg") else ".jpg"
        image_file = f"{sid}{ext}"
        with open(os.path.join(AL_IMAGES, image_file), "wb") as f:
            f.write(s["data"])
        with open(AL_CASES, "a", encoding="utf-8") as f:
            for d in cases:
                b = by_id[d["id"]]
                f.write(json.dumps({
                    "timestamp": now.isoformat(timespec="seconds"), "analysis_id": sid,
                    "image_file": f"images/{image_file}", "source_image_name": s["filename"],
                    "finding_id": d["id"], "predicted_class": b["label"], "model": b.get("model", ""), "confidence": b["conf"],
                    "box_percent": {"x": b["x"], "y": b["y"], "w": b["w"], "h": b["h"]},
                    "yolo_label_predicted": _yolo_label(b),
                    "decision": d["decision"], "dentist_note": d["note"], "dentist": _txt(dentist, 40),
                    "suggested_action": ("add as a hard negative (empty label file)" if d["decision"] == "Reject"
                                         else "relabel the box manually using the dentist note"),
                }, ensure_ascii=False) + "\n")
    return {"ok": True, "active_learning_cases": len(cases), **{k.lower(): v for k, v in counts.items()}}


# ----------------------------------------------------------------------------
# Patient records (one folder per saved analysis)
# ----------------------------------------------------------------------------
RECORDS_DIR = os.path.join(APP_DIR, "records")
_SID_RE = re.compile(r"^[0-9a-f]{12}$")


def _record_dir(sid):
    if not _SID_RE.match(str(sid or "")):
        raise KeyError(sid)
    return os.path.join(RECORDS_DIR, sid)


def clean_patient_code(v):
    """Anonymous patient code only (letters, digits, - _ .), never a name."""
    return re.sub(r"[^A-Za-z0-9_.-]", "", str(v or ""))[:30]


def _save_record(sid, s, clean, dentist, notes, now, patient_code=""):
    d = _record_dir(sid)
    os.makedirs(d, exist_ok=True)
    if s.get("view"):
        image_file, data = "image.png", s["view"]
    else:
        ext = os.path.splitext(s["filename"])[1].lower()
        image_file, data = "image" + (ext if ext in (".png", ".jpg", ".jpeg") else ".jpg"), s["data"]
    with open(os.path.join(d, image_file), "wb") as f:
        f.write(data)
    rec = {"analysis_id": sid, "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"), "image_name": s["filename"],
           "image_file": image_file, "image_type": s.get("modality", ""), "image_type_title": s.get("image_type_title", ""),
           "models": s.get("models", []), "notes_pipeline": s.get("notes", []), "threshold": s["threshold"],
           "boxes": s["boxes"], "report": s.get("report"), "report_source": s.get("report_source", ""),
           "decisions": clean, "dentist": _txt(dentist, 40), "notes": _txt(notes, 500),
           "patient_code": clean_patient_code(patient_code)}
    with open(os.path.join(d, "record.json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=1)


def list_records():
    out, seen = [], set()
    if os.path.isdir(RECORDS_DIR):
        for sid in os.listdir(RECORDS_DIR):
            try:
                with open(os.path.join(_record_dir(sid), "record.json"), encoding="utf-8") as f:
                    r = json.load(f)
            except (KeyError, OSError, ValueError):
                continue
            dec = r.get("decisions", [])
            out.append({"analysis_id": sid, "timestamp": r.get("timestamp", ""), "image_name": r.get("image_name", ""),
                        "image_type_title": r.get("image_type_title", ""), "areas": len(r.get("boxes", [])),
                        "accepted": sum(1 for x in dec if x.get("decision") == "Accept"),
                        "modified": sum(1 for x in dec if x.get("decision") == "Modify"),
                        "rejected": sum(1 for x in dec if x.get("decision") == "Reject"),
                        "dentist": r.get("dentist", ""), "patient_code": r.get("patient_code", ""), "full": True})
            seen.add(sid)
    for row in read_history(10 ** 6):  # older saves (before records existed): summary only
        if row.get("analysis_id") in seen:
            continue
        out.append({"analysis_id": row.get("analysis_id", ""), "timestamp": row.get("timestamp", ""),
                    "image_name": row.get("image_name", ""), "image_type_title": "", "areas": row.get("areas", ""),
                    "accepted": row.get("accepted", ""), "modified": row.get("modified", ""),
                    "rejected": row.get("rejected", ""), "dentist": row.get("dentist", ""), "patient_code": "", "full": False})
    out.sort(key=lambda r: r["timestamp"], reverse=True)
    return out


def get_record(sid):
    try:
        with open(os.path.join(_record_dir(sid), "record.json"), encoding="utf-8") as f:
            return json.load(f)
    except OSError:
        raise KeyError(sid)


def record_image_path(sid):
    rec = get_record(sid)
    path = os.path.join(_record_dir(sid), os.path.basename(rec.get("image_file", "")))
    if not os.path.isfile(path):
        raise KeyError(sid)
    return path


def recent_learning_cases(n=20):
    if not os.path.exists(AL_CASES):
        return []
    rows = []
    with open(AL_CASES, encoding="utf-8") as f:
        for line in f:
            try:
                c = json.loads(line)
            except ValueError:
                continue
            rows.append({k: c.get(k) for k in ("timestamp", "source_image_name", "finding_id", "predicted_class",
                                                "confidence", "decision", "dentist_note", "suggested_action")})
    return rows[-n:][::-1]


# Results measured during development (shown on the Dataset & Training page).
MODEL_INFO = {
    "bitewing": {"task": "Caries in panoramic X-rays (second caries model, merged with DENTEX)", "module": "A", "data": "Roboflow dental-caries set (2,129 panoramic X-rays)",
                 "arch": "YOLOv8s, 640, 80 epochs", "split": "validation", "p": 0.749, "r": 0.631, "map50": 0.699, "map": None},
    "periapical": {"task": "Periapical lesions, caries, restorations", "module": "A",
                   "data": "Mendeley periapical database (916 X-rays, CC BY 4.0)", "arch": "YOLOv8s, 800",
                   "split": "test (92 images)", "p": 0.784, "r": 0.561, "map50": 0.616, "map": None},
    "panoramic_disease": {"task": "Caries, deep caries, periapical lesions, impacted teeth", "module": "A",
                          "data": "DENTEX panoramic X-rays", "arch": "YOLOv8s, 960", "split": "test (70 images)",
                          "p": 0.608, "r": 0.601, "map50": 0.621, "map": None},
    "panoramic_bone": {"task": "Bone loss", "module": "A", "data": "Roboflow bone-loss set", "arch": "YOLOv8s, 640",
                       "split": "test", "p": 0.619, "r": 0.836, "map50": 0.789, "map": 0.553},
    "photo_crack": {"task": "Microfractures (cracks)", "module": "B", "data": "Zenodo Dental Crack Dataset v2",
                    "arch": "YOLOv8s, 960", "split": "test (131 images)", "p": 0.537, "r": 0.364, "map50": 0.439, "map": 0.149},
    "photo_wear": {"task": "Bruxism wear", "module": "B", "data": "AlphaDent (abrasion class)", "arch": "YOLOv8s, 960",
                   "split": "test (147 images)", "p": 0.773, "r": 0.741, "map50": 0.827, "map": 0.746},
    "panoramic_teeth": {"task": "Numbers every tooth (FDI 11-48) so findings name their tooth", "module": "A",
                        "data": "DENTEX quadrant-enumeration X-rays (634, CC BY-NC-SA 4.0)", "arch": "YOLOv8s, 960, no left-right flip",
                        "split": "test (10% of images)", "p": 0.874, "r": 0.910, "map50": 0.929, "map": 0.554},
    "photo_restoration": {"task": "Locates fillings and crowns for the marginal gap check", "module": "B",
                          "data": "AlphaDent (filling and crown classes)", "arch": "YOLOv8s, 960",
                          "split": "validation", "p": 0.725, "r": 0.602, "map50": 0.664, "map": 0.476},
}
EXTRA_INFO = [
    {"name": "SAM 2.1 tiny (fine-tuned)", "task": "Outlines each flagged area (segmentation masks)",
     "data": "DENTEX polygons", "result": "Mask IoU on test: 0.678 before, 0.841 after fine-tuning (305 masks)"},
    {"name": "Marginal gap check (Gemini on crops)", "task": "Marginal gaps around fillings and crowns",
     "data": "142 intraoral photos labelled by a dentist", "result": "Precision 0.20, recall 0.17: weak, shown with low certainty"},
]


def models_info():
    st = models_status()
    return {"models": [{"key": k, "title": MODEL_SPECS[k]["title"], "file": MODEL_SPECS[k]["file"],
                        "loaded": bool(st.get(k)), **MODEL_INFO.get(k, {})} for k in MODEL_SPECS],
            "extra": EXTRA_INFO, "sam_loaded": sam_available(),
            "active_learning": recent_learning_cases(20)}


def report_stats():
    """Numbers for the Reports page: how often the dentist agreed with each kind of finding."""
    rows = read_history(10 ** 6)
    tot = {"analyses": len(rows), "findings": 0, "Accept": 0, "Modify": 0, "Reject": 0}
    for r in rows:
        for k, col in (("findings", "areas"), ("Accept", "accepted"), ("Modify", "modified"), ("Reject", "rejected")):
            try:
                tot[k] += int(r.get(col) or 0)
            except ValueError:
                pass
    by_label, by_type, by_day = {}, {}, {}
    full = 0
    if os.path.isdir(RECORDS_DIR):
        for sid in os.listdir(RECORDS_DIR):
            try:
                rec = get_record(sid)
            except (KeyError, ValueError):
                continue
            full += 1
            t = rec.get("image_type_title") or "Unknown"
            by_type[t] = by_type.get(t, 0) + 1
            dec = {d.get("id"): d.get("decision") for d in rec.get("decisions", [])}
            for b in rec.get("boxes", []):
                e = by_label.setdefault(b.get("label", "?"), {"label": b.get("label", "?"), "n": 0, "Accept": 0,
                                                              "Modify": 0, "Reject": 0, "conf_sum": 0.0})
                e["n"] += 1
                e["conf_sum"] += float(b.get("conf") or 0)
                d = dec.get(b.get("id"))
                if d in ("Accept", "Modify", "Reject"):
                    e[d] += 1
    for r in rows:
        day = (r.get("timestamp") or "")[:10]
        if day:
            by_day[day] = by_day.get(day, 0) + 1
    labels = []
    for e in by_label.values():
        e["mean_conf"] = round(e.pop("conf_sum") / e["n"], 3) if e["n"] else None
        labels.append(e)
    labels.sort(key=lambda e: -e["n"])
    n_al = 0
    if os.path.exists(AL_CASES):
        with open(AL_CASES, encoding="utf-8") as f:
            n_al = sum(1 for line in f if line.strip())
    return {"totals": tot, "records_with_details": full, "by_label": labels,
            "by_type": [{"type": k, "n": v} for k, v in sorted(by_type.items(), key=lambda x: -x[1])],
            "by_day": [{"day": k, "n": v} for k, v in sorted(by_day.items())][-14:], "active_learning_cases": n_al}


# ----------------------------------------------------------------------------
# Patient summary in Arabic (plain language, for the dentist to hand over)
# ----------------------------------------------------------------------------
AR_LABELS = {"Caries": "تسوّس", "Deep Caries": "تسوّس عميق", "Impacted": "سن منطمر (لم يخرج بشكل كامل)",
             "Periapical Lesion": "التهاب أو تغيّر عند طرف جذر السن", "Bone loss": "نقص في العظم حول الأسنان",
             "Microfracture": "شرخ صغير في السن", "Bruxism wear": "تآكل في الأسنان بسبب الطحن أو الضغط",
             "Marginal gap": "فراغ محتمل عند حافة الحشوة أو التاج", "Restoration": "حشوة أو تاج موجود"}
PATIENT_SYSTEM = """You write a short explanation in Arabic for a dental patient, after their dentist reviewed an AI-assisted image analysis.
Rules:
- Simple Modern Standard Arabic that a patient with no medical background understands. Warm, calm, short sentences.
- Use only the findings you are given. Never add findings, causes, measurements or treatments. Never name drugs.
- Findings marked "pending" have not been confirmed by the dentist yet: say so gently.
- If a finding has teeth numbers, write them as "السن رقم 36".
- Do not state a diagnosis as certain. Do not frighten the patient.
- End with a sentence that the dentist will explain the next steps and answer questions.
- Reply with one JSON object only: {"title": "...", "intro": "1-2 sentences", "points": ["one plain sentence per finding type"], "closing": "1 sentence"}"""


def _patient_items(boxes, decisions):
    dec = {int(d.get("id", -1)): d for d in decisions or [] if isinstance(d, dict)}
    items = []
    for b in boxes or []:
        try:
            bid = int(b.get("id"))
        except (TypeError, ValueError):
            continue
        d = dec.get(bid, {})
        status = {"Accept": "confirmed", "Modify": "modified", "Reject": "rejected"}.get(d.get("decision"), "pending")
        if status == "rejected" or b.get("label") == "Restoration":
            continue
        items.append({"finding": _txt(b.get("label"), 40), "arabic_name": AR_LABELS.get(b.get("label"), _txt(b.get("label"), 40)),
                      "teeth": [str(t) for t in (b.get("teeth") or [])][:4], "status": status,
                      "dentist_note": _txt(d.get("note"), 200)})
    return items


def patient_summary_template(items):
    if not items:
        return {"title": "ملخص فحص الأسنان", "intro": "راجع طبيب الأسنان صورتك، ولم تبقَ ملاحظات تحتاج إلى متابعة من هذا الفحص.",
                "points": [], "closing": "سيشرح لك الطبيب أي خطوات قادمة ويجيب عن أسئلتك."}
    groups = {}
    for it in items:
        groups.setdefault(it["arabic_name"], []).extend(it["teeth"])
    points = []
    for name, teeth in groups.items():
        t = sorted(set(teeth), key=lambda x: int(x) if x.isdigit() else 0)
        points.append(f"{name}" + (f": السن رقم {'، '.join(t)}" if t else "") + ".")
    intro = "ساعد برنامج ذكاء اصطناعي طبيب الأسنان في مراجعة صورة أسنانك، وهذه أهم الملاحظات:"
    return {"title": "ملخص فحص الأسنان", "intro": intro, "points": points,
            "closing": "سيشرح لك الطبيب ما تعنيه هذه الملاحظات والخطوات القادمة، ويمكنك سؤاله عن أي شيء."}


def patient_summary(boxes, decisions, image_type=""):
    items = _patient_items(boxes, decisions)
    if not items or not llm_configured():
        return {"summary": patient_summary_template(items), "source": "template"}
    try:
        out = call_llm_json(PATIENT_SYSTEM, ["Image type: " + _txt(image_type, 40) + "\nFindings:\n" +
                                             json.dumps(items, ensure_ascii=False, indent=1)])
        summ = {"title": _txt(out.get("title"), 80) or "ملخص فحص الأسنان", "intro": _txt(out.get("intro"), 400),
                "points": [_txt(x, 300) for x in (out.get("points") or []) if _txt(x)][:8],
                "closing": _txt(out.get("closing"), 300)}
        if not summ["points"]:
            raise ValueError("empty summary")
        return {"summary": summ, "source": f"Gemini ({GEMINI_MODEL})" if _llm_override is None else "LLM"}
    except Exception as e:
        return {"summary": patient_summary_template(items), "source": "template", "llm_error": _short(e)}


# ----------------------------------------------------------------------------
# Heatmap (EigenCAM): where the detection model's features respond most
# ----------------------------------------------------------------------------
CAM_LAYERS = (15, 18, 21)  # YOLOv8 neck outputs that feed the three detection heads


class HeatmapUnavailable(Exception):
    pass


def eigencam(yolo, image, imgsz=960, layers=CAM_LAYERS):
    """EigenCAM: first principal component of each neck layer's activations, averaged. HxW map in [0, 1]."""
    import cv2
    import torch
    net = yolo.model
    net.eval()
    w, h = image.size
    sc = imgsz / max(w, h)
    nw, nh = max(32, int(round(w * sc / 32)) * 32), max(32, int(round(h * sc / 32)) * 32)
    arr = np.asarray(image.convert("RGB").resize((nw, nh), Image.BILINEAR), dtype=np.float32) / 255.0
    x = torch.from_numpy(arr).permute(2, 0, 1)[None].contiguous()
    prm = next(net.parameters())
    x = x.to(prm.device, prm.dtype)
    acts, hooks = {}, []
    for i in layers:
        hooks.append(net.model[i].register_forward_hook(lambda m, inp, out, i=i: acts.__setitem__(i, out.detach())))
    try:
        with torch.no_grad():
            net(x)
    finally:
        for hk in hooks:
            hk.remove()
    total = np.zeros((nh, nw), np.float32)
    for i in layers:
        a = acts[i][0].float().cpu().numpy()
        c, hh, ww = a.shape
        m = a.reshape(c, -1).T
        m = m - m.mean(0, keepdims=True)
        _, _, vt = np.linalg.svd(m, full_matrices=False)
        cam = (m @ vt[0]).reshape(hh, ww)
        if abs(cam.min()) > abs(cam.max()):
            cam = -cam
        cam = np.maximum(cam, 0)
        if cam.max() > 0:
            cam = cam / cam.max()
        total += cv2.resize(cam.astype(np.float32), (nw, nh), interpolation=cv2.INTER_LINEAR)
    total /= max(float(total.max()), 1e-6)
    return cv2.resize(total, (w, h), interpolation=cv2.INTER_LINEAR)


def heatmap_png(sid):
    """Transparent PNG (same size as the analysed image) to lay over it in the browser."""
    s = get_session(sid)
    if s.get("heatmap"):
        return s["heatmap"]
    if _detector is not None:
        raise HeatmapUnavailable("Heatmaps need the real YOLO models.")
    boxes = s.get("boxes") or []
    key = boxes[0]["model"] if boxes and boxes[0].get("model") in MODEL_SPECS else None
    if key is None or key == "gap_llm":
        keys = [k for k in ROUTES.get(s.get("modality"), []) if model_available(k)]
        if not keys:
            raise HeatmapUnavailable("No detection model is available for this image type.")
        key = keys[0]
    import cv2
    image = Image.open(io.BytesIO(s.get("view") or s["data"])).convert("RGB")
    with _detect_lock:
        _run_model(image, 0.5, key)  # loads the model into the cache
        cam = eigencam(_yolo_cache[key], image, MODEL_SPECS[key]["imgsz"])
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]
    alpha = (np.clip((cam - 0.15) / 0.85, 0, 1) * 200).astype(np.uint8)  # weak areas stay transparent
    rgba = np.dstack([heat, alpha])
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, "PNG")
    s["heatmap"] = buf.getvalue()
    s["heatmap_model"] = MODEL_SPECS[key]["title"]
    return s["heatmap"]


def read_history(n=10):
    if not os.path.exists(LOG_PATH):
        return []
    with open(LOG_PATH, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows[-n:][::-1]


def status():
    n = 0
    if os.path.exists(AL_CASES):
        with open(AL_CASES, encoding="utf-8") as f:
            n = sum(1 for line in f if line.strip())
    return {"llm_configured": llm_configured(), "model": GEMINI_MODEL, "active_learning_cases": n,
            "models": models_status()}
