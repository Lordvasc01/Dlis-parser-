import math
import os
import secrets
import tempfile
from typing import Any, Optional

import dlisio
import numpy as np
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile

app = FastAPI(title="WellQC DLIS Parser Service", version="1.0.0")

MAX_BYTES = 50 * 1024 * 1024  # 50 MB
MAX_ROWS = 50_000


def _clean_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, (list, tuple)):
        return ", ".join(str(x).strip() for x in val if x is not None and str(x).strip())
    return str(val).strip()


def _to_float_list(arr: np.ndarray, stride: int) -> list[Optional[float]]:
    sliced = arr[::stride]
    out: list[Optional[float]] = []
    for v in sliced:
        try:
            fv = float(v)
            out.append(fv if math.isfinite(fv) else None)
        except (TypeError, ValueError):
            out.append(None)
    return out


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/parse")
async def parse_dlis(
    file: UploadFile = File(...),
    frame_index: Optional[int] = Form(default=None),
    x_service_secret: Optional[str] = Header(default=None),
):
    expected_secret = os.getenv("DLIS_SERVICE_SECRET", "").strip()
    if expected_secret:
        if not x_service_secret or not secrets.compare_digest(x_service_secret.strip(), expected_secret):
            raise HTTPException(status_code=401, detail="Unauthorized service token")

    filename = (file.filename or "well.dlis").strip()
    if not filename.lower().endswith(".dlis"):
        raise HTTPException(status_code=400, detail="Only .dlis files are supported")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty .dlis file")
    if len(content) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="DLIS file exceeds 50 MB limit")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = os.path.join(tmpdir, "input.dlis")
        with open(tmp_path, "wb") as f:
            f.write(content)

        try:
            with dlisio.dlis.load(tmp_path) as logical_files:
                well_header: dict[str, Any] = {
                    "field": "",
                    "wellNumber": "",
                    "company": "",
                    "uwi": "",
                    "description": "",
                    "rawPairs": [],
                }

                all_frames: list[dict[str, Any]] = []

                for lf_idx, lf in enumerate(logical_files):
                    for origin in getattr(lf, "origins", []):
                        field_name = _clean_str(getattr(origin, "field_name", None))
                        well_name = _clean_str(getattr(origin, "well_name", None))
                        company = _clean_str(getattr(origin, "company", None))
                        well_id = _clean_str(getattr(origin, "well_id", None))
                        creation_time = _clean_str(getattr(origin, "creation_time", None))

                        if field_name and not well_header["field"]:
                            well_header["field"] = field_name
                        if well_name and not well_header["wellNumber"]:
                            well_header["wellNumber"] = well_name
                        if company and not well_header["company"]:
                            well_header["company"] = company
                        if well_id and not well_header["uwi"]:
                            well_header["uwi"] = well_id

                        for k, v in [
                            ("DLIS.Well", well_name),
                            ("DLIS.Field", field_name),
                            ("DLIS.Company", company),
                            ("DLIS.Well_ID", well_id),
                            ("DLIS.Created", creation_time),
                        ]:
                            if v:
                                well_header["rawPairs"].append({"key": k, "value": v})

                    for frame in getattr(lf, "frames", []):
                        try:
                            curves_arr = frame.curves()
                        except Exception:
                            continue

                        if curves_arr is None or len(curves_arr) == 0:
                            continue

                        channels = list(getattr(frame, "channels", []))
                        if not channels:
                            continue

                        dtype_names = list(curves_arr.dtype.names or [])
                        if not dtype_names:
                            continue

                        index_chan_name = _clean_str(getattr(frame, "index", None))
                        if not index_chan_name or index_chan_name not in dtype_names:
                            index_chan_name = dtype_names[0]

                        index_channel = next((c for c in channels if c.name == index_chan_name), channels[0])
                        scalar_channels = []
                        skipped_2d = []

                        for ch in channels:
                            if ch.name == index_channel.name or ch.name not in dtype_names:
                                continue
                            col_arr = curves_arr[ch.name]
                            if col_arr.ndim == 1 and np.issubdtype(col_arr.dtype, np.number):
                                scalar_channels.append(ch)
                            else:
                                skipped_2d.append(ch.name)

                        if not scalar_channels:
                            continue

                        all_frames.append(
                            {
                                "logicalFileIndex": lf_idx,
                                "frameName": _clean_str(getattr(frame, "name", "")) or f"Frame_{len(all_frames) + 1}",
                                "description": _clean_str(getattr(frame, "description", "")),
                                "indexChannel": index_channel,
                                "indexTypeRaw": _clean_str(getattr(frame, "index_type", "")).lower(),
                                "scalarChannels": scalar_channels,
                                "skipped2d": skipped_2d,
                                "curvesArr": curves_arr,
                                "rowCount": int(len(curves_arr)),
                            }
                        )

                if not all_frames:
                    raise HTTPException(
                        status_code=422,
                        detail="Aucune courbe 1D exploitable trouvée dans ce fichier DLIS.",
                    )

                if frame_index is not None and 0 <= frame_index < len(all_frames):
                    chosen_idx = frame_index
                else:
                    chosen_idx = max(
                        range(len(all_frames)),
                        key=lambda i: len(all_frames[i]["scalarChannels"]) * all_frames[i]["rowCount"],
                    )

                selected = all_frames[chosen_idx]
                curves_arr = selected["curvesArr"]
                raw_row_count = selected["rowCount"]
                stride = max(1, math.ceil(raw_row_count / MAX_ROWS))

                idx_ch = selected["indexChannel"]
                idx_unit = _clean_str(getattr(idx_ch, "units", ""))
                idx_name = _clean_str(idx_ch.name) or "INDEX"
                idx_type_raw = selected["indexTypeRaw"]
                is_time = "time" in idx_type_raw or "time" in idx_name.lower()
                index_type = "time" if is_time else "depth"

                index_values = _to_float_list(curves_arr[idx_ch.name], stride)

                curves_payload = []
                for ch in selected["scalarChannels"]:
                    curves_payload.append(
                        {
                            "name": _clean_str(ch.name),
                            "unit": _clean_str(getattr(ch, "units", "")),
                            "description": _clean_str(getattr(ch, "long_name", "")) or _clean_str(ch.name),
                            "values": _to_float_list(curves_arr[ch.name], stride),
                        }
                    )

                frames_summary = [
                    {
                        "frameIndex": i,
                        "logicalFileIndex": fr["logicalFileIndex"],
                        "frameName": fr["frameName"],
                        "indexName": _clean_str(fr["indexChannel"].name),
                        "indexUnit": _clean_str(getattr(fr["indexChannel"], "units", "")),
                        "rowCount": fr["rowCount"],
                        "curveCount": len(fr["scalarChannels"]),
                    }
                    for i, fr in enumerate(all_frames)
                ]

                return {
                    "fileName": filename,
                    "wellHeader": well_header,
                    "indexName": idx_name,
                    "indexUnit": idx_unit,
                    "indexType": index_type,
                    "indexValues": index_values,
                    "curves": curves_payload,
                    "framesSummary": frames_summary,
                    "selectedFrameIndex": chosen_idx,
                    "skipped2dChannels": selected["skipped2d"],
                    "downsampledFrom": raw_row_count if stride > 1 else None,
                }
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=422,
                detail=f"Impossible de décoder ce fichier DLIS : {str(exc)}",
            ) from exc
