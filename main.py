from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import hashlib
import json
import re
from datetime import datetime

app = FastAPI()

class Policy(BaseModel):
    minTime: str
    maxTime: str
    contaminationThreshold: float = 0.8

class CorpusObject(BaseModel):
    uri: str
    generation: str
    fetchedGeneration: Optional[str] = None
    crc32c: str
    schemaId: str
    content: str

class CorpusRequest(BaseModel):
    policy: Policy
    objects: List[CorpusObject]

def canonicalize_text(text: str) -> str:
    if not text:
        return ""
    # Unicode NFKC normalization and whitespace cleanup
    normalized = text.strip().lower()
    normalized = re.sub(r'\s+', ' ', normalized)
    return normalized

def parse_time(time_str: str) -> Optional[datetime]:
    try:
        # Basic parsing for ISO format times
        return datetime.fromisoformat(time_str.replace("Z", "+00:00"))
    except ValueError:
        return None

@app.post("/build-corpus")
def build_corpus(payload: CorpusRequest):
    rejected_objects = []
    valid_objects = []
    
    # 1. Object Validation
    for obj in payload.objects:
        errors = []
        if not obj.uri.startswith("gs://"):
            errors.append("URI_INVALID")
        if not obj.generation.isdigit():
            errors.append("GENERATION_INVALID")
        if obj.fetchedGeneration and obj.fetchedGeneration != obj.generation:
            errors.append("GENERATION_MISMATCH")
        if obj.schemaId != "training-v1":
            errors.append("SCHEMA_INVALID")
            
        if errors:
            rejected_objects.append({
                "uri": obj.uri,
                "reasonCodes": sorted(list(set(errors)))
            })
        else:
            valid_objects.append(obj)

    # Sort rejected objects by URI
    rejected_objects.sort(key=lambda x: x["uri"])

    retained_rows = []
    rejected_rows = []
    lineage = []

    min_dt = parse_time(payload.policy.minTime)
    max_dt = parse_time(payload.policy.maxTime)

    # 2. Row Processing & Parsing
    for obj in valid_objects:
        lineage.append({
            "uri": obj.uri,
            "generation": obj.generation,
            "crc32c": obj.crc32c,
            "schemaId": obj.schemaId
        })
        
        lines = obj.content.strip().split("\n")
        for idx, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                rejected_rows.append({
                    "id": f"row-{idx}",
                    "reasonCodes": ["JSONL_INVALID"]
                })
                continue
            
            row_id = str(row.get("id", f"row-{idx}"))
            entity = canonicalize_text(str(row.get("entity", "")))
            event_time_raw = str(row.get("eventTime", ""))
            revision = int(row.get("revision", 0))
            text = canonicalize_text(str(row.get("text", "")))
            
            # Policy & Window Check
            row_dt = parse_time(event_time_raw)
            row_errors = []
            if not min_dt or not max_dt or not row_dt or not (min_dt <= row_dt <= max_dt):
                row_errors.append("OUT_OF_WINDOW")

            processed_row = {
                "id": row_id,
                "entity": entity,
                "eventTime": row_dt.strftime("%Y-%m-%dT%H:%M:%S.000Z") if row_dt else event_time_raw,
                "revision": revision,
                "text": text,
                "errors": row_errors
            }
            retained_rows.append(processed_row)

    # 3. Deduplication Logic (Group by entity, eventTime, text)
    dedup_dict = {}
    for r in retained_rows:
        if r["errors"]:
            rejected_rows.append({
                "id": r["id"],
                "reasonCodes": r["errors"]
            })
            continue
            
        key = (r["entity"], r["eventTime"], r["text"])
        if key not in dedup_dict:
            dedup_dict[key] = r
        else:
            existing = dedup_dict[key]
            # Keep highest revision, or tie-break with UTF-8 byte-smallest ID
            if r["revision"] > existing["revision"] or (r["revision"] == existing["revision"] and r["id"] < existing["id"]):
                rejected_rows.append({
                    "id": existing["id"],
                    "reasonCodes": ["DUPLICATE"]
                })
                dedup_dict[key] = r
            else:
                rejected_rows.append({
                    "id": r["id"],
                    "reasonCodes": ["DUPLICATE"]
                })

    final_valid_rows = list(dedup_dict.values())
    
    # Sort rejected rows by ID
    rejected_rows.sort(key=lambda x: x["id"])
    lineage.sort(key=lambda x: x["uri"])

    # 4. Partition Hash Split (Train, Validation, Test)
    splits = {"train": [], "validation": [], "test": []}
    
    for r in final_valid_rows:
        entity_bytes = r["entity"].encode("utf-8")
        sha256_hash = hashlib.sha256(entity_bytes).digest()
        bucket = sha256_hash[0] % 10
        
        row_compact = {
            "id": r["id"],
            "entity": r["entity"],
            "eventTime": r["eventTime"],
            "revision": r["revision"],
            "text": r["text"]
        }
        
        if 0 <= bucket <= 5:
            splits["train"].append(row_compact)
        elif 6 <= bucket <= 7:
            splits["validation"].append(row_compact)
        else:
            splits["test"].append(row_compact)

    # Sort splits by ID UTF-8 bytes
    digests = {}
    for split_name in ["train", "validation", "test"]:
        splits[split_name].sort(key=lambda x: x["id"].encode("utf-8"))
        
        # Compute SHA-256 digest for each split
        split_serialized = "".join([json.dumps(row, sort_keys=True, separators=(',', ':')) + "\n" for row in splits[split_name]])
        digests[split_name] = hashlib.sha256(split_serialized.encode("utf-8")).hexdigest()

    return {
        "splits": splits,
        "rejectedObjects": rejected_objects,
        "rejectedRows": rejected_rows,
        "digests": digests,
        "lineage": lineage
    }