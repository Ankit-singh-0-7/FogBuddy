import json, os, time, uuid, boto3
from geo import B32

table = boto3.resource("dynamodb").Table(os.environ["REPORTS_TABLE"])


def resp(code, body):
    return {"statusCode": code, "headers": {"content-type": "application/json"}, "body": json.dumps(body)}


def handler(event, ctx):
    try:
        b = json.loads(event.get("body") or "{}")
        cell = str(b["geohash"])
        fc = int(b["fog_class"])
        dev = str(b.get("device", "anon"))[:32]
    except Exception:
        return resp(400, {"error": "bad request"})
    if len(cell) != 6 or any(c not in B32 for c in cell) or fc not in (0, 1, 2, 3):
        return resp(400, {"error": "invalid values"})
    now = int(time.time())  # server time, the client clock is ignored
    table.put_item(Item={"cell": cell, "sk": f"{now}#{uuid.uuid4().hex[:8]}",
                         "fog_class": fc, "device": dev, "ttl": now + 1800})
    return resp(202, {"ok": True})
