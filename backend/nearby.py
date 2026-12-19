import json, os, time, boto3
from boto3.dynamodb.conditions import Key
from geo import neighbors, B32

ddb = boto3.resource("dynamodb")
reports = ddb.Table(os.environ["REPORTS_TABLE"])
HALF_LIFE = 600.0  # seconds, newer reports weigh more
WINDOW = 600       # only reports from the last 10 minutes count


def resp(code, body):
    return {"statusCode": code, "headers": {"content-type": "application/json"}, "body": json.dumps(body)}


def handler(event, ctx):
    q = event.get("queryStringParameters") or {}
    gh = q.get("geohash", "")
    if len(gh) != 6 or any(c not in B32 for c in gh):
        return resp(400, {"error": "geohash must be 6 chars"})
    try:
        radius = max(0, min(3, int(q.get("radius", 2))))
    except ValueError:
        radius = 2
    now = int(time.time())
    out = []
    for cell in neighbors(gh, radius):
        items = reports.query(
            KeyConditionExpression=Key("cell").eq(cell) & Key("sk").gte(str(now - WINDOW))
        )["Items"]
        if not items:
            continue
        w = ws = 0.0
        devs = set()
        for it in items:
            age = now - int(it["sk"].split("#")[0])
            wt = 0.5 ** (age / HALF_LIFE)
            w += wt
            ws += wt * int(it["fog_class"])
            devs.add(it["device"])
        level = ws / w
        if len(devs) < 2 and level > 1:
            level = 1.0  # need 2 devices to raise a cell above light fog
        out.append({"cell": cell, "level": round(level, 2), "count": len(devs), "updated_at": now})
    return resp(200, {"cells": out})
