import base64
import datetime as dt
import json
import math
import os
import urllib.request
from collections import Counter
from pathlib import Path

repo = os.environ["GITHUB_REPOSITORY"]
utc = dt.timezone.utc


def api(path, payload=None, accept="application/vnd.github+json"):
    request = urllib.request.Request(
        f"https://api.github.com/repos/{repo}/{path}".rstrip("/"),
        data=json.dumps(payload).encode() if payload else None,
        method="PUT" if payload else "GET",
        headers={"Authorization": "Bearer " + os.environ["GH_TOKEN"], "Accept": accept},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


# Keep timestamps only. The newest bucket includes the current partial hour.
hours = Counter()
page = 1
while True:
    batch = api(f"stargazers?per_page=100&page={page}", accept="application/vnd.github.star+json")
    for entry in batch:
        stamp = dt.datetime.fromisoformat(entry["starred_at"].replace("Z", "+00:00"))
        hours[int(stamp.timestamp() // 3600)] += 1
    if len(batch) < 100:
        break
    page += 1

total = sum(hours.values())
if not total or abs(api("")["stargazers_count"] - total) > 5:
    raise RuntimeError("Incomplete stargazer data")

start, end = min(hours) - 1, max(hours)
step = 10 ** math.floor(math.log10(total / 4))
tick = next(n * step for n in (1, 2, 2.5, 5, 10) if n * step >= total / 5)
top = math.ceil(total / tick) * tick
svg = ['''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 360" width="900" height="360">
<defs><linearGradient id="sky" x2="0" y2="1"><stop stop-color="#3484ef" stop-opacity=".28"/><stop offset="1" stop-color="#3484ef" stop-opacity=".02"/></linearGradient></defs>
<rect width="900" height="360" rx="16" fill="#fff"/>
<g font-family="Arial,sans-serif" font-size="14" fill="#55667d">''']
svg.append(f'<text x="60" y="42" fill="#142b49" font-size="21" font-weight="bold">{repo}</text>')
svg.append(f'<text x="857" y="42" text-anchor="end" fill="#1062bc" font-size="24" font-weight="bold">★ {total:,}</text>')
for i in range(round(top / tick) + 1):
    y = 300 - 228 * i * tick / top
    svg.append(f'<path stroke="#e3ebf5" d="M68 {y}H847"/><text x="56" y="{y+5}" text-anchor="end">{i*tick:g}</text>')


def x(hour):
    return round(68 + 779 * (hour - start) / (end - start), 2)


points = ["68,300"]
count = 0
for hour in sorted(hours):
    count += hours[hour]
    y = round(300 - 228 * count / top, 2)
    points.append(f"{x(hour)},{y}")
line = " ".join(points)
svg.append(f'<polygon points="{line} 847,300" fill="url(#sky)"/>')
svg.append(f'<polyline points="{line}" stroke="#216bcc" stroke-linejoin="round" stroke-width="3" fill="none"/>')
svg.append(f'<circle cx="847" cy="{y}" r="5" fill="#216bcc"/>')
for i in range(6):
    hour = start + (end - start) * i / 5
    label = dt.datetime.fromtimestamp(hour * 3600, utc).strftime("%b %d %H:%M" if end-start < 144 else "%b %d")
    svg.append(f'<text x="{x(hour)}" y="330" text-anchor="middle">{label}</text>')
svg.append('<text x="847" y="350" text-anchor="end" font-size="11">UTC</text></g></svg>')
data = "\n".join(svg).encode()
print(f"GitHub stars: {total}")
if os.getenv("PREVIEW"):
    Path(os.environ["PREVIEW"]).write_bytes(data)
else:
    current = api("contents/stars.svg?ref=star-history")
    if base64.b64decode(current["content"]) != data:
        identity = {"name": "Sofilyzia", "email": "187172222+Sofilyzia@users.noreply.github.com"}
        api("contents/stars.svg", {
            "message": "Update stars", "branch": "star-history", "sha": current["sha"],
            "content": base64.b64encode(data).decode(), "author": identity, "committer": identity,
        })
