"""Write today's numbers into the plates. Standard library only; the Hang workflow runs it.

  GITHUB_TOKEN=... python scripts/hang.py dist
"""
import json
import os
import pathlib
import re
import sys
import urllib.request

LOGIN = "sweetcornna"
PLATES = pathlib.Path(__file__).parent.parent / "plates"
UPSTREAM = ["openclaw/openclaw", "NousResearch/hermes-agent", "Wei-Shaw/sub2api",
            "BitMiracle-AI/Dormice", "hydrogenfluoride233/Essence-Odyssey"]


def ask(query):
    req = urllib.request.Request("https://api.github.com/graphql", json.dumps({"query": query}).encode(),
                                 {"Authorization": "Bearer " + os.environ["GITHUB_TOKEN"]})
    body = json.load(urllib.request.urlopen(req))
    if "errors" in body:
        raise SystemExit(body["errors"])
    return body["data"]


plates = {p.name: p.read_text() for p in PLATES.glob("*.svg")}
repos = sorted({r for s in plates.values() for r in re.findall(r"{stars:([\w./-]+)}", s)})
data = ask("{user(login:\"%s\"){contributionsCollection{contributionCalendar{totalContributions "
           "weeks{contributionDays{weekday contributionCount}}}}}"
           "search(type:ISSUE,first:1,query:\"author:%s is:pr is:merged %s\"){issueCount}%s%s}" % (
               LOGIN, LOGIN, " ".join("repo:" + r for r in UPSTREAM),
               "".join("r%d:repository(owner:\"%s\",name:\"%s\"){stargazerCount}" % (i, *(r if "/" in r else LOGIN + "/" + r).split("/")) for i, r in enumerate(repos)),
               "".join("p%d:search(type:ISSUE,first:1,query:\"author:%s is:pr is:merged repo:%s\"){issueCount}" % (i, LOGIN, r) for i, r in enumerate(UPSTREAM))))
stars = {r: data["r%d" % i]["stargazerCount"] for i, r in enumerate(repos)}
calendar = data["user"]["contributionsCollection"]["contributionCalendar"]
weeks = [w["contributionDays"] for w in calendar["weeks"]]

# GitHub's own levels are stretched by the busiest day, so grade by quartiles of the active days
active = sorted(d["contributionCount"] for w in weeks for d in w if d["contributionCount"])
cuts = [active[len(active) * q // 4] for q in (1, 2, 3)]


def day(match):
    ago, weekday, ramp = int(match[1]), int(match[2]), match[3]
    for d in weeks[-ago]:
        if d["weekday"] == weekday:
            level = 1 + sum(d["contributionCount"] >= c for c in cuts) if d["contributionCount"] else 0
            return '<tspan class="l%d %s">%s</tspan>' % (level, "ab"[level == 4], ramp[level])
    return ""


out = pathlib.Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
for name, svg in plates.items():
    svg = re.sub(r"{stars:([\w./-]+)}", lambda m: f"{stars[m[1]]:,}", svg)
    svg = re.sub(r"{prs:([\w./-]+)}", lambda m: str(data["p%d" % UPSTREAM.index(m[1])]["issueCount"]), svg)
    svg = re.sub(r"{day:(\d+):(\d):(.{5})}", day, svg)
    svg = svg.replace("{total}", f"{calendar['totalContributions']:,}").replace("{prs}", str(data["search"]["issueCount"]))
    (out / name).write_text(svg)