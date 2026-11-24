"""Build a causal holder/rope diagnostic from the no-box viewer's embedded returns."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def inspect(points, ends, normal, cfg):
    axis = ends[1] - ends[0]
    length = np.linalg.norm(axis)
    along = axis / length
    distance = (points - ends[0]) @ along
    residual = np.linalg.norm(points - ends[0] - distance[:, None] * along, axis=1)
    holders = []
    for end in ends:
        local = points[np.linalg.norm(points - end, axis=1) <= cfg["endpoint_region_m"]]
        candidates = []
        if len(local):
            tree = cKDTree(local)
            unseen = set(range(len(local)))
            while unseen:
                component = [unseen.pop()]
                for i in component:
                    new = unseen.intersection(tree.query_ball_point(local[i], cfg["link_m"]))
                    component.extend(sorted(new))
                    unseen.difference_update(new)
                xyz = local[component]
                if len(xyz) >= cfg["min_points"] and np.ptp(xyz @ normal) >= cfg["min_vertical_span_m"]:
                    candidates.append(np.median(xyz, axis=0))
        holders.append(min(candidates, key=lambda p: np.linalg.norm(p-end)).tolist() if candidates else None)
    nodes = []
    for lo, hi in zip(cfg["bins"][:-1], cfg["bins"][1:]):
        mask = ((distance >= max(lo*length, cfg["endpoint_region_m"])) &
                (distance < min(hi*length, length-cfg["endpoint_region_m"])) &
                (residual <= cfg["body_radius_m"]))
        nodes.append(np.median(points[mask], axis=0).tolist() if mask.sum() >= cfg["min_body_points"] else None)
    return holders, nodes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cfg = json.loads(Path(__file__).with_suffix(".yaml").read_text())
    html = args.source.read_text(encoding="utf8")
    bundle, _ = json.JSONDecoder().raw_decode(html.split("const DATA=", 1)[1].lstrip())
    s = next(item for item in bundle["sessions"] if item["num"] == 9)
    normal = np.array(cfg["normal"])
    frames = []
    previous = [None, None]
    prior_ends = None
    generation = 0
    for row in s["tracks"]["5"]:
        f = row["frame"]
        points = np.array([p for group in s["points"][max(0, f-4):f+1] for p in group]).reshape(-1, 3)
        result = dict(frame=f, time=s["times"][f], status=row["status"], holders=[None,None], nodes=[], ids=[None,None], points=[])
        if row["status"] in ("ACQUIRED", "REACQUIRED", "TRACKING"):
            ends = np.array(row["endpoints_m"])
            if row["status"] != "TRACKING":
                previous = [None, None]
                prior_ends = None
            if prior_ends is not None and np.linalg.norm(ends[::-1]-prior_ends) < np.linalg.norm(ends-prior_ends):
                ends = ends[::-1]
            holders, nodes = inspect(points, ends, normal, cfg)
            ids = []
            for i, h in enumerate(holders):
                if h is None:
                    ids.append(None)
                elif previous[i] and np.linalg.norm(np.array(h)-previous[i][0]) <= cfg["association_m"]:
                    ids.append(previous[i][1])
                else:
                    generation += 1
                    ids.append(generation)
            previous = [(np.array(h), k) if h is not None else None for h,k in zip(holders, ids)]
            prior_ends = ends
            local = points[np.linalg.norm(points-ends.mean(axis=0),axis=1) <= np.linalg.norm(ends[1]-ends[0])/2+cfg["endpoint_region_m"]]
            result.update(ends=ends.tolist(), holders=holders, ids=ids, nodes=nodes, points=local.tolist())
        else:
            previous = [None,None]
            prior_ends = None
        frames.append(result)
    args.output.mkdir(parents=True, exist_ok=True)
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    (args.output/"持线人与绳形候选回放.html").write_text(template.replace("__ROWS__",json.dumps(frames,separators=(",",":"))),encoding="utf8")
    print("updates",len(frames),"direct",sum("ends" in r for r in frames),"both",sum(all(r["holders"]) for r in frames),"any",sum(any(r["holders"]) for r in frames),"body_two_bins",sum(sum(x is not None for x in r["nodes"])>=2 for r in frames))
    print("frame 100", {k:v for k,v in next(r for r in frames if r["frame"]==100).items() if k!="points"})


if __name__ == "__main__":
    main()
