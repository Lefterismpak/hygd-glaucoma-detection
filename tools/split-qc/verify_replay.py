"""Independent, aggregate-only reproduction on a local HYGD 1.1.0 copy.

Run python3 -B verify_replay.py /path/to/HYGD. Needs scikit-learn and
Pillow. Never writes assignments, images, identifiers or per-file digests.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
from pathlib import Path
import csv
import json
import re
import sys

from PIL import Image
from sklearn.model_selection import GroupShuffleSplit, StratifiedKFold


def require(condition):
    if not condition:
        raise ValueError("Reference check failed")


def digest(value):
    return sha256(value).hexdigest()


def verify(raw):
    code = Path(__file__).resolve().parent / "code"
    expected = json.loads((code / "evidence.json").read_text(encoding="utf-8"))
    labels = raw / "Labels.csv"
    images = raw / "Images"
    require(not raw.is_symlink() and not labels.is_symlink() and not images.is_symlink())
    require(digest(labels.read_bytes()) == "c2f4e6e756f6f5f9d9d900f613cf329116da9897877e480cc9782bc042d4c0f5")
    with labels.open(encoding="utf-8-sig", newline="") as stream:
        table = list(csv.DictReader(stream))
    names = [r["Image Name"] for r in table]
    ids = {r["Image Name"]: r["Patient"] for r in table}
    truth = {r["Image Name"]: r["Label"] for r in table}
    require(len(names) == len(set(names)) == 747 and len(set(ids.values())) == 288)
    require(set(names) == {p.name for p in images.iterdir() if p.name not in {".DS_Store", "Thumbs.db"}})
    hashes, by_file, pixels = {}, defaultdict(list), defaultdict(list)
    for name in names:
        file = images / name
        require(Path(name).name == name and not file.is_symlink() and file.is_file())
        require(0 < file.stat().st_size <= 64 * 1024 * 1024)
        hashes[name] = digest(file.read_bytes())
        by_file[hashes[name]].append(name)
    manifest = "".join(f"{hashes[n]}  {n}\n" for n in sorted(names))
    require(digest(manifest.encode()) == "28eca4f6b2b5d43dabbc674822985e228bcc807bce42b0acda8f9dd486973fd0")
    for name in names:
        with Image.open(images / name) as image:
            rgb = image.convert("RGB")
            pixels[(rgb.size, digest(rgb.tobytes()))].append(name)
    require(sorted(map(sorted, pixels.values())) == sorted(map(sorted, by_file.values())))
    require(len(by_file) == expected["inventory"]["uniqueHashes"] == 737)
    pairs = [p for p in by_file.values() if len(p) > 1]
    require(len(pairs) == 10 and all(len(p) == 2 for p in pairs))
    for a, b in pairs:
        require((images / a).read_bytes() == (images / b).read_bytes())

    # Traverse the supplied-ID graph independently of the JS union-find.
    graph = defaultdict(set)
    for a, b in pairs:
        graph[ids[a]].add(ids[b])
        graph[ids[b]].add(ids[a])
    group = {}
    for key in sorted(set(ids.values())):
        if key in group:
            continue
        seen, todo = set(), [key]
        while todo:
            current = todo.pop()
            if current not in seen:
                seen.add(current)
                todo.extend(graph[current] - seen)
        unit = "P" + "+".join(sorted(seen, key=int))
        group.update(dict.fromkeys(seen, unit))
    family = {n: group[ids[n]] for n in names}
    require(len(set(family.values())) == expected["inventory"]["groups"] == 283)

    def partition(items, proportion):
        gss = GroupShuffleSplit(n_splits=1, test_size=proportion, random_state=42)
        left, right = next(gss.split(items, groups=[ids[n] for n in items]))
        return [items[i] for i in left], [items[i] for i in right]

    rest, test = partition(names, 0.15)
    train, val = partition(rest, 0.15 / 0.85)
    split = {n: role for role, part in zip(("train", "validation", "test"), (train, val, test)) for n in part}
    require([len(train), len(val), len(test)] == [535, 113, 99])
    kept = {min(values) for values in by_file.values()}
    simple = {n: split[n] if n in kept else "excluded" for n in names}
    assignments = [split, simple]
    labels_by_group = {}
    for n in names:
        require(labels_by_group.setdefault(family[n], truth[n]) == truth[n])
    keys = sorted(labels_by_group)
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=20260711)
    tests = Counter()
    for _, indices in outer.split(keys, [labels_by_group[k] for k in keys]):
        held = {keys[i] for i in indices}
        tests.update(held)
        assignments.append({n: "excluded" if n not in kept else
                            "test" if family[n] in held else "train" for n in names})
    require(set(tests.values()) == {1} and len(tests) == 283)
    reference = re.findall(r"'([0-9a-f]{64})'", (code / "replay.js").read_text(encoding="utf-8"))[:7]
    observed = [digest("".join(f"{n}\t{mapping[n]}\n" for n in sorted(names)).encode())
                for mapping in assignments]
    require(observed == reference)
    for mapping, item in zip(assignments, [expected["reconstruction"], expected["retainOne"], *expected["v6Outer"]]):
        require(all(Counter(mapping.values())[k] == v for k, v in item["split"]["counts"].items()))

    test_ids, test_files, test_groups = ({f[n] for n in test} for f in (ids, hashes, family))
    file_only = {n for n in train if hashes[n] in test_files}
    direct = {n for n in train if ids[n] in test_ids or graph[ids[n]] & test_ids}
    full = {n for n in train if family[n] in test_groups}
    require(file_only < direct < full)
    require(len({family[n] for n in full - direct}) == 1)
    for flagged, tier in zip((file_only, direct, full), expected["scopeAnalysis"]["tiers"], strict=True):
        remaining = set(train) - flagged
        require([len(flagged), len({ids[n] for n in flagged}), len({hashes[n] for n in remaining}),
                 len(by_file) - len({hashes[n] for n in set(names) - flagged}),
                 len({family[n] for n in remaining} & test_groups)] ==
                [tier[k] for k in ("files", "ids", "distinctTrainLeft", "lostContents", "groupsLeft")])

    single = {v[0] for v in by_file.values() if len(v) == 1}
    choices, by_id, direct_counts = Counter(), set(), Counter()
    train_ids = {ids[n] for n in train}
    for selected in product(*pairs):
        active = {ids[n] for n in single.union(selected)}
        x, y = active & train_ids, active & test_ids
        require(len({group[k] for k in x} & {group[k] for k in y}) == 2)
        direct_counts[len({group[k] for k in x if graph[k] & y})] += 1
        choices[tuple(split[n] for n in selected)] += 1
        by_id.add(tuple(ids[n] for n in selected))
    sensitivity = expected["sensitivity"]
    require(len(choices) == sensitivity["contentAllocations"] == 4 and set(choices.values()) == {256})
    require(len(by_id) == sensitivity["idAllocations"] == 64)
    require(direct_counts == {1: sensitivity["oneDirect"], 2: sensitivity["bothDirect"]})
    require(direct_counts[0] == sensitivity["changedGate"] == 0)
    return {"verified": True, "files": len(names), "assignments": len(observed),
            "different_rgb_matrices": len(pixels), "outer_groups_tested_once": len(tests),
            "training_flags": [len(file_only), len(direct), len(full)],
            "selections": sum(choices.values()), "different_content_allocations": len(choices),
            "one_group_signalled_directly": direct_counts[1]}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python3 -B verify_replay.py /path/to/HYGD")
    try:
        print(json.dumps(verify(Path(sys.argv[1])), indent=2))
    except Exception as error:
        raise SystemExit("Verification failed. Check source files and runtime. " + type(error).__name__) from None
