#!/usr/bin/env python3
"""Check a predicted first-layer Q projection discrepancy in existing Qwen dumps.

Without arguments the script prints a CPU prediction only. Supply the prefill-differential-20261121
folder or one named run folder to check archived data. No CUDA, network, model
or third-party libraries are used. Standard output is JSON. No files are written.
Exit 0: prediction only, or all supplied runs match the tested constraints.
Exit 1: a counterexample to the tested pattern. Exit 2: invalid data/options.
Missing sibling runs are listed when given a parent directory. Only the two
primary RU runs together test the shared interval across prefix lengths.

Scope is Q8_0, Turing MMA, K=M=2048, full T=236, one lane, no batching.
Only changes caused by different Stream-K partitions are modeled here.
A matching pattern still needs a controlled GPU experiment.
The default SM count and opt-in per-block shared memory limit are assumptions.
Confirm both on the device. This is not a GPU benchmark or a proof of causality.

Sources:
https://github.com/ServeurpersoCom/ggml/blob/c044c6f03892f9d5e98213b05f8afea1f8b0d3c9/src/ggml-cuda/mmq.cuh
https://github.com/ServeurpersoCom/ggml/blob/c044c6f03892f9d5e98213b05f8afea1f8b0d3c9/src/ggml-cuda/mmq-config-ampere.cuh
https://github.com/LimiNode/qwen3-tts-bridge-cpp/blob/2f664fbba3a6d856bdd4c67799f65b26f3d2b8b6/docs/reports/native-prefill-differential-20261121.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
from pathlib import Path

# Prefix rows, changed Q values per cache hit, results and reviewed-analysis SHA-256.
RUNS = {
    "ru-default-001": (86, 55903,
        "cbda5e5c2217d1d93ac002f74c11615bb5a71d95858c67f8d7d44198e801da2d",
        "e940d265307587f0c210ad8a6cf9a7e6352f981712608a92c862ffaf41c0614c"),
    "ru-aligned64-001": (64, 47115,
        "0a002e5bd11a55d46a9c23a9010de6583dc45d3b699a23bb29289a963e1e56d6",
        "7de3241b169367752ff51bd8850b7aceda359814ab56882749596315e8774a20"),
    "base-default-001": (86, 55807,
        "43816366151389e105cba178f0ac195078f24007f728474a6cd597591af1ac7f",
        "ead607d35d0634ca7427d24288fc9187e591fc9b4308b2729a0a5850801d852a"),
    "ru-route-default-001": (86, 55903,
        "2687de898272a9bbbf1949ddebe7ae2eec2454837a71505c33a747575b6e19e3",
        "8f37b7649833a2acb593e04591cdd8757e82499afca2ecacb96f9da7d09fcc9f"),
}
FULL, M, K, I = 236, 2048, 2048, 128
WIDTHS = (8, 16, 24, 32, 40, 48, 64, 80, 96, 112, 128)
MAX_BYTES = 16 * 1024**2


def check(ok, message):
    if not ok:
        raise ValueError(message)


def shared(j):
    # Q8_0 MMA layout, 256 threads. IDs, X and padded Y respectively.
    return 4*j + 128*76*4 + ((144*j + 1023)//1024)*1024


def layout(t, sms, smem):
    # GGML keeps the first width giving the lowest number of column tiles.
    choices = [((t+j-1)//j, j) for j in WIDTHS if shared(j) <= smem]
    check(choices, "no eligible MMQ tile for the configured shared memory limit")
    nx, j = min(choices)
    tiles = nx * (M//I)
    waves = (tiles + sms-1)//sms
    blocks = tiles if 100*tiles//(waves*sms) >= 90 else sms
    # GGML partitions K in blocks of 32 values, rounded down to steps of 256.
    total = tiles*(K//32)
    cuts = [(b*total//blocks)//8 for b in range(blocks+1)]
    def parts(tile):
        lo, hi = tile*(K//256), (tile+1)*(K//256)
        return tuple(min(hi,y)-max(lo,x) for x,y in zip(cuts,cuts[1:])
                     if min(hi,y) > max(lo,x))
    signatures = [tuple(parts(i*nx+c) for i in range(M//I)) for c in range(nx)]
    info = dict(T=t, J=j, grid_blocks=blocks, tiles=tiles,
                fixup=bool(tiles % blocks), shared_bytes=shared(j),
                first_output_tile_K_parts=[[256*v for v in x[0]] for x in signatures])
    return info, [signatures[pos//j] for pos in range(t)]


def spans(indices):
    out = []
    for pos in sorted(indices):
        if out and pos == out[-1][1]:
            out[-1][1] += 1
        else:
            out.append([pos, pos+1])
    return out


def predict(prefix, sms, smem):
    full, x = layout(FULL, sms, smem)
    suffix, y = layout(FULL-prefix, sms, smem)
    mask = {i for i in range(prefix,FULL) if x[i] != y[i-prefix]}
    return dict(full=full, suffix=suffix, possible_rows=spans(mask)), mask


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_bound(root, name, digest, size=None):
    f = (root/name).resolve(strict=True)
    check(root in f.parents and f.is_file(), f"unexpected file location {f}")
    n = f.stat().st_size
    check(n <= MAX_BYTES and (size is None or size == n), f"size mismatch {name}")
    buf = f.read_bytes()
    check(len(buf) == n and sha(buf) == digest, f"SHA-256 mismatch {name}")
    return buf


def tap(root, captures, block, serial, stage, rows):
    name = f"{block}/taps/prefill-{serial:04d}/layer-00-{stage}.bin"
    # The archived paths are absolute Windows paths. Bind by the full run suffix.
    tail = "/" + root.name + "/" + name
    hits = [entry for entry in captures if entry["path"].replace("\\","/").endswith(tail)]
    check(len(hits) == 1, f"missing or duplicate capture binding {tail}")
    meta = hits[0]
    data = read_bound(root, name, meta["sha256"], meta["bytes"])
    check(len(data) == 12+4*rows*M and struct.unpack_from("<iii",data) == (2,rows,M),
          f"unexpected F32 tap header {name}")
    raw = data[12:]
    check(all(math.isfinite(x) for (x,) in struct.iter_unpack("<f",raw)),
          f"nonfinite values in {name}")
    return raw


def compare(full, suffix, prefix, mask):
    stride = M*4
    check(len(full) == FULL*stride and len(suffix) == (FULL-prefix)*stride,
          "invalid tensor shape")
    changes = {}
    bit_rows = []
    for row in range(prefix,FULL):
        a = full[row*stride:(row+1)*stride]
        b = suffix[(row-prefix)*stride:(row-prefix+1)*stride]
        if a != b:
            bit_rows.append(row)
            av = struct.unpack(f"<{M}f",a)
            bv = struct.unpack(f"<{M}f",b)
            count = sum(x != y for x,y in zip(av,bv))
            if count:
                changes[row] = count
    return dict(numeric_differences=sum(changes.values()), by_row=changes,
                numeric_spans=spans(changes), byte_spans=spans(bit_rows),
                outside_predicted_rows=spans(set(bit_rows)-mask),
                predicted_rows_without_numeric_change=spans(mask-set(changes)))


def audit(root, mask, spec):
    prefix, expected, result_id, review_id = spec
    results = json.loads(read_bound(root,"results.json",result_id))
    review = json.loads(read_bound(root,"layer-analysis-reviewed.json",review_id))
    check(review["source_results"]["sha256"] == result_id, "unpaired source results")
    captures = review["captures"]
    runs = []
    fingerprints = []
    for group in range(4):
        offset = prefix if group else 0
        data = {}
        for block, p in (("baseline-taps",0),("prefix-taps",offset)):
            r = results[block]["rows"][group]
            obs = r["prefill_observation"]
            check((r["group"], r["seed"], obs["T"], obs["n_past"], obs["diagnostic_serial"])
                  == (group,64,FULL-p,p,group+1), "unexpected diagnostic geometry")
            data[block] = {s:tap(root,captures,block,group+1,s,FULL-p)
                           for s in ("attn-norm","q-proj")}
        a,b = data["baseline-taps"],data["prefix-taps"]
        check(a["attn-norm"][offset*4*K:] == b["attn-norm"], "upstream mismatch")
        full, cut = a["q-proj"], b["q-proj"]
        d = compare(full,cut,offset,mask if group else set())
        check(d["numeric_differences"] == (expected if group else 0),
              "count differs from published record")
        if group == 0:
            check(not d["byte_spans"], "identical-shape control was not exact")
        else:
            # Compare the same physical prompt positions in the two RU runs.
            fingerprints.append((sha(full),sha(cut[(128-offset)*4*M:(160-offset)*4*M])))
        runs.append(dict(group=group,**d))
    return runs, fingerprints


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, help="parent or one named run")
    parser.add_argument("--sms", type=int, default=56, help="cudaDeviceProp.multiProcessorCount")
    parser.add_argument("--smem", type=int, default=65536, help="sharedMemPerBlockOptin in bytes")
    args = parser.parse_args()
    check(0 < args.sms <= 1024 and args.smem > 0, "invalid GPU assumption")
    report = dict(sms=args.sms, shared_limit_bytes=args.smem,
                  rows="original prompt, zero-based half-open intervals",
                  mode="CPU prediction only" if args.archive is None else "archived CPU comparison",
                  layout={}, archived_runs={})
    masks = {}
    for p in (15,16,17,64,86):
        report["layout"][p],masks[p] = predict(p,args.sms,args.smem)
    bad = False
    if args.archive is not None:
        root = args.archive.resolve(strict=True)
        if root.name in RUNS:
            dirs = [root]
        else:
            dirs = [root/n for n in RUNS if (root/n).is_dir()]
            report["missing_runs"] = [n for n in RUNS if not (root/n).is_dir()]
        check(dirs, "no recognized archived run found")
        fingerprints = {}
        for d in dirs:
            spec = RUNS[d.name]
            rows,fingerprints[d.name] = audit(d.resolve(strict=True),masks[spec[0]],spec)
            report["archived_runs"][d.name] = rows
            bad |= any(r["outside_predicted_rows"] for r in rows)
        if "ru-default-001" in fingerprints and "ru-aligned64-001" in fingerprints:
            a = fingerprints["ru-default-001"]
            b = fingerprints["ru-aligned64-001"]
            overlap = [dict(group=i, baseline_equal=x[0]==y[0], suffix_equal=x[1]==y[1])
                       for i,(x,y) in enumerate(zip(a,b),1)]
            report["ru_overlap_128_160"] = overlap
            bad |= any(not x["baseline_equal"] or not x["suffix_equal"] for x in overlap)
        report["counterexample_to_tested_pattern"] = bad
    print(json.dumps(report,indent=2))
    return 1 if bad else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, KeyError, TypeError, IndexError, OSError, struct.error) as e:
        print(f"Invalid evidence or options: {e}",file=sys.stderr)
        sys.exit(2)
