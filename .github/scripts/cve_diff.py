#!/usr/bin/env python3
"""Compare the CVEs of the image a PR builds with the image main publishes.

Run by .github/workflows/build.yml on pull requests, after the build loaded
the PR's image into the runner's Docker:

    cve_diff.py <old-ref> <new-ref> <out-dir>

<old-ref> is the image the repo publishes now (scanned from the registry; if
the scan fails, everything counts as added), <new-ref> the local image the
PR built. Trivy (linux/amd64, vulnerabilities only), compared
by CVE ID. Writes <out-dir>/comment.md (fits a PR comment) and
<out-dir>/report.md (full, for the job summary). A CVE that the old image
has and the new one doesn't is "fixed": that is how an update shows it
carries security fixes. Never exits non-zero for scan problems:
they go into the report. Stdlib only (the runner's python3).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

MARKER = "<!-- image-cve-diff -->"
SEVERITIES = ["CRITICAL", "HIGH", "MEDIUM", "LOW", "UNKNOWN"]
LISTED = {"CRITICAL", "HIGH"}
RANK = {s: i for i, s in enumerate(reversed(SEVERITIES))}
COMMENT_LIMIT = 60000  # GitHub's limit is 65536 characters


def scan(ref: str, src: str) -> dict:
    cmd = ["trivy", "image", "--quiet", "--format", "json", "--scanners", "vuln",
           "--image-src", src, "--platform", "linux/amd64", "--skip-db-update",
           "--timeout", "20m", ref]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        lines = [x.strip() for x in p.stderr.splitlines() if x.strip()]
        return {"error": (lines or [f"exit {p.returncode}"])[-1][:300]}
    data = json.loads(p.stdout)
    vulns: dict[str, dict] = {}
    for r in data.get("Results") or []:
        for v in r.get("Vulnerabilities") or []:
            e = vulns.setdefault(v["VulnerabilityID"], {
                "sev": "UNKNOWN", "url": v.get("PrimaryURL", ""), "pkgs": set()})
            sev = v.get("Severity", "UNKNOWN")
            if RANK.get(sev, 0) > RANK[e["sev"]]:
                e["sev"] = sev
            fix = f", fix {v['FixedVersion']}" if v.get("FixedVersion") else ""
            e["pkgs"].add(f"{v['PkgName']} {v.get('InstalledVersion', '')}{fix}")
    meta = data.get("Metadata") or {}
    labels = ((meta.get("ImageConfig") or {}).get("config") or {}).get("Labels") or {}
    os_ = meta.get("OS") or {}
    return {
        "vulns": vulns,
        "version": labels.get("org.opencontainers.image.version"),
        "os": " ".join(x for x in (os_.get("Family"), os_.get("Name")) if x),
        "eosl": bool(os_.get("EOSL")),
    }


def vline(cid: str, v: dict) -> str:
    link = f"[{cid}]({v['url']})" if v["url"] else cid
    pkgs = "; ".join(sorted(v["pkgs"])[:3]) + (" …" if len(v["pkgs"]) > 3 else "")
    return f"- {link} **{v['sev']}**: {pkgs}"


def by_sev(ids: set[str], vulns: dict) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {s: [] for s in SEVERITIES}
    for cid in sorted(ids):
        out[vulns[cid]["sev"]].append(cid)
    return out


def render(old_ref: str, new_ref: str, old: dict, new: dict, header: str, compact: bool) -> str:
    title = f"`{old_ref}` → `{new_ref}` (built by this PR)"
    out = [header, "", f"### {title}", ""]
    if "error" in new:
        return "\n".join(out + [f"**Scan of the new image failed:** `{new['error']}`", ""])
    if "error" in old:
        out += [f"**Scan of the old image failed** (every CVE below counts as added): "
                f"`{old['error']}`", ""]
        old = {"vulns": {}}
    ov, nv = old["vulns"], new["vulns"]
    fixed, added, still = set(ov) - set(nv), set(nv) - set(ov), set(nv) & set(ov)
    fx, ad, st = by_sev(fixed, ov), by_sev(added, nv), by_sev(still, nv)

    oldver, newver = old.get("version") or "–", new.get("version") or "–"
    ver = f"{oldver} → **{newver}**" if oldver != newver else newver
    os_ = new["os"] + (" (**end of life**)" if new["eosl"] else "")
    out += [f"Version label: {ver} · OS: {os_ or '–'}", ""]
    out += ["| | Fixed | Added | Still open |", "|---|---:|---:|---:|"]
    out += [f"| {s} | {len(fx[s])} | {len(ad[s])} | {len(st[s])} |" for s in SEVERITIES]
    out.append("")
    for name, d, src in (("Fixed", fx, ov), ("Added", ad, nv)):
        ids = d["CRITICAL"] + d["HIGH"]
        if ids:
            out += [f"**{name} (CRITICAL, HIGH):**", *[vline(c, src[c]) for c in ids], ""]
    open_ch = st["CRITICAL"] + st["HIGH"]
    if open_ch and not compact:
        out += [f"<details><summary>Still open CRITICAL, HIGH ({len(open_ch)})</summary>", "",
                *[vline(c, nv[c]) for c in open_ch], "", "</details>", ""]
    low = [s for s in SEVERITIES if s not in LISTED]
    nf, na, ns = (sum(len(d[s]) for s in low) for d in (fx, ad, st))
    if (nf or na) and not compact:
        out += [f"<details><summary>MEDIUM and below: {nf} fixed, {na} added, {ns} still open"
                "</summary>", ""]
        for name, d, src in (("Fixed", fx, ov), ("Added", ad, nv)):
            ids = [c for s in low for c in d[s]]
            if ids:
                out += [f"{name}: " + ", ".join(f"{c} ({src[c]['sev'][0]})" for c in ids), ""]
        out += ["</details>", ""]
    return "\n".join(out) + "\n"


def main() -> int:
    old_ref, new_ref, out_dir = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    out_dir.mkdir(parents=True, exist_ok=True)
    tv = json.loads(subprocess.run(["trivy", "version", "--format", "json"],
                                   capture_output=True, text=True).stdout or "{}")
    db = (tv.get("VulnerabilityDB") or {}).get("UpdatedAt", "?")[:16].replace("T", " ")
    run = "{}/{}/actions/runs/{}".format(os.environ.get("GITHUB_SERVER_URL", ""),
                                         os.environ.get("GITHUB_REPOSITORY", ""),
                                         os.environ.get("GITHUB_RUN_ID", ""))
    header = "\n".join([
        MARKER, "## Trivy: CVEs of the changed images", "",
        f"Trivy {tv.get('Version', '?')}, DB {db} UTC, `linux/amd64`, OS and language "
        "packages, compared by CVE ID: the image `main` publishes now against the image "
        f"this PR builds. Informational, never blocks the PR. Updated on every push; "
        f"[run log]({run}).",
    ])
    print(f"old: {old_ref}\nnew: {new_ref}", flush=True)
    old, new = scan(old_ref, "remote"), scan(new_ref, "docker")
    full = render(old_ref, new_ref, old, new, header, compact=False)
    (out_dir / "report.md").write_text(full)
    comment = full
    if len(comment) > COMMENT_LIMIT:
        comment = render(old_ref, new_ref, old, new, header + "\n\nLists of still-open and "
                         "MEDIUM-and-below CVEs are in the run's job summary (comment size limit).",
                         compact=True)
    if len(comment) > COMMENT_LIMIT:
        comment = comment[:COMMENT_LIMIT] + "\n\n… truncated; full report in the run's job summary.\n"
    (out_dir / "comment.md").write_text(comment)
    return 0


if __name__ == "__main__":
    sys.exit(main())
