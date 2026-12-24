"""Group CI test failures by root cause and open/update one GitHub issue per group.

Two modes (nothing is ever created without a manual trigger):
  propose  (default) read shards/*/report-*.xml, write proposed-issues.json and a run summary.
                     Makes NO GitHub changes and needs no write permission.
  create [--only 1,3]  read proposed-issues.json and open/update the issues (via `gh`).
                     Only run from the manually-triggered add-found-issues workflow.
Environment: MODE, RUN_URL, SHA (GH_TOKEN for create). Use --dry-run to print instead of calling gh.

Grouping rule (deterministic, no LLM):
  * error with a specific message (ModuleNotFoundError, TypeError, ...): group by
    exception type + normalised message  -> same root cause across many tests = 1 issue
  * plain assertion failures / unknown: group by test file
  * shard with no JUnit XML (install/collection crash): one infrastructure issue per shard
Dedup: each issue carries a hidden fingerprint; an open issue with the same fingerprint
gets a comment instead of a duplicate.
"""
import glob, hashlib, json, os, re, subprocess, sys
import xml.etree.ElementTree as ET
from collections import defaultdict

DRY = "--dry-run" in sys.argv
MAX_ISSUES = 10          # per run; the remainder goes into one catch-all issue
LABEL = "ci-failure"
MODE = os.environ.get("MODE", "?")
RUN_URL = os.environ.get("RUN_URL", "")
SHA = os.environ.get("SHA", "")[:10]


def gh(*args, inp=None):
    if DRY:
        print("GH>", " ".join(args)); return ""
    r = subprocess.run(["gh", *args], input=inp, capture_output=True, text=True)
    if r.returncode:
        print("gh error:", r.stderr, file=sys.stderr)
    return r.stdout


def test_file(classname):
    parts = classname.split(".")
    for i, p in enumerate(parts):
        if re.fullmatch(r"test_.*|.*_test", p):
            return "/".join(parts[: i + 1]) + ".py"
    return classname or "unknown"


def normalise(msg):
    msg = msg.strip().splitlines()[0] if msg.strip() else ""
    msg = re.sub(r"0x[0-9a-fA-F]+", "0xADDR", msg)
    msg = re.sub(r"(?<![\w.])-?\d+(\.\d+)?([eE][-+]?\d+)?", "N", msg)
    return msg[:140]


def classify(msg, fallback_file):
    first = msg.strip().splitlines()[0] if msg.strip() else "unknown error"
    etype = first.split(":")[0].strip()
    generic = (not msg.strip() or first.startswith("assert")
               or etype in ("AssertionError", "Failed", "failed", "collection failure"))
    if generic:
        return ("assert", fallback_file), f"Assertion failures in {fallback_file}"
    key = ("err", etype, normalise(first))
    return key, f"{normalise(first)}"


issues = []  # (fingerprint, title, body, count)
if "create" not in sys.argv:
    groups = defaultdict(lambda: {"title": "", "tests": [], "trace": ""})
    seen_shards, shards_with_xml = set(), set()
    for d in glob.glob("shards/shard-*"):
        seen_shards.add(os.path.basename(d).split("-")[1])
    for x in sorted(glob.glob("shards/*/report-*.xml")):
        shards_with_xml.add(os.path.basename(os.path.dirname(x)).split("-")[1])
        for tc in ET.parse(x).getroot().iter("testcase"):
            bad = tc.find("failure") if tc.find("failure") is not None else tc.find("error")
            if bad is None:
                continue
            f = test_file(tc.get("classname", ""))
            key, title = classify(bad.get("message", ""), f)
            g = groups[key]
            g["title"] = g["title"] or title
            g["tests"].append(f"{tc.get('classname')}::{tc.get('name')}")
            g["trace"] = g["trace"] or (bad.text or "")[-1800:]

    for key, g in groups.items():
        fp = hashlib.sha1(repr(key).encode()).hexdigest()[:12]
        tests = sorted(set(g["tests"]))
        files = sorted({test_file(t.rsplit("::", 1)[0]) for t in tests})
        body = (
            f"Automated CI triage ({MODE} run, commit `{SHA}`): **{len(tests)} failing test(s)** "
            f"share this root cause.\n\nRun: {RUN_URL}\n\n"
            f"**Files:** {', '.join(f'`{f}`' for f in files)}\n\n"
            "<details><summary>Failing tests</summary>\n\n"
            + "\n".join(f"- `{t}`" for t in tests[:60])
            + (f"\n- ... and {len(tests)-60} more" if len(tests) > 60 else "")
            + "\n\n</details>\n\n**Representative traceback**\n```\n" + g["trace"].strip() + "\n```\n"
            f"\n<!-- physresearch-ci-fp:{fp} -->"
        )
        issues.append((fp, f"[CI] {g['title']}"[:120], body, len(tests)))

    for sh in sorted(seen_shards - shards_with_xml):   # shard crashed before producing results
        log = ""
        for lf in glob.glob(f"shards/shard-{sh}/pytest-*.log"):
            log = open(lf, errors="ignore").read()[-1800:]
        fp = hashlib.sha1(f"infra-{sh}".encode()).hexdigest()[:12]
        issues.append((fp, f"[CI] Shard {sh} produced no test results",
                       f"Shard {sh} of the {MODE} run crashed before reporting (install or collection error).\n\n"
                       f"Run: {RUN_URL}\n\n```\n{log}\n```\n\n<!-- physresearch-ci-fp:{fp} -->", 0))

    issues.sort(key=lambda i: -i[3])
    if len(issues) > MAX_ISSUES:
        rest = issues[MAX_ISSUES - 1:]
        fp = hashlib.sha1(b"overflow").hexdigest()[:12]
        body = (f"{len(rest)} further failure groups in {RUN_URL}:\n\n"
                + "\n".join(f"- {t}" for _, t, _, _ in rest) + f"\n\n<!-- physresearch-ci-fp:{fp} -->")
        issues = issues[: MAX_ISSUES - 1] + [(fp, "[CI] Additional failure groups", body, 0)]


def propose():
    out = [{"n": i + 1, "fp": fp, "title": t, "body": b, "count": n}
           for i, (fp, t, b, n) in enumerate(issues)]
    json.dump(out, open("proposed-issues.json", "w"), indent=1)
    lines = [f"### Proposed issues ({len(out)}) - nothing has been created", ""]
    lines += [f"{o['n']}. **{o['title']}** - {o['count']} test(s)" for o in out] or ["No failures."]
    if out:
        lines += ["", "To create them: Actions -> **Add found issues** -> Run workflow, with run id "
                  f"`{os.environ.get('RUN_ID', '')}` (optionally list numbers to create, e.g. `1,3`)."]
    text = "\n".join(lines)
    print(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        open(os.environ["GITHUB_STEP_SUMMARY"], "a").write(text + "\n")


def create():
    props = json.load(open("proposed-issues.json"))
    only = None
    if "--only" in sys.argv:
        only = {int(x) for x in sys.argv[sys.argv.index("--only") + 1].replace(" ", "").split(",") if x}
    gh("label", "create", LABEL, "--color", "D93F0B", "--description", "Automated CI failure", "--force")
    existing = {}
    out = gh("issue", "list", "--label", LABEL, "--state", "open", "--limit", "200", "--json", "number,body")
    for it in json.loads(out or "[]"):
        m = re.search(r"physresearch-ci-fp:(\w+)", it["body"] or "")
        if m:
            existing[m.group(1)] = it["number"]
    for o in props:
        if only is not None and o["n"] not in only:
            continue
        if o["fp"] in existing:
            gh("issue", "comment", str(existing[o["fp"]]), "--body",
               f"Still failing ({o['count']} test(s)).\n\nRun: {RUN_URL}")
            print(f"commented on #{existing[o['fp']]}: {o['title']}")
        else:
            gh("issue", "create", "--title", o["title"], "--label", LABEL, "--body", o["body"])
            print(f"created: {o['title']}")


if "create" in sys.argv:
    create()
else:
    propose()