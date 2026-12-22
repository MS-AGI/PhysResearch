#!/usr/bin/env python3
"""Fail if any non-CuPy test was skipped in every job that collected it."""
import glob
import os
import sys
import xml.etree.ElementTree as ET

ran, skipped = set(), {}
reports = glob.glob("shards/*/report-*.xml")
for report in reports:
    for case in ET.parse(report).getroot().iter("testcase"):
        name = f"{case.get('classname')}::{case.get('name')}"
        skip = case.find("skipped")
        if skip is None or skip.get("type") == "pytest.xfail":  # xfail tests do run
            ran.add(name)
        else:
            skipped[name] = skip.get("message", "")

never = {name: why for name, why in skipped.items() if name not in ran}
bad = sorted(name for name in never if "cupy" not in name.lower())

os.makedirs("results", exist_ok=True)
with open("results/skipped.txt", "w", encoding="utf-8") as out:
    out.writelines(f"{name}  --  {never[name]}\n" for name in sorted(never))

text = f"Never ran in any job: {len(never)} ({len(bad)} not CuPy)\n"
text += "".join(f"- {name}: {never[name]}\n" for name in bad[:100])
if not reports:
    text += "No test reports were found.\n"
print(text)
for path in ("results/summary.md", os.environ.get("GITHUB_STEP_SUMMARY")):
    if path:
        with open(path, "a", encoding="utf-8") as out:
            out.write("\n" + text)
sys.exit(1 if bad or not reports else 0)
