"""Standalone SVG figures for the README (docs/assets/*.svg), drawn from the same sources as the report.

    python docs/tech_report/make_assets.py
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build  # noqa: E402  (also rebuilds index.html)

OUT = os.path.join(os.path.dirname(build.HERE), "assets")
os.makedirs(OUT, exist_ok=True)

STYLE = """<style>
text{font-family:-apple-system,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;fill:#1d1d1f;font-size:15px;text-anchor:middle;font-weight:600}
text.sm{font-size:12px;font-weight:400;fill:#5f6368}
.box rect{fill:#f3f3f1;stroke:#d9d9d5;stroke-width:1.5}
.enc rect{fill:#e3eefb;stroke:#257de0}.head rect{fill:#dff5ef;stroke:#00b894}.ctl rect{fill:#fdebe1;stroke:#f47230}
.int rect{fill:#ffffff;stroke:#a7a7a2;stroke-dasharray:4 3}
.ln{fill:none;stroke:#5f6368;stroke-width:1.6}.dash{stroke-dasharray:5 4}.ah{fill:#5f6368}
.grid{stroke:#e3e3e0}.tick{fill:#5f6368;font-size:12px;font-weight:400}
.lab{font-size:13px;font-weight:400;text-anchor:end}.val{font-size:13px;text-anchor:start}
.bar{fill:#a7a7a2}.bar.hl{fill:#257de0}.bar.exp{fill:#a7a7a2;opacity:.55}.hit{fill:transparent}
.inlab{fill:#fff;font-size:12px}.s1{fill:#257de0}.s2{fill:#f47230}.s3{fill:#00b894}.s4{fill:#f2a600}
</style><rect width="100%" height="100%" fill="#ffffff" rx="10"/>"""


def standalone(svg):
    svg = re.sub(r'\sclass="(diagram|chart)"', "", svg, count=1)
    svg = svg.replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ', 1)
    return re.sub(r"(<svg[^>]*>)", r"\1" + STYLE, svg, count=1)


for name, svg in (("architecture", build.ARCH), ("control", build.FSM), ("results", build.bar_chart())):
    with open(os.path.join(OUT, name + ".svg"), "w", encoding="utf-8") as f:
        f.write(standalone(svg.strip()))
    print("written", name)
