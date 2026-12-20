"""Build docs/tech_report/index.html: a single self-contained file (images inlined as base64).

    python docs/tech_report/build.py
"""
import base64
import html
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def img(name):
    with open(os.path.join(HERE, "img", name + ".jpg"), "rb") as f:
        return "data:image/jpeg;base64," + base64.b64encode(f.read()).decode()


E = html.escape

# ----------------------------------------------------------------- data (from logs/autofish_*.jsonl)
RUNS = [  # id, label, active min, casts, catches, per10, note
    ("20261219_121625", "12-19 长跑", 263.6, 439, 404, 15.3, "4.4 小时连续运行"),
    ("20261220_080502", "12-20 夜跑（前 2.5 h）", 149.2, 259, 235, 15.8, "之后被新鱼对话框挡住 5.5 h（已修复）"),
    ("20261220_163220", "12-20 下午", 147.3, 212, 180, 12.2, "21% 时间耗在「对准 → 太远放弃」"),
    ("20261220_213702", "实验：原地等鱼", 57.0, 59, 49, 8.6, "变慢，已回退"),
    ("20261221_015933", "12-21 当前版本", 32.3, 67, 64, 19.8, "瞄准跟鱼换高分辨率模型后"),
]
MODES = [("patrol", "巡岛"), ("align", "贴岸对准"), ("cast", "抛竿瞄准"), ("reel", "等咬钩 / 拉鱼")]
SHARE = [  # run label, % per mode (escape folded into patrol)
    ("12-20 下午", [37, 30, 4, 28]),
    ("实验：原地等鱼", [17, 59, 3, 21]),
    ("12-21 当前版本", [31, 19, 5, 45]),
]

MODELS = [
    # name, encoder / input, output, training data & labels, role
    ("DINOv2-small", "ViT-S/14，2200 万参数，冻结", "每 14×14 像素一个 384 维特征", "不训练（Meta 自监督预训练）", "空间感知：东西在哪"),
    ("V-JEPA 2 ViT-L", "视频 ViT，3 亿参数，冻结；全图 + 中央裁剪两路 16 帧", "时空特征", "不训练（Meta 自监督预训练）", "时序感知：动作与变化"),
    ("找鱼 fish_head_hr_v5", "DINOv2 896×504 → 64×36 特征格", "鱼影热力图", "旧模型轨迹做伪标签 + 自训练；149 条弱轨迹人工核对（107 真鱼、22 难负例）；光照/天气增强", "巡岛找鱼；瞄准阶段跟踪游动的鱼"),
    ("巡岛 patrol_head v12", "DINOv2 224×168（遮掉顶部 9% 与底部 12% 界面）", "转向 dx、是否前进", "人类沿岸行走示范 + 纠正示范；标签取未来 1.6 s 鼠标位移均值（look-ahead）", "沿海岸逆时针绕岛，绕码头、避悬崖"),
    ("俯仰 pitch_head v1", "同上", "垂直视角 dy", "人类调整视角的示范", "保持能同时看到前方地形和海面的俯仰角"),
    ("旧找鱼 fish_head_dino", "DINOv2 448×336", "鱼影热力图", "人工 + 自动标注的鱼影帧", "瞄准阶段跟鱼的后备（高分辨率头没看到时）"),
    ("瞄准圈 aim_head", "DINOv2 448×336", "瞄准圈位置", "瞄准圈标注帧 + 366 张负样本", "闭环把瞄准圈拖到鱼上"),
    ("咬钩 bite_head", "DINOv2 896×504", "咬钩概率", "人类起竿前 3 步为正例", "看到咬钩提示立刻起竿"),
    ("竿状态 rod_head", "DINOv2 896×504", "收回 / 瞄准 / 等待 / 拉鱼", "按人类按键节奏自动标注", "判断该等、该拉还是回到巡岛"),
    ("红线 line_head_col13", "DINOv2 896×504 + 细线颜色 2 通道", "连点概率", "人类拉鱼时是否连点", "鱼线变红立刻连点，避免断线"),
    ("拉鱼策略 policy_fish_hybrid", "V-JEPA 2 双流特征 + 小 CNN", "按键", "行为克隆（人类钓鱼录像）", "拉鱼时长按 / 松开"),
    ("钓上计数 catch_head", "DINOv2 896×504", "鱼名弹窗概率", "三局录像弹窗逐个人工核对", "统计钓上条数"),
    ("没体力 eat_head", "DINOv2 896×504", "提示概率", "提示条自动标注", "没力气时按 Z 吃东西"),
    ("对话框 dialog_head v1", "DINOv2 224×168", "对话框概率", "合成数据：对话框贴到 2913 张真实画面上", "新鱼图鉴等对话框出现时单击关闭"),
    ("V-JEPA 头 bite_rod / catch_judge", "V-JEPA 2 双流特征", "竿状态、钓上判定", "按键节奏自动标注；钓上片段", "拉鱼阶段入口判断（部分已由高分辨率头接管）"),
]

ABLATIONS = [
    ("瞄准阶段跟鱼", "低分辨率找鱼头 → 高分辨率找鱼头", "489 帧瞄准画面中跟住鱼的比例", "41%", "95%", "已上线"),
    ("巡岛转向标签", "当前帧鼠标 → 未来 1.6 s 鼠标均值", "直线海岸平均转向（应接近 0 或左转）", "v10：−30", "v11：−78", "已上线"),
    ("巡岛：内陆回海", "v11 → v12（+2 段转身示范）", "实跑走向内陆那一刻的转向（负 = 向左回海）", "+64", "+4", "已上线"),
    ("对话框检测", "无 → dialog_head v1", "真实对话框帧 / 3598 帧无对话框画面", "—", "命中 0.97–1.00 / 误报 0", "已上线"),
    ("远处的鱼", "放弃回巡岛 → 原地等 15 s", "每 10 分钟钓上", "12.2", "8.6", "回退"),
    ("盲抛保护", "无 → 圈压鱼才放竿（cover-d 0.10）", "实跑行为", "—", "抛竿 / 取消死循环", "回退"),
]


# ----------------------------------------------------------------- charts (inline SVG)
def bar_chart():
    w, left, right, rowh = 760, 190, 70, 34
    h = 24 + rowh * len(RUNS) + 30
    vmax = 22
    x = lambda v: left + (w - left - right) * v / vmax
    out = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="各局每 10 分钟钓上条数" class="chart">']
    for t in (0, 5, 10, 15, 20):
        out.append(f'<line x1="{x(t):.1f}" y1="14" x2="{x(t):.1f}" y2="{h-26}" class="grid"/>'
                   f'<text x="{x(t):.1f}" y="{h-8}" class="tick" text-anchor="middle">{t}</text>')
    for i, (rid, lab, act, k, c, p, note) in enumerate(RUNS):
        y = 20 + i * rowh
        cls = "bar exp" if "实验" in lab else ("bar hl" if i == len(RUNS) - 1 else "bar")
        out.append(f'<g class="row"><title>{E(lab)}：{p} 条 / 10 分钟（{c}/{k} 竿，有效 {act:.0f} 分钟）— {E(note)}</title>'
                   f'<rect x="0" y="{y-4}" width="{w}" height="{rowh}" class="hit"/>'
                   f'<text x="{left-10}" y="{y+15}" class="lab" text-anchor="end">{E(lab)}</text>'
                   f'<path d="M{x(0):.1f},{y+2} H{x(p)-4:.1f} a4,4 0 0 1 4,4 v10 a4,4 0 0 1 -4,4 H{x(0):.1f} Z" class="{cls}"/>'
                   f'<text x="{x(p)+8:.1f}" y="{y+16}" class="val">{p}</text></g>')
    out.append("</svg>")
    return "".join(out)


def share_chart():
    w, left, right, rowh = 760, 150, 20, 46
    h = 10 + rowh * len(SHARE) + 8
    x = lambda v: left + (w - left - right) * v / 100
    out = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="各模式时间占比" class="chart">']
    for i, (lab, vals) in enumerate(SHARE):
        y = 10 + i * rowh
        out.append(f'<text x="{left-10}" y="{y+20}" class="lab" text-anchor="end">{E(lab)}</text>')
        acc = 0
        for j, v in enumerate(vals):
            x0, x1 = x(acc) + (1 if j else 0), x(acc + v) - (1 if j < len(vals) - 1 else 0)
            out.append(f'<g><title>{E(lab)} · {MODES[j][1]}：{v}%</title>'
                       f'<rect x="{x0:.1f}" y="{y+4}" width="{max(x1-x0,0):.1f}" height="24" class="s{j+1}" rx="{4 if j in (0, len(vals)-1) else 0}"/>')
            if v >= 8:
                out.append(f'<text x="{(x0+x1)/2:.1f}" y="{y+21}" class="inlab" text-anchor="middle">{v}%</text>')
            out.append("</g>")
            acc += v
    out.append("</svg>")
    legend = "".join(f'<span><i class="sw s{j+1}"></i>{n}</span>' for j, (_, n) in enumerate(MODES))
    return f'<div class="legend">{legend}</div>' + "".join(out)


ARCH = """
<svg viewBox="0 0 900 330" class="diagram" role="img" aria-label="系统架构">
 <defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" class="ah"/></marker></defs>
 <g class="box"><rect x="10" y="130" width="120" height="70" rx="8"/><text x="70" y="160">游戏窗口</text><text x="70" y="180" class="sm">DXGI 截屏 5 Hz</text></g>
 <g class="box"><rect x="160" y="130" width="130" height="70" rx="8"/><text x="225" y="160">显卡预处理</text><text x="225" y="180" class="sm">5 种裁剪 / 缩放</text></g>
 <g class="box enc"><rect x="320" y="40" width="170" height="80" rx="8"/><text x="405" y="72">DINOv2-small</text><text x="405" y="94" class="sm">冻结 · 单帧 · 空间</text></g>
 <g class="box enc"><rect x="320" y="210" width="170" height="80" rx="8"/><text x="405" y="242">V-JEPA 2 ViT-L</text><text x="405" y="264" class="sm">冻结 · 16 帧 · 时序</text></g>
 <g class="box head"><rect x="520" y="25" width="160" height="110" rx="8"/><text x="600" y="50">11 个空间头</text><text x="600" y="72" class="sm">找鱼 ×2 · 巡岛 · 俯仰 · 瞄准圈</text><text x="600" y="90" class="sm">咬钩 · 竿状态 · 红线</text><text x="600" y="108" class="sm">计数 · 体力 · 对话框</text></g>
 <g class="box head"><rect x="520" y="205" width="160" height="90" rx="8"/><text x="600" y="232">3 个时序头</text><text x="600" y="254" class="sm">拉鱼策略 · 竿状态</text><text x="600" y="272" class="sm">钓上判定</text></g>
 <g class="box ctl"><rect x="710" y="110" width="170" height="110" rx="8"/><text x="795" y="140">控制状态机</text><text x="795" y="162" class="sm">巡岛 → 对准 → 抛竿</text><text x="795" y="180" class="sm">→ 拉鱼 · 中断处理</text><text x="795" y="204" class="sm">SendInput 键鼠</text></g>
 <path d="M130,165 H158" class="ln" marker-end="url(#ar)"/>
 <path d="M290,150 C305,150 300,80 318,80" class="ln" marker-end="url(#ar)"/>
 <path d="M290,180 C305,180 300,250 318,250" class="ln" marker-end="url(#ar)"/>
 <path d="M490,80 H518" class="ln" marker-end="url(#ar)"/>
 <path d="M490,250 H518" class="ln" marker-end="url(#ar)"/>
 <path d="M680,80 C700,80 690,150 708,150" class="ln" marker-end="url(#ar)"/>
 <path d="M680,250 C700,250 690,185 708,185" class="ln" marker-end="url(#ar)"/>
 <path d="M795,220 V318 H70 V202" class="ln dash" marker-end="url(#ar)"/>
 <text x="430" y="305" class="sm">键盘鼠标操作改变游戏画面（闭环）</text>
</svg>"""

FSM = """
<svg viewBox="0 0 900 250" class="diagram" role="img" aria-label="控制状态机">
 <defs><marker id="ar2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" class="ah"/></marker></defs>
 <g class="box"><rect x="20" y="60" width="150" height="70" rx="35"/><text x="95" y="90">巡岛</text><text x="95" y="110" class="sm">patrol_head + pitch_head</text></g>
 <g class="box"><rect x="250" y="60" width="150" height="70" rx="35"/><text x="95" y="0"/><text x="325" y="90">贴岸对准</text><text x="325" y="110" class="sm">朝鱼走到水边</text></g>
 <g class="box"><rect x="480" y="60" width="150" height="70" rx="35"/><text x="555" y="90">抛竿瞄准</text><text x="555" y="110" class="sm">闭环拖圈 · 跟鱼</text></g>
 <g class="box"><rect x="710" y="60" width="170" height="70" rx="35"/><text x="795" y="90">等咬钩 / 拉鱼</text><text x="795" y="110" class="sm">起竿 · 红线连点</text></g>
 <path d="M170,95 H248" class="ln" marker-end="url(#ar2)"/><text x="209" y="85" class="sm">发现鱼</text>
 <path d="M400,95 H478" class="ln" marker-end="url(#ar2)"/><text x="439" y="85" class="sm">进入射程</text>
 <path d="M630,95 H708" class="ln" marker-end="url(#ar2)"/><text x="669" y="85" class="sm">圈压中鱼</text>
 <path d="M795,130 C795,200 95,200 95,132" class="ln" marker-end="url(#ar2)"/><text x="445" y="192" class="sm">钓上 / 超时 / 竿已收回 → 左转回海岸继续巡岛</text>
 <path d="M325,60 C325,28 95,28 95,58" class="ln dash" marker-end="url(#ar2)"/><text x="210" y="22" class="sm">鱼太远 / 鱼影消失</text>
 <g class="box int"><rect x="250" y="210" width="400" height="34" rx="6"/><text x="450" y="232" class="sm">任意状态可中断：对话框 → 单击关闭 · 没体力 → 按 Z · 卡住 → 脱困 · 失焦 → 暂停</text></g>
</svg>"""

CSS = """
:root{--bg:#fbfbfa;--surface:#ffffff;--ink:#1d1d1f;--ink2:#5f6368;--line:#e3e3e0;--acc:#257de0;--acc2:#f47230;--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600;--grey:#a7a7a2;--code:#f3f3f1}
@media (prefers-color-scheme:dark){:root{--bg:#141414;--surface:#1c1c1c;--ink:#ececec;--ink2:#a0a0a0;--line:#333;--acc:#338ced;--acc2:#e76624;--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;--grey:#6b6b6b;--code:#242424}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.75 -apple-system,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif}
.wrap{max-width:980px;margin:0 auto;padding:48px 28px 80px}
header .meta{color:var(--ink2);font-size:14px}
h1{font-size:34px;line-height:1.3;margin:6px 0 10px;letter-spacing:-.01em}
h2{font-size:23px;margin:56px 0 14px;padding-top:10px;border-top:1px solid var(--line)}
h2 .n{color:var(--acc);margin-right:10px;font-variant-numeric:tabular-nums}
h3{font-size:17px;margin:28px 0 8px}
p{margin:10px 0}
.abstract{background:var(--surface);border:1px solid var(--line);border-left:4px solid var(--acc);border-radius:8px;padding:18px 22px;margin:22px 0}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:22px 0}
.kpi{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.kpi .v{font-size:30px;font-weight:650;font-variant-numeric:tabular-nums;line-height:1.2}
.kpi .k{color:var(--ink2);font-size:13px}
nav.toc{columns:2;font-size:14px;background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:12px 20px}
nav.toc a{color:var(--ink);text-decoration:none;display:block;padding:2px 0}nav.toc a:hover{color:var(--acc)}
table{width:100%;border-collapse:collapse;font-size:14px;margin:12px 0;background:var(--surface)}
th,td{border-bottom:1px solid var(--line);padding:8px 10px;text-align:left;vertical-align:top}
th{font-weight:600;color:var(--ink2);font-size:13px;background:var(--code)}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
figure{margin:20px 0}figcaption{color:var(--ink2);font-size:13px;margin-top:6px}
.shots{display:grid;grid-template-columns:1fr 1fr;gap:12px}
.shots img{width:100%;border-radius:8px;display:block;border:1px solid var(--line)}
.chart,.diagram{width:100%;height:auto;display:block;background:var(--surface);border:1px solid var(--line);border-radius:8px}
.chart .grid{stroke:var(--line)}.chart .tick{fill:var(--ink2);font-size:12px}
.chart .lab{fill:var(--ink);font-size:13px}.chart .val{fill:var(--ink);font-size:13px;font-weight:600}
.chart .bar{fill:var(--grey)}.chart .bar.hl{fill:var(--acc)}.chart .bar.exp{fill:var(--grey);opacity:.55}
.chart .hit{fill:transparent}.chart .row:hover .hit{fill:var(--code)}
.chart .inlab{fill:#fff;font-size:12px;font-weight:600}
.s1{fill:var(--s1)}.s2{fill:var(--s2)}.s3{fill:var(--s3)}.s4{fill:var(--s4)}
.legend{display:flex;gap:18px;font-size:13px;color:var(--ink2);margin:6px 0}.legend .sw{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-1px}
.legend .s1{background:var(--s1)}.legend .s2{background:var(--s2)}.legend .s3{background:var(--s3)}.legend .s4{background:var(--s4)}
.diagram text{fill:var(--ink);font-size:15px;text-anchor:middle;font-weight:600}.diagram text.sm{font-size:12px;font-weight:400;fill:var(--ink2)}
.diagram .box rect{fill:var(--code);stroke:var(--line);stroke-width:1.5}
.diagram .enc rect{fill:color-mix(in srgb,var(--acc) 14%,var(--surface));stroke:var(--acc)}
.diagram .head rect{fill:color-mix(in srgb,var(--s3) 14%,var(--surface));stroke:var(--s3)}
.diagram .ctl rect{fill:color-mix(in srgb,var(--acc2) 14%,var(--surface));stroke:var(--acc2)}
.diagram .int rect{fill:var(--surface);stroke:var(--grey);stroke-dasharray:4 3}
.diagram .ln{fill:none;stroke:var(--ink2);stroke-width:1.6}.diagram .dash{stroke-dasharray:5 4}.diagram .ah{fill:var(--ink2)}
code{background:var(--code);padding:1px 5px;border-radius:4px;font-size:.9em}
pre{background:var(--code);padding:14px 16px;border-radius:8px;overflow:auto;font-size:13px;line-height:1.6}
.tag{display:inline-block;font-size:12px;padding:1px 8px;border-radius:10px;border:1px solid var(--line);color:var(--ink2)}
.tag.ok{border-color:var(--s3);color:var(--s3)}.tag.no{border-color:var(--grey)}
ul{padding-left:22px}li{margin:4px 0}
.note{color:var(--ink2);font-size:13px}
@media(max-width:720px){.kpis{grid-template-columns:1fr 1fr}.shots{grid-template-columns:1fr}nav.toc{columns:1}}
@media print{body{background:#fff}.wrap{max-width:none}h2{break-before:auto}figure{break-inside:avoid}}
"""


def table(head, rows, num=()):
    th = "".join(f'<th class="{"num" if i in num else ""}">{E(h)}</th>' for i, h in enumerate(head))
    trs = "".join("<tr>" + "".join(f'<td class="{"num" if i in num else ""}">{c}</td>' for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f"<table><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table>"


runs_tbl = table(["运行", "有效时长", "抛竿", "钓上", "钓上率", "每 10 分钟", "备注"],
                 [(E(l), f"{a:.0f} min", k, c, f"{c/k:.0%}", f"<b>{p}</b>", E(n)) for _, l, a, k, c, p, n in RUNS], num=(1, 2, 3, 4, 5))
model_tbl = table(["模型", "输入 / 结构", "输出", "训练数据与标签", "作用"], [[f"<b>{E(m[0])}</b>"] + [E(x) for x in m[1:]] for m in MODELS])
abl_tbl = table(["改动", "对比", "指标", "之前", "之后", "结论"],
                [(E(a), E(b), E(c), E(d), E(e), f'<span class="tag {"ok" if f=="已上线" else "no"}">{f}</span>') for a, b, c, d, e, f in ABLATIONS])

SECTIONS = [("overview", "系统总览"), ("perception", "感知：编码器与任务头"), ("control", "控制：状态机与中断"),
            ("data", "数据与训练方法"), ("results", "实验结果"), ("ablation", "关键改动与对照"),
            ("perf", "实时性能"), ("lessons", "失败的尝试与经验"), ("limits", "局限与讨论"), ("repro", "代码结构与复现")]
toc = "".join(f'<a href="#{k}">{i+1}. {v}</a>' for i, (k, v) in enumerate(SECTIONS))


def h2(key):
    i = [k for k, _ in SECTIONS].index(key)
    return f'<h2 id="{key}"><span class="n">{i+1}</span>{SECTIONS[i][1]}</h2>'


BODY = f"""
<header>
<div class="meta">技术报告 · v1.0 · 2026-12-21</div>
<h1>基于视觉基础模型的纯视觉游戏 Agent：《星布谷地》自动钓鱼</h1>
<div class="meta">VFM Game Agent · Pixel-to-Action Game Control with Frozen Vision Foundation Models<br>运行环境 Windows 11 / RTX 3090</div>
</header>

<div class="abstract"><b>摘要</b>　我们实现了一个只看屏幕画面、只通过键盘鼠标操作的游戏 Agent，在《星布谷地》里自动绕岛巡游、发现鱼、走到岸边、拖动瞄准圈抛竿、起竿并拉鱼。感知由两个冻结的视觉基础模型（Vision Foundation Model，自监督预训练：DINOv2-small、V-JEPA 2 ViT-L）提供，上面挂 14 个小型任务头，全部用约 15 小时游戏录像训练，标签绝大多数由程序自动生成。控制是一个 5 Hz 的显式状态机。当前版本在 32 分钟实跑中抛竿 67 次、钓上 64 条（96%），每 10 分钟 19.8 条；此前版本完成过 4.4 小时连续运行（404 条）。</div>

<div class="kpis">
<div class="kpi"><div class="v">19.8</div><div class="k">条 / 10 分钟（当前版本）</div></div>
<div class="kpi"><div class="v">96%</div><div class="k">钓上率（67 竿 64 条）</div></div>
<div class="kpi"><div class="v">4.4 h</div><div class="k">最长连续运行（404 条）</div></div>
<div class="kpi"><div class="v">200 ms</div><div class="k">步间隔中位数（5 Hz）</div></div>
</div>

<nav class="toc">{toc}</nav>

{h2("overview")}
<h3>任务与约束</h3>
<ul>
<li><b>输入只有画面</b>：DXGI 截取游戏窗口，不读内存、不读游戏数据、不用任何接口。</li>
<li><b>输出只有键鼠</b>：通过 Windows SendInput 发送按键和鼠标相对位移，和真人设备一样。</li>
<li><b>人类节奏</b>：固定 5 Hz 决策（每 200 ms 一步），不做超人速度的操作。</li>
<li><b>任务</b>：沿海岸绕岛，发现鱼影后走到岸边，按住左键出瞄准圈，把圈拖到鱼上松手抛竿，咬钩时起竿，鱼线变红时连点，钓上后继续巡岛。</li>
</ul>
<h3>架构</h3>
<p>每一步：截屏后整帧上传显卡，一次完成 5 种裁剪缩放；DINOv2 每步计算一次特征格，供所有空间类任务头共享；V-JEPA 2 只在拉鱼阶段运行，看最近 16 帧。任务头输出概率、坐标或转向量，由状态机组合成按键与鼠标动作。</p>
<figure>{ARCH}<figcaption>图 1　系统架构。蓝色为冻结的自监督编码器，绿色为训练的任务头，橙色为控制层。</figcaption></figure>
<figure><div class="shots">
<div><img src="{img('patrol')}" alt="巡岛时发现远处鱼影"><figcaption>巡岛：找鱼头在远处水面发现鱼影（橙圈，置信度 0.79）。</figcaption></div>
<div><img src="{img('aim')}" alt="抛竿瞄准"><figcaption>抛竿瞄准：绿圈为检测到的瞄准圈，箭头为闭环拖动方向，橙圈为跟踪中的鱼。</figcaption></div>
<div><img src="{img('line')}" alt="红线连点"><figcaption>拉鱼：鱼线变红，红线头触发连点。</figcaption></div>
<div><img src="{img('dialog')}" alt="对话框"><figcaption>中断：钓到稀有个体弹出对话框，对话框头识别后单击关闭。</figcaption></div>
</div><figcaption>图 2　当前版本实跑录像（2026-12-21）截图，叠加了日志中的模型输出。</figcaption></figure>

{h2("perception")}
<p>两个编码器只负责「看」，权重全程冻结。<b>DINOv2</b> 用自蒸馏在海量图片上学习，擅长定位画面中的物体；<b>V-JEPA 2</b> 属于 JEPA（联合嵌入预测架构），在视频上学习「由可见部分预测被遮挡部分的特征」，擅长理解动作和时间变化。编码器带来的通用视觉能力，使得每个任务头只需几千帧自动标签就能在白天、黄昏、夜晚、雪夜等不同光照下工作。</p>
{model_tbl}
<p class="note">任务头均为 1–3 层卷积或 MLP，参数量几十 KB 到几 MB，单次推理约 1 ms。</p>

{h2("control")}
<p>决策采用显式状态机，每个状态只使用与之相关的任务头。所有状态都可以被中断处理打断。</p>
<figure>{FSM}<figcaption>图 3　控制状态机。虚线为放弃路径。</figcaption></figure>
<ul>
<li><b>巡岛</b>：巡岛头输出转向与前进，俯仰头保持视角；卡住检测（画面差分与 DINO 特征相似度连续 10 步不变）触发脱困。</li>
<li><b>贴岸对准</b>：朝目标鱼转向并前进到水边；鱼进入抛竿射程（画面纵坐标 ≥ 0.31，这是游戏本身的最远抛竿距离）后进入瞄准。</li>
<li><b>抛竿瞄准</b>：按住左键，瞄准圈头定位圈，找鱼头跟踪游动的鱼，闭环拖动鼠标；高分辨率找鱼头需连续两帧确认，避免一帧误报导致空抛。</li>
<li><b>等咬钩 / 拉鱼</b>：咬钩头触发起竿；红线头决定连点还是长按；钓上由鱼名弹窗头计数；11 秒无咬钩自动收竿。</li>
</ul>

{h2("data")}
<h3>数据</h3>
<p>共 84 段录像、约 15 小时，每段同时记录视频（2560×1600，30 fps，NVENC）、每帧时间戳和每个键鼠事件（Raw Input）。来源包括：人类手动钓鱼与巡岛示范、针对失败场景录制的纠正示范（绕码头、从码头下来、悬崖转身、视角俯仰），以及 Agent 自己运行时的录像。</p>
<h3>标签生成</h3>
<ul>
<li><b>从操作反推</b>：人类起竿前 3 步 = 咬钩正例；拉鱼时是否连点 = 红线标签；按键节奏 = 竿状态。</li>
<li><b>前瞻标签</b>：巡岛转向取未来 1.6 秒鼠标位移的均值，而不是当前帧，消除了「已按前进、尚未转弯」的示范前导帧带来的偏差。</li>
<li><b>伪标签与自训练</b>：找鱼头用旧模型的高置信轨迹作标签，再用新模型的热力图扩充；对弱轨迹逐条人工核对，确认真鱼与难负例。</li>
<li><b>合成数据</b>：对话框头把截取的对话框贴到 2913 张真实游戏画面上（随机缩放、位移、亮度），无需等待真实对话框出现。</li>
<li><b>纠正示范（DAgger 思路）</b>：Agent 实跑出错的位置，由人类录一段正确操作补进训练集。</li>
</ul>
<h3>评估方法</h3>
<p>每次改动先做离线检查：留出录像段上的符号一致率、固定「考卷」片段（如直线海岸、内陆回海、海角卡住）上的平均输出，再实跑验证。实跑指标以日志与录像对齐后的结果为准，主要看<b>每 10 分钟钓上条数</b>（不含暂停）与钓上率。</p>

{h2("results")}
{runs_tbl}
<figure>{bar_chart()}<figcaption>图 4　各局每 10 分钟钓上条数。蓝色为当前版本；浅灰为已回退的实验。数据来自 <code>logs/autofish_*.jsonl</code>，只计有效运行时间。</figcaption></figure>
<figure>{share_chart()}<figcaption>图 5　各模式时间占比。真正产出鱼的是「等咬钩 / 拉鱼」；当前版本把它提高到 45%，「原地等鱼」实验把时间耗在对准上（59%）。</figcaption></figure>

{h2("ablation")}
{abl_tbl}
<p class="note">巡岛转向数值为考卷片段上的平均鼠标水平位移（像素/步，负值 = 左转，沿海岸逆时针时应左转或接近 0）。</p>

{h2("perf")}
<ul>
<li>步间隔中位数 200 ms，90% 分位 222 ms，99% 分位 245 ms（当前版本 32 分钟日志）。各模式中位数均为 200–203 ms。</li>
<li>预处理全部在显卡上完成，每步约 14 ms（CPU 版约 36 ms），与 OpenCV 逐像素一致。</li>
<li>高分辨率 DINOv2（896×504）约 15 ms；V-JEPA 2 双流约 140 ms，只在拉鱼阶段运行；任务头各约 1 ms。</li>
</ul>

{h2("lessons")}
<ul>
<li><b>「原地等远处的鱼」</b>：统计显示放弃后再回来常能钓上，于是改为站在岸边等 15 秒。实跑每 10 分钟从 12.2 降到 8.6：114 次等待里只有 14 次鱼游近。之前能钓上，靠的是走动换了位置，不是鱼自己游近。已回退。</li>
<li><b>盲抛保护</b>：要求瞄准圈压中鱼才放竿，结果鱼一开始就藏在圈下时永远不满足，形成抛竿 / 取消死循环。已回退。</li>
<li><b>巡岛与俯仰合并成一个头</b>：内陆回海能力下降（+30 → +5），拆成两个独立的头后恢复。</li>
<li><b>对话框点到窗口外</b>：对话框会放出鼠标光标，之前转镜头的鼠标位移把它推到屏幕边缘，单击落在窗口外导致失焦。改为先把光标放到窗口内对话框上再点。</li>
<li><b>经验</b>：用数据和模型解决问题，不靠调阈值；先找根因再加数据；改动必须实跑对照，变差就回退。</li>
</ul>

{h2("limits")}
<ul>
<li><b>对 JEPA 的利用停留在感知层</b>：使用了 JEPA 预训练得到的编码器，但没有使用 JEPA 的预测器（世界模型）。决策是手写状态机，而不是在特征空间里预测与规划。</li>
<li><b>场景单一</b>：训练数据几乎全部来自海边钓鱼，换成其他玩法（如抓虫、采集）需要新的示范与任务头。</li>
<li><b>仍需人工的部分</b>：新的弹窗类型需要截图加入训练；背包满、长时间无产出等情况尚无自动处理。</li>
<li><b>评估依赖实跑</b>：离线考卷只能覆盖已知场景，最终效果仍需在游戏中验证。</li>
</ul>

{h2("repro")}
<pre>agent/auto_fish.py      5 Hz 主循环与状态机
agent/vision_nav.py     DINOv2 封装、找鱼 / 瞄准圈 / 巡岛头与训练
agent/fish_hr.py        高分辨率找鱼头（伪标签、自训练）
agent/train_line.py     红线 / 竿状态 / 咬钩 / 计数 / 体力等高分辨率头
agent/dialog_head.py    对话框头与合成数据
agent/gpu_prep.py       显卡预处理（与 OpenCV 逐像素一致）
recorder/               录制器：DXGI 截屏 + Raw Input 键鼠
tools/panel/            本地控制面板（启动、状态、统计）</pre>
<p>模型权重、录像和日志不在仓库中。环境与完整命令见 <code>docs/HANDOFF.md</code>，操作步骤见 <code>docs/操作流程.md</code>。</p>
"""

page = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>VFM Game Agent 技术报告</title><style>{CSS}</style></head>
<body><div class="wrap">{BODY}</div></body></html>"""

with open(os.path.join(HERE, "index.html"), "w", encoding="utf-8") as f:
    f.write(page)
print("written", os.path.join(HERE, "index.html"), len(page) // 1024, "KB")
