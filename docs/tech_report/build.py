"""Build docs/tech_report/index.html: one self-contained file (images inlined as base64, charts as inline SVG).

    python docs/tech_report/build.py

Numbers come from logs/autofish_*.jsonl (summarised in data.json and the tables below), offline
evaluation scripts and docs/HANDOFF.md.
"""
import base64
import html
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
E = html.escape
D = json.load(open(os.path.join(HERE, "data.json"), encoding="utf-8"))


def img(name):
    with open(os.path.join(HERE, "img", name + ".jpg"), "rb") as f:
        return "data:image/jpeg;base64," + base64.b64encode(f.read()).decode()


_FN = [0]


def fn():
    _FN[0] += 1
    return _FN[0]


def fig(body, cap, n=None):
    return f'<figure>{body}<figcaption><b>图 {fn()}</b>　{cap}</figcaption></figure>'


def media_b64(name):
    with open(os.path.join(HERE, "media", name), "rb") as f:
        return base64.b64encode(f.read()).decode()


def video_block():
    poster = "data:image/jpeg;base64," + media_b64("run_20261217_snow_poster.jpg")
    src = "data:video/mp4;base64," + media_b64("run_20261217_snow.mp4")
    return (f'<div class="vwrap"><video id="vid" controls preload="metadata" playsinline poster="{poster}" width="960" height="758">'
            f'<source src="{src}" type="video/mp4"></video>'
            '<button type="button" class="playbig" id="playbig" aria-label="播放视频"><svg viewBox="0 0 64 64" aria-hidden="true">'
            '<path d="M24 17 L50 32 L24 47 Z" fill="currentColor"/></svg><span>播放整局标注视频 · 3:44</span></button></div>')


VIDEO_JS = """<script>{const v=document.getElementById('vid'),b=document.getElementById('playbig');if(v&&b){
b.addEventListener('click',()=>{v.play().catch(()=>{})});v.addEventListener('play',()=>b.classList.add('hide'));
v.addEventListener('pause',()=>{if(!v.seeking)b.classList.remove('hide')});v.addEventListener('ended',()=>b.classList.remove('hide'));}}</script>"""


def pic(name, alt):
    return f'<img src="{img(name)}" alt="{E(alt)}" loading="lazy">'


# ================================================================= data
RUNS = [  # id, label, active min, casts, catches, per10, note
    ("20261219_121625", "12-19 长跑", 263.6, 439, 404, 15.3, "4.4 小时连续运行"),
    ("20261220_080502", "12-20 夜跑（前 2.5 h）", 149.2, 259, 235, 15.8, "之后被新鱼对话框挡住 5.5 h（已修复）"),
    ("20261220_163220", "12-20 下午", 147.3, 212, 180, 12.2, "21% 时间耗在「对准 → 太远放弃」"),
    ("20261220_213702", "实验：原地等鱼", 57.0, 59, 49, 8.6, "变慢，已回退"),
    ("20261221_015933", "12-21 当前版本", 32.3, 67, 64, 19.8, "瞄准跟鱼换高分辨率模型后"),
]
MODES = [("patrol", "巡岛"), ("align", "贴岸对准"), ("cast", "抛竿瞄准"), ("reel", "等咬钩 / 拉鱼")]
SHARE = [("12-20 下午", [37, 30, 4, 28]), ("实验：原地等鱼", [17, 59, 3, 21]), ("12-21 当前版本", [31, 19, 5, 45])]

MODELS = [
    ("DINOv2-small", "ViT-S/14，2200 万参数，冻结", "每 14×14 像素块一个 384 维特征", "不训练（Meta 自监督预训练）", "空间感知：东西在哪"),
    ("V-JEPA 2 ViT-L", "视频 ViT，3 亿参数，冻结；全图 + 中央裁剪两路 16 帧", "时空特征", "不训练（Meta 自监督预训练）", "时序感知：动作与变化"),
    ("找鱼 fish_head_hr_v5", "DINOv2 896×504 → 64×36 特征格", "鱼影热力图", "旧模型轨迹做伪标签 + 自训练；149 条弱轨迹人工核对", "巡岛找鱼；瞄准阶段跟踪游动的鱼"),
    ("旧找鱼 fish_head_dino", "DINOv2 448×336", "鱼影热力图", "人工 + 自动标注的鱼影帧", "瞄准阶段跟鱼的后备"),
    ("瞄准圈 aim_head", "DINOv2 448×336", "瞄准圈位置", "瞄准圈标注帧 + 366 张负样本", "闭环把瞄准圈拖到鱼上"),
    ("巡岛 patrol_head v12", "DINOv2 224×168（遮掉顶部 9%、底部 12% 界面）", "转向 dx、前进概率", "人类沿岸示范 + 纠正示范；前瞻标签", "沿海岸逆时针绕岛"),
    ("俯仰 pitch_head v1", "同上", "垂直视角 dy", "人类调整视角的示范", "保持能同时看到地形和海面的俯仰角"),
    ("咬钩 bite_head", "DINOv2 896×504", "咬钩概率", "人类起竿前 3 步为正例", "看到咬钩提示立刻起竿"),
    ("竿状态 rod_head", "DINOv2 896×504", "收回 / 瞄准 / 等待 / 拉鱼", "按人类按键节奏自动标注", "判断该等、该拉还是回到巡岛"),
    ("红线 line_head_col13", "DINOv2 896×504 + 细线颜色 2 通道", "连点概率", "人类拉鱼时是否连点", "鱼线变红立刻连点"),
    ("钓上计数 catch_head", "DINOv2 896×504", "鱼名弹窗概率", "三局录像弹窗逐个人工核对", "统计钓上条数"),
    ("没体力 eat_head", "DINOv2 896×504", "提示概率", "提示条自动标注", "没力气时按 Z 吃东西"),
    ("对话框 dialog_head v1", "DINOv2 224×168", "对话框概率", "对话框贴到 2913 张真实画面上合成", "新鱼图鉴等对话框出现时单击关闭"),
    ("拉鱼策略 policy_fish_hybrid", "V-JEPA 2 双流特征 + 小 CNN", "按键", "行为克隆（人类钓鱼录像）", "拉鱼时长按 / 松开"),
    ("V-JEPA 竿状态 bite_rod", "V-JEPA 2 双流特征", "竿状态", "按键节奏自动标注", "拉鱼阶段入口判断"),
    ("钓上判定 catch_judge", "V-JEPA 2 双流特征", "钓上 / 未钓上", "钓上片段，验证 88/88", "后备计数"),
]

PARAMS = [
    ("决策频率", "5 Hz（每步 200 ms）", "固定节拍，推理快于节拍时等待"),
    ("抛竿最远距离", "画面纵坐标 y ≥ 0.31", "游戏本身限制：所有记录中瞄准圈最远到 0.307"),
    ("贴岸就绪", "|水平误差| ≤ 0.09，且到水边或已走够步数", "到位后进入瞄准"),
    ("瞄准跟鱼半径", "0.30（画面宽度比例）", "在上一次目标附近找鱼；高分辨率检测需连续 2 帧、相距 ≤ 0.08"),
    ("松手距离", "瞄准圈与鱼距离 ≤ 0.05，连续 2 步", "--release-dist 0.05 --release-steps 2"),
    ("无咬钩超时", "11 秒", "自动收竿回巡岛"),
    ("拉鱼时限", "32 秒（大鱼仍在线上时 60 秒）", "防止卡在拉鱼"),
    ("卡住检测", "画面差分 < 9.5 或 DINO 相似度 ≥ 0.80，连续 10 步", "触发脱困（后退 + 转向）"),
    ("对话框检测", "每 3 步一次，连续 2 次 ≥ 0.5", "先把光标移到窗口内对话框上再单击"),
    ("沿岸侧移", "最多 20 步（4 秒）", "鱼稍远时按 W + A/D 沿岸横移"),
]

ABLATIONS = [
    ("瞄准阶段跟鱼", "低分辨率找鱼头 → 高分辨率找鱼头", "489 帧瞄准画面中跟住鱼的比例", "41%", "95%", "已上线"),
    ("巡岛转向标签", "当前帧鼠标 → 未来 1.6 s 均值", "直线海岸平均转向（负 = 左转，应左转）", "−30", "−78", "已上线"),
    ("巡岛：内陆回海", "v11 → v12（+2 段转身示范）", "实跑走向内陆那一刻的转向", "+64", "+4", "已上线"),
    ("俯仰独立成头", "巡岛头兼管俯仰 → 独立 pitch_head", "视角过平时应往下压（正值）", "+18", "+66", "已上线"),
    ("对话框检测", "无 → dialog_head v1", "真实对话框帧 / 无对话框 3598 帧", "—", "0.97–1.00 / 误报 0", "已上线"),
    ("红线颜色通道", "纯 DINOv2 → + 细线颜色", "雪天失败段红线出现后 4 步连点概率", "0.40–0.44", "0.77–0.84", "已上线"),
    ("夜间竿状态", "V-JEPA 竿状态 → 高分辨率 rod_head", "夜里 36 步「等待」判对", "29", "35", "已上线"),
    ("远处的鱼", "放弃回巡岛 → 原地等 15 s", "每 10 分钟钓上", "12.2", "8.6", "回退"),
    ("盲抛保护", "无 → 圈压鱼才放竿", "实跑行为", "—", "抛竿 / 取消死循环", "回退"),
]

PATROL = [  # version, change, sea-tip, straight beach, inland, coast
    ("v9", "基线", "−19", "−111", "+32", "−30"),
    ("v10", "+ 纠正示范（转弯帧标为前进）", "−45", "−30", "+25", "−34"),
    ("v11", "前瞻标签（未来 1.6 s）", "−56", "−78", "+30", "−37"),
    ("v12", "+ 2 段「方向跑偏后转身」示范", "−58", "−70", "+41", "−42"),
]


# ================================================================= chart helpers (inline SVG, CSS-themed)
def hbars(rows, vmax, unit="", ticks=None, w=760, left=200, ref=None, aria=""):
    """rows: (label, value, cls, tooltip)"""
    rowh, right = 32, 80
    h = 18 + rowh * len(rows) + 30
    x = lambda v: left + (w - left - right) * v / vmax
    o = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{E(aria)}" class="chart">']
    for t in ticks or []:
        o.append(f'<line x1="{x(t):.1f}" y1="10" x2="{x(t):.1f}" y2="{h-26}" class="grid"/><text x="{x(t):.1f}" y="{h-8}" class="tick" text-anchor="middle">{t}</text>')
    if ref is not None:
        o.append(f'<line x1="{x(ref):.1f}" y1="6" x2="{x(ref):.1f}" y2="{h-26}" class="refl"/>')
    for i, (lab, v, cls, tip) in enumerate(rows):
        y = 16 + i * rowh
        o.append(f'<g class="row"><title>{E(tip or lab)}</title><rect x="0" y="{y-5}" width="{w}" height="{rowh}" class="hit"/>'
                 f'<text x="{left-10}" y="{y+14}" class="lab" text-anchor="end">{E(lab)}</text>'
                 f'<path d="M{x(0):.1f},{y+1} H{max(x(v)-4, x(0)):.1f} a4,4 0 0 1 4,4 v10 a4,4 0 0 1 -4,4 H{x(0):.1f} Z" class="bar {cls}"/>'
                 f'<text x="{x(v)+8:.1f}" y="{y+15}" class="val">{v}{unit}</text></g>')
    o.append("</svg>")
    return "".join(o)


def bar_chart():
    rows = [(l, p, "exp" if "实验" in l else ("hl" if i == len(RUNS) - 1 else ""), f"{l}：{p} 条/10 分钟（{c}/{k} 竿，有效 {a:.0f} 分钟）— {n}")
            for i, (_, l, a, k, c, p, n) in enumerate(RUNS)]
    return hbars(rows, 22, ticks=(0, 5, 10, 15, 20), aria="各局每 10 分钟钓上条数")


def share_chart():
    w, left, right, rowh = 760, 150, 20, 46
    h = 10 + rowh * len(SHARE) + 8
    x = lambda v: left + (w - left - right) * v / 100
    o = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="各模式时间占比" class="chart">']
    for i, (lab, vals) in enumerate(SHARE):
        y = 10 + i * rowh
        o.append(f'<text x="{left-10}" y="{y+20}" class="lab" text-anchor="end">{E(lab)}</text>')
        acc = 0
        for j, v in enumerate(vals):
            x0, x1 = x(acc) + (1 if j else 0), x(acc + v) - (1 if j < len(vals) - 1 else 0)
            o.append(f'<g><title>{E(lab)} · {MODES[j][1]}：{v}%</title><rect x="{x0:.1f}" y="{y+4}" width="{max(x1-x0,0):.1f}" height="24" class="s{j+1}" rx="{4 if j in (0, len(vals)-1) else 0}"/>')
            if v >= 8:
                o.append(f'<text x="{(x0+x1)/2:.1f}" y="{y+21}" class="inlab" text-anchor="middle">{v}%</text>')
            o.append("</g>")
            acc += v
    o.append("</svg>")
    legend = "".join(f'<span><i class="sw s{j+1}"></i>{n}</span>' for j, (_, n) in enumerate(MODES))
    return f'<div class="legend">{legend}</div>' + "".join(o)


def histogram(counts, x0, dx, xlabel, aria, ref=None, reflab="", w=760, h=230, unit=""):
    left, right, top, bot = 50, 20, 18, 44
    n = len(counts); cmax = max(counts)
    X = lambda v: left + (w - left - right) * (v - x0) / (n * dx)
    Y = lambda c: top + (h - top - bot) * (1 - c / cmax)
    o = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{E(aria)}" class="chart">']
    for k in range(0, n + 1, max(1, n // 6)):
        v = x0 + k * dx
        o.append(f'<line x1="{X(v):.1f}" y1="{top}" x2="{X(v):.1f}" y2="{h-bot}" class="grid"/><text x="{X(v):.1f}" y="{h-bot+18}" class="tick" text-anchor="middle">{v:g}</text>')
    o.append(f'<line x1="{left}" y1="{h-bot}" x2="{w-right}" y2="{h-bot}" class="axis"/>')
    for i, c in enumerate(counts):
        if c == 0:
            continue
        xa, xb = X(x0 + i * dx) + 1, X(x0 + (i + 1) * dx) - 1
        o.append(f'<rect x="{xa:.1f}" y="{Y(c):.1f}" width="{xb-xa:.1f}" height="{h-bot-Y(c):.1f}" class="hbar" rx="2"><title>{x0+i*dx:g}–{x0+(i+1)*dx:g}{unit}：{c}</title></rect>')
    if ref is not None:
        o.append(f'<line x1="{X(ref):.1f}" y1="{top-8}" x2="{X(ref):.1f}" y2="{h-bot}" class="refl"/><text x="{X(ref)+6:.1f}" y="{top+6}" class="tick" text-anchor="start">{E(reflab)}</text>')
    o.append(f'<text x="{(left+w-right)/2:.1f}" y="{h-6}" class="tick" text-anchor="middle">{E(xlabel)}</text></svg>')
    return "".join(o)


def episode_chart():
    ep = D["episode"]
    w, h, left, right, top, bot = 760, 280, 46, 100, 40, 40
    T = ep[-1][0]
    X = lambda t: left + (w - left - right) * t / T
    Y = lambda v: top + (h - top - bot) * (1 - v)
    o = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="一次完整钓鱼循环中各模型的输出" class="chart">']
    names = dict(MODES)
    seg = []
    for t, m, *_ in ep:
        if not seg or seg[-1][1] != m:
            seg.append([t, m])
    for i, (t, m) in enumerate(seg):
        t1 = seg[i + 1][0] if i + 1 < len(seg) else T
        j = [k for k, _ in MODES].index(m)
        o.append(f'<rect x="{X(t)+1:.1f}" y="{top-30}" width="{X(t1)-X(t)-2:.1f}" height="18" class="s{j+1}" rx="3"><title>{names[m]}：{t:.1f}–{t1:.1f} s</title></rect>')
        if X(t1) - X(t) > 40:
            o.append(f'<text x="{(X(t)+X(t1))/2:.1f}" y="{top-17}" class="inlab" text-anchor="middle">{names[m] if X(t1)-X(t) > 80 else names[m][:2]}</text>')
    for v in (0, 0.5, 1):
        o.append(f'<line x1="{left}" y1="{Y(v):.1f}" x2="{w-right}" y2="{Y(v):.1f}" class="grid"/><text x="{left-8}" y="{Y(v)+4:.1f}" class="tick" text-anchor="end">{v:g}</text>')
    for t in range(0, int(T) + 1, 5):
        o.append(f'<text x="{X(t):.1f}" y="{h-bot+18}" class="tick" text-anchor="middle">{t}</text>')
    o.append(f'<text x="{(left+w-right)/2:.1f}" y="{h-6}" class="tick" text-anchor="middle">时间（秒）</text>')
    for e in ep:
        if e[6]:
            o.append(f'<line x1="{X(e[0]):.1f}" y1="{Y(0)}" x2="{X(e[0]):.1f}" y2="{Y(1)}" class="rapid"><title>红线连点 {e[0]:.1f} s</title></line>')
    series = [("鱼影", 2, "l1"), ("咬钩", 4, "l2"), ("红线", 5, "l3")]
    for name, k, cls in series:
        runs, cur = [], []
        for e in ep:
            if e[k] >= 0 and not (k == 2 and e[1] == "reel"):
                cur.append((X(e[0]), Y(e[k])))
            elif cur:
                runs.append(cur); cur = []
        if cur:
            runs.append(cur)
        for pts in runs:
            o.append(f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in pts)}" class="{cls}"><title>{name}</title></polyline>')
    o.append(f'<text x="{X(8.3):.1f}" y="{Y(0.86):.1f}" class="dlab" text-anchor="middle">鱼影置信度</text>')
    o.append(f'<text x="{X(17):.1f}" y="{Y(0.25):.1f}" class="dlab" text-anchor="middle">咬钩概率</text>')
    o.append(f'<text x="{X(T)+6:.1f}" y="{Y(0.9):.1f}" class="dlab">红线 0.98</text><text x="{X(T)+6:.1f}" y="{Y(0.9)+15:.1f}" class="dlab">→ 连点</text>')
    o.append("</svg>")
    legend = '<div class="legend"><span><i class="ln l1"></i>鱼影置信度</span><span><i class="ln l2"></i>咬钩概率</span><span><i class="ln l3"></i>红线概率</span><span><i class="sw rapidsw"></i>红线连点</span>' + \
             "".join(f'<span><i class="sw s{j+1}"></i>{n}</span>' for j, (_, n) in enumerate(MODES)) + "</div>"
    return legend + "".join(o)


def fish_exam():
    data = [("白天", 17, (11, 16, 17)), ("黄昏", 6, (3, 4, 6)), ("夜里", 10, (7, 10, 10)), ("雪夜", 15, (2, 9, 12))]
    rows = []
    for name, tot, (a, b, c) in data:
        rows += [(f"{name}（{tot} 条）· 旧找鱼头", a, "", f"{name}：{a}/{tot}"), (f"{name} · v2", b, "", f"{name}：{b}/{tot}"), (f"{name} · v4", c, "hl", f"{name}：{c}/{tot}")]
    return hbars(rows, 18, ticks=(0, 5, 10, 15), left=190, aria="找鱼考卷命中数")


ROD_NAMES = ["收回", "瞄准", "等待", "拉鱼"]


def oplabel_chart():
    """human inputs (top) -> automatic labels (bottom) on 60 s of a human fishing recording"""
    L = D["oplabels"]; n = len(L["held"])
    w, left, right = 760, 120, 16
    rows = [("左键按住", "held"), ("连点", "rapid"), ("走动（WASD）", "walk"), ("竿状态标签", "state"), ("咬钩标签", "bite")]
    rh, top = 30, 8
    h = top + rh * len(rows) + 20 + 40
    X = lambda i: left + (w - left - right) * i / n
    o = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="从人类操作自动生成标签" class="chart">']
    for r, (lab, k) in enumerate(rows):
        y = top + r * rh + (20 if r >= 3 else 0)
        o.append(f'<text x="{left-10}" y="{y+17}" class="lab" text-anchor="end">{lab}</text>')
        o.append(f'<rect x="{left}" y="{y+4}" width="{w-left-right}" height="18" class="trk"/>')
        v = L[k]; i = 0
        while i < n:
            j = i
            while j < n and v[j] == v[i]:
                j += 1
            val = v[i]
            if k == "state":
                cls = {-1: "ign", 0: "r0", 1: "s1", 2: "s4", 3: "s2"}[val]
                tip = "忽略（不确定）" if val < 0 else ROD_NAMES[val]
                o.append(f'<rect x="{X(i):.1f}" y="{y+4}" width="{X(j)-X(i):.1f}" height="18" class="{cls}"><title>{tip}：{i/5:.1f}–{j/5:.1f} s</title></rect>')
                if X(j) - X(i) > 34 and val >= 0:
                    o.append(f'<text x="{(X(i)+X(j))/2:.1f}" y="{y+17}" class="inlab" text-anchor="middle">{ROD_NAMES[val]}</text>')
            elif k == "bite":
                if val == 1:
                    o.append(f'<rect x="{X(i):.1f}" y="{y+4}" width="{X(j)-X(i):.1f}" height="18" class="pos"><title>咬钩正例：{i/5:.1f}–{j/5:.1f} s</title></rect>')
                elif val == 0:
                    o.append(f'<rect x="{X(i):.1f}" y="{y+4}" width="{X(j)-X(i):.1f}" height="18" class="neg"><title>咬钩负例（等待中）</title></rect>')
            elif val:
                o.append(f'<rect x="{X(i):.1f}" y="{y+4}" width="{max(X(j)-X(i),1.5):.1f}" height="18" class="on"><title>{lab}：{i/5:.1f}–{j/5:.1f} s</title></rect>')
            i = j
    ya = top + 3 * rh + 6
    o.append(f'<line x1="{left}" y1="{ya}" x2="{w-right}" y2="{ya}" class="grid"/><text x="{left-10}" y="{ya+4}" class="tick" text-anchor="end">↓ 自动生成</text>')
    yb = top + rh * len(rows) + 20 + 6
    for t in range(0, n // 5 + 1, 10):
        o.append(f'<text x="{X(t*5):.1f}" y="{yb+14}" class="tick" text-anchor="middle">{t}</text>')
    o.append(f'<text x="{(left+w-right)/2:.1f}" y="{yb+32}" class="tick" text-anchor="middle">时间（秒）</text></svg>')
    legend = ('<div class="legend">' + "".join(f'<span><i class="sw {c}"></i>{t}</span>' for c, t in
              (("r0", "收回"), ("s1", "瞄准"), ("s4", "等待"), ("s2", "拉鱼"), ("ign", "忽略（不确定）"), ("pos", "咬钩正例"), ("neg", "咬钩负例"))) + "</div>")
    return legend + "".join(o)


def patrol_la_chart():
    P = D["patrol_la"]; dx, la = P["dx"][:52], P["la"][:52]
    n = len(dx); w, h, left, right, top, bot = 760, 250, 56, 16, 14, 40
    vmax = 330
    X = lambda i: left + (w - left - right) * (i + 0.5) / n
    Y = lambda v: top + (h - top - bot) * (1 - (v + vmax) / (2 * vmax))
    o = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="巡岛前瞻标签" class="chart">']
    for v in (-300, -150, 0, 150, 300):
        o.append(f'<line x1="{left}" y1="{Y(v):.1f}" x2="{w-right}" y2="{Y(v):.1f}" class="{"axis" if v == 0 else "grid"}"/><text x="{left-8}" y="{Y(v)+4:.1f}" class="tick" text-anchor="end">{v}</text>')
    bw = (w - left - right) / n * 0.6
    for i, v in enumerate(dx):
        y0, y1 = sorted((Y(0), Y(v)))
        o.append(f'<rect x="{X(i)-bw/2:.1f}" y="{y0:.1f}" width="{bw:.1f}" height="{max(y1-y0,0.5):.1f}" class="dxbar"><title>第 {i/5:.1f} s 鼠标 dx {v:.0f}</title></rect>')
    o.append(f'<polyline points="{" ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(la))}" class="l1"/>')
    for t in range(0, n // 5 + 1, 2):
        o.append(f'<text x="{X(t*5):.1f}" y="{h-bot+18}" class="tick" text-anchor="middle">{t}</text>')
    o.append(f'<text x="{(left+w-right)/2:.1f}" y="{h-6}" class="tick" text-anchor="middle">时间（秒）　·　纵轴：水平鼠标位移（像素/步，负 = 左转）</text></svg>')
    return '<div class="legend"><span><i class="sw grey"></i>当前帧鼠标位移（旧标签）</span><span><i class="ln l1"></i>前瞻标签（v11 起）</span></div>' + "".join(o)


def counts_chart():
    C = D["counts"]
    rows = [  # head, [(label, value, cls)]
        ("找鱼（帧）", [("有鱼", C["fish"][0], "s1"), ("无鱼", C["fish"][1], "r0"), ("难负例", 75, "s2")]),
        ("竿状态（步）", [(ROD_NAMES[k], C["rod"][k], c) for k, c in enumerate(("r0", "s1", "s4", "s2"))]),
        ("咬钩（步）", [("正例", C["bite"][0], "s2"), ("负例", C["bite"][1], "r0")]),
        ("红线（拉鱼步）", [("连点", C["line"][0], "s2"), ("长按", C["line"][1], "r0")]),
        ("钓上计数（步）", [("弹窗", C["catch"][0], "s2"), ("无弹窗", C["catch"][1], "r0")]),
        ("对话框（张）", [("合成正例", 2913, "s2"), ("原画面", 2913, "r0")]),
    ]
    w, left, right, rowh = 760, 130, 16, 44
    h = 10 + rowh * len(rows)
    o = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="各任务头训练样本构成" class="chart">']
    for r, (lab, parts) in enumerate(rows):
        y = 10 + r * rowh; tot = sum(v for _, v, _ in parts); acc = 0
        o.append(f'<text x="{left-10}" y="{y+18}" class="lab" text-anchor="end">{lab}</text>')
        for j, (pl, v, cls) in enumerate(parts):
            x0 = left + (w - left - right) * acc / tot; x1 = left + (w - left - right) * (acc + v) / tot
            o.append(f'<g><title>{lab} · {pl}：{v}（{v/tot:.0%}）</title><rect x="{x0+(1 if j else 0):.1f}" y="{y+2}" width="{max(x1-x0-(2 if 0<j<len(parts)-1 else 1),0.5):.1f}" height="24" class="{cls}" rx="3"/>')
            if x1 - x0 > 70:
                o.append(f'<text x="{(x0+x1)/2:.1f}" y="{y+19}" class="inlab{" dk" if cls == "r0" else ""}" text-anchor="middle">{pl} {v}</text>')
            o.append("</g>")
            acc += v
    o.append("</svg>")
    return "".join(o)


def aim_charts(hl=2):
    A = D["aim_casts"]
    # left: distance to fish vs time for every cast
    w, h, left, right, top, bot = 440, 280, 46, 14, 14, 40
    tmax, dmax = 2.0, 0.32
    X = lambda t: left + (w - left - right) * min(t, tmax) / tmax
    Y = lambda d: top + (h - top - bot) * (1 - min(d, dmax) / dmax)
    o = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="瞄准闭环：圈到鱼的距离" class="chart">']
    for v in (0, 0.1, 0.2, 0.3):
        o.append(f'<line x1="{left}" y1="{Y(v):.1f}" x2="{w-right}" y2="{Y(v):.1f}" class="grid"/><text x="{left-6}" y="{Y(v)+4:.1f}" class="tick" text-anchor="end">{v:g}</text>')
    for t in (0, 0.5, 1, 1.5, 2):
        o.append(f'<text x="{X(t):.1f}" y="{h-bot+16}" class="tick" text-anchor="middle">{t:g}</text>')
    o.append(f'<line x1="{left}" y1="{Y(0.05):.1f}" x2="{w-right}" y2="{Y(0.05):.1f}" class="refl"/><text x="{w-right-4}" y="{Y(0.05)-6:.1f}" class="tick" text-anchor="end">松手距离 0.05</text>')
    for i, p in enumerate(A):
        if i == hl:
            continue
        pts = " ".join(f"{X(q[0]):.1f},{Y(((q[1]-q[3])**2+(q[2]-q[4])**2)**0.5):.1f}" for q in p)
        o.append(f'<polyline points="{pts}" class="thin"/>')
    p = A[hl]
    pts = [(X(q[0]), Y(((q[1]-q[3])**2+(q[2]-q[4])**2)**0.5)) for q in p]
    o.append(f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in pts)}" class="l1"/>' + "".join(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="4" class="dot1"/>' for a, b in pts))
    o.append(f'<text x="{(left+w-right)/2:.1f}" y="{h-6}" class="tick" text-anchor="middle">按下左键后的时间（秒）</text>')
    o.append('</svg>')
    left_svg = "".join(o)
    # right: screen-space paths of the highlighted cast
    W2, H2 = 440, 280; px0, py0, pw, ph = 10, 10, 420, 262
    xs = [q[1] for q in p] + [q[3] for q in p]; ys = [q[2] for q in p] + [q[4] for q in p]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    span = max(max(xs) - min(xs), (max(ys) - min(ys)) * 1.6) * 1.15
    SX = lambda x: px0 + pw / 2 + (x - cx) / span * pw
    SY = lambda y: py0 + ph / 2 + (y - cy) / span * pw / 1.6
    o = [f'<svg viewBox="0 0 {W2} {H2}" role="img" aria-label="瞄准圈与鱼的屏幕轨迹" class="chart">']
    a = [(SX(q[1]), SY(q[2])) for q in p]; f = [(SX(q[3]), SY(q[4])) for q in p]
    for (x1, y1), (x2, y2) in zip(a, f):
        o.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" class="grid"/>')
    o.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in f)}" class="l2"/>' + "".join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" class="dot2"/>' for x, y in f))
    o.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in a)}" class="l3"/>' + "".join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" class="ring3"/>' for x, y in a))
    o.append(f'<text x="{a[0][0]:.1f}" y="{a[0][1]+22:.1f}" class="dlab" text-anchor="middle">圈出现</text>')
    o.append(f'<text x="{f[0][0]:.1f}" y="{f[0][1]-12:.1f}" class="dlab" text-anchor="middle">鱼</text>')
    o.append(f'<text x="{a[-1][0]-4:.1f}" y="{a[-1][1]+26:.1f}" class="dlab" text-anchor="middle">松手</text></svg>')
    legend = '<div class="legend"><span><i class="ln l1"></i>示例这一竿</span><span><i class="ln grey"></i>其余 ' + str(len(A) - 1) + ' 竿</span><span><i class="ln l3"></i>瞄准圈轨迹</span><span><i class="ln l2"></i>鱼的轨迹</span></div>'
    return legend + f'<div class="g2">{left_svg}{"".join(o)}</div>'


def focus_chart():
    F = D["focus"]; n = len(F["focused"]); t0 = F["t0"]
    w, left, right = 760, 120, 16
    X = lambda s: left + (w - left - right) * (s - t0) / n
    h = 8 + 2 * 32 + 50
    o = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="对话框导致失焦的时间线" class="chart">']
    for r, (lab, k, on, off) in enumerate((("游戏在前台", "focused", "s3", "pos"), ("Agent 在运行", "active", "s1", "ign"))):
        y = 8 + r * 32
        o.append(f'<text x="{left-10}" y="{y+17}" class="lab" text-anchor="end">{lab}</text>')
        v = F[k]; i = 0
        while i < n:
            j = i
            while j < n and v[j] == v[i]:
                j += 1
            o.append(f'<rect x="{X(t0+i):.1f}" y="{y+4}" width="{X(t0+j)-X(t0+i):.1f}" height="18" class="{on if v[i] else off}"><title>{lab}：{"是" if v[i] else "否"} {t0+i}–{t0+j} s</title></rect>')
            i = j
    for e in F["dialog"]:
        o.append(f'<line x1="{X(e):.1f}" y1="4" x2="{X(e):.1f}" y2="{8+64+4}" class="refl"/>')
    e0, e1 = F["dialog"][0], F["dialog"][-1]
    o.append(f'<text x="{X(e0)+6:.1f}" y="{8+64+20}" class="tick">{e0:.0f} s 识别到对话框 → 单击落在窗口外</text>')
    o.append(f'<text x="{X(e1)-6:.1f}" y="{8+64+20}" class="tick" text-anchor="end">{e1:.0f} s 用户点回窗口</text>')
    for s in range(t0, t0 + n + 1, 100):
        o.append(f'<text x="{X(s):.1f}" y="{h-6}" class="tick" text-anchor="middle">{s}</text>')
    o.append("</svg>")
    return "".join(o)


def ablation_cards():
    cards = [
        ("瞄准阶段跟鱼", "跟住鱼的比例", 41, 95, "%", "低分辨率头 → 高分辨率头", True),
        ("红线连点", "失败段连点概率", 0.42, 0.81, "", "+ 细线颜色通道", True),
        ("夜间竿状态", "36 步「等待」判对", 29, 35, "", "V-JEPA → 高分辨率 rod_head", True),
        ("俯仰：视角过平", "应往下压（越大越好）", 18, 66, "", "合并 → 独立 pitch_head", True),
        ("巡岛：走向内陆", "错误右转（越小越好）", 64, 4, "", "v11 → v12 转身示范", True),
        ("远处的鱼", "每 10 分钟钓上", 12.2, 8.6, "", "放弃 → 原地等 15 s（已回退）", False),
    ]
    out = []
    for t, m, a, b, u, how, ok in cards:
        mx = max(a, b) or 1
        out.append(f'<div class="card"><div class="ct">{t}</div><div class="cm">{m}</div>'
                   f'<div class="cb"><span class="cl">之前</span><span class="track"><i class="before" style="width:{a/mx*100:.0f}%"></i></span><b>{a:g}{u}</b></div>'
                   f'<div class="cb"><span class="cl">之后</span><span class="track"><i class="{"after" if ok else "worse"}" style="width:{b/mx*100:.0f}%"></i></span><b>{b:g}{u}</b></div>'
                   f'<div class="ch">{how}</div></div>')
    return '<div class="cards">' + "".join(out) + "</div>"


def vfm_grid():
    names = {"day": "白天", "dusk": "黄昏", "night": "夜里", "snow_night": "雪夜"}
    head = '<div class="vg"><div></div><div class="vh">原画面</div><div class="vh">DINOv2 特征（前 3 个主成分着色）</div><div class="vh">找鱼头输出</div>'
    rows = "".join(f'<div class="vr">{n}</div>' + "".join(f'<img src="{img(f"vfm_{k}_{t}")}" alt="{n} {t}" loading="lazy">' for t in ("rgb", "pca", "heat")) for k, n in names.items())
    return head + rows + "</div>"


LOOP = """
<svg viewBox="0 0 900 300" class="diagram" role="img" aria-label="迭代流程">
 <defs><marker id="ar4" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" class="ah"/></marker></defs>
 <g class="box"><rect x="10" y="30" width="150" height="70" rx="8"/><text x="85" y="58">① 定义任务</text><text x="85" y="80" class="sm">动作、节拍、状态</text></g>
 <g class="box"><rect x="190" y="30" width="150" height="70" rx="8"/><text x="265" y="58">② 录人类示范</text><text x="265" y="80" class="sm">画面 + 键鼠，F10 标记</text></g>
 <g class="box enc"><rect x="370" y="30" width="150" height="70" rx="8"/><text x="445" y="58">③ 对齐 + 提特征</text><text x="445" y="80" class="sm">5 Hz，冻结编码器</text></g>
 <g class="box head"><rect x="550" y="30" width="150" height="70" rx="8"/><text x="625" y="58">④ 自动标签</text><text x="625" y="80" class="sm">按键反推 / 伪标签 / 合成</text></g>
 <g class="box head"><rect x="730" y="30" width="160" height="70" rx="8"/><text x="810" y="58">⑤ 训练小头</text><text x="810" y="80" class="sm">几分钟到几十分钟</text></g>
 <g class="box"><rect x="730" y="190" width="160" height="70" rx="8"/><text x="810" y="218">⑥ 离线考卷</text><text x="810" y="240" class="sm">固定片段，先过再实跑</text></g>
 <g class="box ctl"><rect x="500" y="190" width="200" height="70" rx="8"/><text x="600" y="218">⑦ 状态机 + 实跑</text><text x="600" y="240" class="sm">Agent 运行时同步录像</text></g>
 <g class="box ctl"><rect x="250" y="190" width="220" height="70" rx="8"/><text x="360" y="218">⑧ 找失败</text><text x="360" y="240" class="sm">日志对齐录像，逐个看失败处</text></g>
 <path d="M160,65 H188" class="ln" marker-end="url(#ar4)"/><path d="M340,65 H368" class="ln" marker-end="url(#ar4)"/>
 <path d="M520,65 H548" class="ln" marker-end="url(#ar4)"/><path d="M700,65 H728" class="ln" marker-end="url(#ar4)"/>
 <path d="M810,100 V188" class="ln" marker-end="url(#ar4)"/><path d="M730,225 H702" class="ln" marker-end="url(#ar4)"/>
 <path d="M500,225 H472" class="ln" marker-end="url(#ar4)"/>
 <path d="M250,225 H140 C110,225 110,170 140,140 L250,108" class="ln dash" marker-end="url(#ar4)"/>
 <text x="130" y="285" class="sm">补数据：纠正示范、难负例、新场景录像</text>
 <path d="M360,190 C360,150 550,150 600,102" class="ln dash" marker-end="url(#ar4)"/>
 <text x="430" y="148" class="sm">改标签</text>
</svg>"""


def head_cards():
    C = [
        ("东西在哪", "定位：目标、准星、按钮", "DINOv2 高分辨率特征格 + 2 层卷积热力图头", "伪标签轨迹 + 少量人工核对；弱检测设「忽略」", "找鱼、瞄准圈"),
        ("现在是什么状态", "离散状态：界面、弹窗、阶段", "DINOv2 特征 + 分类头", "从按键节奏反推；罕见画面用合成", "竿状态、咬钩、对话框、体力、计数"),
        ("该往哪走 / 转多少", "连续控制：移动、视角", "DINOv2 低分辨率 + 回归头（遮掉界面）", "鼠标位移；用未来 1–2 秒均值作标签", "巡岛转向、俯仰"),
        ("节奏与时序", "动作时机、连续事件", "V-JEPA 2 多帧特征 + 小网络", "行为克隆（模仿人类按键）", "拉鱼长按 / 松开"),
        ("细小的颜色差异", "细线、颜色提示", "在 DINOv2 特征旁拼接颜色通道", "同上；DINOv2 对颜色不敏感，需显式补充", "红线连点"),
    ]
    out = []
    for q, sub_, arch, lab, ex in C:
        out.append(f'<div class="hcard"><div class="hq">{q}</div><div class="hs">{sub_}</div>'
                   f'<div class="hk">结构</div><div>{arch}</div><div class="hk">标签</div><div>{lab}</div>'
                   f'<div class="hk">本项目</div><div class="hx">{ex}</div></div>')
    return '<div class="hcards">' + "".join(out) + "</div>"


def budget_chart():
    C = D["counts"]
    rows = [("找鱼（有鱼帧）", C["fish"][0], "hl", "伪标签，无人工画框"), ("竿状态（拉鱼步）", C["rod"][3], "hl", "按键反推"),
            ("对话框（合成正例）", 2913, "hl", "由 1 张截图合成"), ("红线（连点步）", C["line"][0], "hl", "按键反推"),
            ("咬钩（正例步）", C["bite"][0], "hl", "按键反推"), ("钓上计数（弹窗步）", C["catch"][0], "hl", "候选 + 人工核对")]
    return hbars([(a, b, c, f"{a}：{b}（{d}）") for a, b, c, d in rows], 7600, ticks=(0, 2000, 4000, 6000), left=190, aria="各任务头正例数量")


HISTORY = [  # day index (0 = 12-16), lane, text
    (0.3, 0, "约 20 分钟人类录像 → 第一版可跑：能巡岛、自动钓鱼"),
    (1.0, 1, "端到端模仿：0 条 → 搁置"),
    (1.3, 0, "改为「能跑的程序 + 逐块换成模型」"),
    (1.6, 1, "高分辨率找鱼 / 咬钩 / 红线 / 体力头"),
    (1.9, 0, "雪夜找鱼 v4、红线颜色通道"),
    (2.3, 1, "巡岛 v7–v8：补内陆、码头示范"),
    (2.6, 0, "钓上计数头、竿状态头、显卡预处理"),
    (3.1, 1, "巡岛 v9–v12、俯仰头"),
    (3.5, 0, "4.4 小时连续运行"),
    (4.2, 1, "对话框头；原地等鱼实验（回退）"),
    (4.7, 0, "瞄准跟鱼换高分辨率头"),
    (5.1, 1, "对话框点击修复"),
]
HIST_RUNS = [(1.8, 13.3, "当天最好一局"), (3.5, 15.3, "4.4 h 长跑"), (4.3, 15.8, "夜跑前 2.5 h"), (4.6, 12.2, "下午"), (4.9, 8.6, "原地等鱼（回退）"), (5.1, 19.8, "当前版本")]


def history_chart():
    w, h, left, right, top = 900, 230, 40, 20, 26
    ph = 150
    X = lambda d: left + (w - left - right) * d / 6
    Y = lambda v: top + ph * (1 - v / 22)
    o = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="钓鱼 Agent 的开发过程" class="chart">']
    for v in (0, 10, 20):
        o.append(f'<line x1="{left}" y1="{Y(v):.1f}" x2="{w-right}" y2="{Y(v):.1f}" class="grid"/><text x="{left-6}" y="{Y(v)+4:.1f}" class="tick" text-anchor="end">{v}</text>')
    o.append(f'<text x="{left+4}" y="{top-10}" class="tick">每 10 分钟钓上（实跑）</text>')
    for i, dname in enumerate(["12-16", "12-17", "12-18", "12-19", "12-20", "12-21"]):
        o.append(f'<line x1="{X(i):.1f}" y1="{top}" x2="{X(i):.1f}" y2="{top+ph}" class="grid"/><text x="{X(i)+(w-left-right)/12:.1f}" y="{top+ph+22}" class="lab" text-anchor="middle">{dname}</text>')
    good = [r for r in HIST_RUNS if "回退" not in r[2]]
    o.append(f'<polyline points="{" ".join(f"{X(d):.1f},{Y(v):.1f}" for d, v, _ in good)}" class="l1"/>')
    for d, v, lab in HIST_RUNS:
        bad = "回退" in lab
        o.append(f'<circle cx="{X(d):.1f}" cy="{Y(v):.1f}" r="5" class="{"dotbad" if bad else "dot1"}"><title>{lab}：{v}</title></circle>'
                 f'<text x="{X(d):.1f}" y="{Y(v)+(18 if bad else -10):.1f}" class="dlab" text-anchor="middle">{v}</text>')
    o.append("</svg>")
    days = [[] for _ in range(6)]
    for d, _, text in HISTORY:
        days[int(d)].append(text)
    grid = '<div class="hist">' + "".join('<div>' + "".join(f'<p>{t}</p>' for t in ts) + '</div>' for ts in days) + '</div>'
    return "".join(o) + grid


STAGES = [
    ("0", "观察与拆解", "人玩，Agent 不动", "录 20–30 分钟人类正常游玩；把玩法拆成阶段，写下每个阶段要看懂什么、按什么键", "拆解工作表填完；每个阶段至少有几段示范", "第一批人类录像约 20 分钟，后来补到人手钓鱼 12 段 28 分钟；统计人类 111 次抛竿，得到瞄准增益和最远射程"),
    ("1", "跑通一个闭环", "Agent 做完整一轮，可用简单逻辑", "先用最直接的方法串起「发现 → 接近 → 动作 → 确认」，宁可慢、宁可用规则", "无人操作完成一轮，并能重复", "第一版只用约 20 分钟人类录像训练，已能巡岛和自动钓鱼（2 分钟 4 竿 4 中），只是会卡地形、视角处理不好；端到端模仿一条没钓上，被放弃"),
    ("2", "逐块换成模型", "每次只换一块", "按出错频率排序，一次把一块逻辑换成学出来的判断头；离线考卷通过后实跑", "换后实跑不比原来差，否则回退", "找鱼、咬钩、红线、体力、竿状态、计数依次替换；每块都有考卷"),
    ("3", "实跑纠错", "Agent 跑，人只看录像和标记", "Agent 运行时同步录像，人在出错处按 F10；逐个分析失败，补纠正示范或难负例", "考卷上的老问题不复发；每 10 分钟产出稳定上升", "巡岛 v5 → v12，补录约 28 段纠正示范；找鱼 v1 → v5"),
    ("4", "长跑与异常", "Agent 连续数小时无人值守", "处理弹窗、体力、卡住、失焦、光标等「人会顺手做的事」；看长时间统计", "连续数小时不停摆；异常都能自己恢复", "对话框头、卡住检测、失焦保护；4.4 小时连续运行 404 条"),
]


def stage_chart():
    w, h = 900, 190
    o = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="人机分工随阶段变化" class="chart">']
    n = len(STAGES); bw = (w - 40) / n
    human = [1.0, 0.6, 0.4, 0.2, 0.05]
    for i, (k, name, who, *_r) in enumerate(STAGES):
        x = 20 + i * bw
        o.append(f'<text x="{x+bw/2:.1f}" y="22" class="lab" text-anchor="middle" font-weight="600">阶段 {k} · {name}</text>')
        hh = 110
        o.append(f'<rect x="{x+12:.1f}" y="36" width="{bw-24:.1f}" height="{hh*human[i]:.1f}" class="r0" rx="4"><title>人的投入（示意）</title></rect>')
        o.append(f'<rect x="{x+12:.1f}" y="{36+hh*human[i]+2:.1f}" width="{bw-24:.1f}" height="{max(hh*(1-human[i])-2,0):.1f}" class="s1" rx="4"><title>Agent 自己完成（示意）</title></rect>')
        o.append(f'<text x="{x+bw/2:.1f}" y="{36+hh+24:.1f}" class="tick" text-anchor="middle">{who}</text>')
        if i < n - 1:
            o.append(f'<text x="{x+bw:.1f}" y="95" class="tick" text-anchor="middle">→</text>')
    o.append("</svg>")
    return '<div class="legend"><span><i class="sw r0"></i>人：操作、示范、看录像</span><span><i class="sw s1"></i>Agent 自己完成</span><span class="note">（示意，不是测量值）</span></div>' + "".join(o)


def stage_cards():
    out = []
    for k, name, who, do, done, ex in STAGES:
        out.append(f'<div class="scard"><div class="sn">{k}</div><div class="sb"><div class="st">{name}<span>{who}</span></div>'
                   f'<div><b>做什么</b>　{do}</div><div><b>过关标准</b>　{done}</div><div class="sx"><b>钓鱼项目里</b>　{ex}</div></div></div>')
    return '<div class="scards">' + "".join(out) + "</div>"


FLYWHEEL = """
<svg viewBox="0 0 900 330" class="diagram" role="img" aria-label="数据飞轮">
 <defs><marker id="ar5" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" class="ah"/></marker></defs>
 <g class="box ctl"><rect x="340" y="10" width="220" height="62" rx="31"/><text x="450" y="36">Agent 实跑</text><text x="450" y="56" class="sm">同步录像 + 每步日志 + F10 标记</text></g>
 <g class="box"><rect x="660" y="110" width="220" height="62" rx="31"/><text x="770" y="136">定位失败</text><text x="770" y="156" class="sm">日志对齐录像，逐个看</text></g>
 <g class="box head"><rect x="560" y="250" width="320" height="70" rx="10"/><text x="720" y="274">分类补救</text><text x="720" y="294" class="sm">看错 → 难负例 / 伪标签 / 改输入</text><text x="720" y="310" class="sm">做错 → 人类纠正示范　没见过 → 新录像 / 合成</text></g>
 <g class="box enc"><rect x="120" y="250" width="320" height="70" rx="10"/><text x="280" y="274">重训 + 考卷</text><text x="280" y="294" class="sm">只改一处；旧考卷全部重考</text><text x="280" y="310" class="sm">不比原来好就不上线</text></g>
 <g class="box"><rect x="20" y="110" width="220" height="62" rx="31"/><text x="130" y="136">上线新版本</text><text x="130" y="156" class="sm">旧版本留备份，可一键退回</text></g>
 <path d="M560,45 C640,50 700,80 740,108" class="ln" marker-end="url(#ar5)"/>
 <path d="M790,172 C800,210 790,230 770,248" class="ln" marker-end="url(#ar5)"/>
 <path d="M560,285 H442" class="ln" marker-end="url(#ar5)"/>
 <path d="M150,250 C120,220 120,200 125,174" class="ln" marker-end="url(#ar5)"/>
 <path d="M160,110 C220,60 280,45 338,42" class="ln" marker-end="url(#ar5)"/>
 <text x="450" y="160" class="sm">每转一圈：Agent 更强 → 跑得更久 → 录到更多数据</text>
 <text x="450" y="180" class="sm">约 14 小时 Agent 实跑录像主要用于调试；训练的人类示范不到 1 小时</text>
</svg>"""


def failure_cards():
    C = [
        ("看错了", "模型的判断不对：漏看、误报、晚一步", "补难负例、补伪标签、加输入（分辨率 / 颜色通道）；不要调阈值", "小鱼漏看 → 149 条弱轨迹人工核对；红线晚两步 → 加颜色通道"),
        ("做错了", "看对了，但动作或走法不对", "录一段人类在同样情况下的正确操作（纠正示范），或改状态机里的逻辑", "顶着码头 → 补 11 段码头示范；跑向内陆 → 补转身示范"),
        ("没见过", "新天气、新地形、新弹窗", "录少量真实片段；罕见画面截图合成；光照增强", "雪夜 → 补雪夜录像 + 增强；新鱼对话框 → 1 张截图合成 2913 张"),
        ("环境干扰", "失焦、光标跑出窗口、游戏卡顿", "在控制层加保护：确认前台、把光标放回窗口、超时兜底", "对话框点到窗口外 → 单击前先移光标并确认前台"),
    ]
    return '<div class="hcards">' + "".join(
        f'<div class="hcard"><div class="hq">{a}</div><div class="hs">{b}</div><div class="hk">对策</div><div>{c}</div><div class="hk">钓鱼项目里</div><div class="hx">{d}</div></div>'
        for a, b, c, d in C) + "</div>"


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
<svg viewBox="0 0 900 270" class="diagram" role="img" aria-label="控制状态机">
 <defs><marker id="ar2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" class="ah"/></marker></defs>
 <g class="box"><rect x="12" y="60" width="190" height="70" rx="35"/><text x="107" y="90">巡岛</text><text x="107" y="110" class="sm">patrol_head + pitch_head</text></g>
 <g class="box"><rect x="262" y="60" width="160" height="70" rx="35"/><text x="342" y="90">贴岸对准</text><text x="342" y="110" class="sm">朝鱼走到水边</text></g>
 <g class="box"><rect x="482" y="60" width="160" height="70" rx="35"/><text x="562" y="90">抛竿瞄准</text><text x="562" y="110" class="sm">闭环拖圈 · 跟鱼</text></g>
 <g class="box"><rect x="702" y="60" width="186" height="70" rx="35"/><text x="795" y="90">等咬钩 / 拉鱼</text><text x="795" y="110" class="sm">起竿 · 红线连点</text></g>
 <path d="M202,95 H260" class="ln" marker-end="url(#ar2)"/><text x="231" y="85" class="sm">发现鱼</text>
 <path d="M422,95 H480" class="ln" marker-end="url(#ar2)"/><text x="451" y="85" class="sm">进入射程</text>
 <path d="M642,95 H700" class="ln" marker-end="url(#ar2)"/><text x="671" y="85" class="sm">圈压中鱼</text>
 <path d="M795,130 C795,190 107,190 107,132" class="ln" marker-end="url(#ar2)"/><text x="450" y="200" class="sm">钓上 / 超时 / 竿已收回 → 左转回海岸继续巡岛</text>
 <path d="M342,60 C342,28 107,28 107,58" class="ln dash" marker-end="url(#ar2)"/><text x="225" y="22" class="sm">鱼太远 / 鱼影消失</text>
 <g class="box int"><rect x="150" y="222" width="600" height="34" rx="6"/><text x="450" y="244" class="sm">任意状态可中断：对话框 → 单击关闭 · 没体力 → 按 Z · 卡住 → 脱困 · 失焦 → 暂停</text></g>
</svg>"""

LABELS = """
<svg viewBox="0 0 900 210" class="diagram" role="img" aria-label="标签生成流程">
 <defs><marker id="ar3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" class="ah"/></marker></defs>
 <g class="box"><rect x="10" y="20" width="170" height="70" rx="8"/><text x="95" y="50">录像</text><text x="95" y="70" class="sm">video.mp4 · frames.csv</text></g>
 <g class="box"><rect x="10" y="110" width="170" height="70" rx="8"/><text x="95" y="140">键鼠事件</text><text x="95" y="160" class="sm">input.jsonl（Raw Input）</text></g>
 <g class="box enc"><rect x="240" y="20" width="190" height="70" rx="8"/><text x="335" y="50">5 Hz 对齐 + 编码</text><text x="335" y="70" class="sm">冻结编码器提特征并缓存</text></g>
 <g class="box head"><rect x="240" y="110" width="190" height="70" rx="8"/><text x="335" y="140">自动标签</text><text x="335" y="160" class="sm">按键反推 · 前瞻 · 伪标签 · 合成</text></g>
 <g class="box"><rect x="490" y="65" width="170" height="70" rx="8"/><text x="575" y="95">人工核对</text><text x="575" y="115" class="sm">只看可疑样本缩略图</text></g>
 <g class="box ctl"><rect x="720" y="65" width="170" height="70" rx="8"/><text x="805" y="95">训练任务头</text><text x="805" y="115" class="sm">离线考卷 → 实跑对照</text></g>
 <path d="M180,55 H238" class="ln" marker-end="url(#ar3)"/><path d="M180,145 H238" class="ln" marker-end="url(#ar3)"/>
 <path d="M335,90 V108" class="ln" marker-end="url(#ar3)"/>
 <path d="M430,145 C460,145 460,100 488,100" class="ln" marker-end="url(#ar3)"/>
 <path d="M660,100 H718" class="ln" marker-end="url(#ar3)"/>
 <path d="M805,135 V198 H95 V182" class="ln dash" marker-end="url(#ar3)"/><text x="560" y="193" class="sm">实跑录像回流为新数据（自训练 / 纠正示范）</text>
</svg>"""

# ================================================================= CSS
CSS = """
:root,[data-theme="light"]{--bg-base:#f4f6f9;--bg-elevated:#e9eef4;--bg-card:#ffffff;--bg-card-hover:#fafcff;--bg-subtle:#dfe6ef;--bg-console:#f7f9fc;--border:rgba(15,23,42,.09);--border-strong:rgba(15,23,42,.18);--text-primary:#0f172a;--text-secondary:#475569;--text-muted:#64748b;
--accent-primary:#2563eb;--accent-primary-soft:rgba(37,99,235,.10);--accent-gold:#b45309;--accent-gold-soft:rgba(180,83,9,.11);--accent-emerald:#059669;--accent-emerald-soft:rgba(5,150,105,.11);--accent-rose:#e11d48;--accent-rose-soft:rgba(225,29,72,.10);--accent-violet:#7c3aed;--accent-violet-soft:rgba(124,58,237,.10);
--header-bg:rgba(244,246,249,.88);--shadow-lg:0 12px 32px rgba(15,23,42,.07);--on-accent:#ffffff;--chart-grey:#a7b0bd;--card-glow:var(--accent-primary-soft)}
[data-theme="dark"]{--bg-base:#0a0d14;--bg-elevated:#111622;--bg-card:#151c2c;--bg-card-hover:#1b2438;--bg-subtle:#1f2940;--bg-console:#0d121d;--border:rgba(255,255,255,.09);--border-strong:rgba(255,255,255,.19);--text-primary:#f1f5f9;--text-secondary:#94a3b8;--text-muted:#64748b;
--accent-primary:#38bdf8;--accent-primary-soft:rgba(56,189,248,.14);--accent-gold:#f59e0b;--accent-gold-soft:rgba(245,158,11,.15);--accent-emerald:#10b981;--accent-emerald-soft:rgba(16,185,129,.15);--accent-rose:#f43f5e;--accent-rose-soft:rgba(244,63,94,.15);--accent-violet:#a78bfa;--accent-violet-soft:rgba(167,139,250,.15);
--header-bg:rgba(10,13,20,.88);--shadow-lg:0 20px 48px rgba(0,0,0,.50);--on-accent:#0a0d14;--chart-grey:#4b5568}
:root{--bg:var(--bg-base);--surface:var(--bg-console);--ink:var(--text-primary);--ink2:var(--text-secondary);--line:var(--border);--acc:var(--accent-primary);--acc2:var(--accent-gold);--s1:var(--accent-primary);--s2:var(--accent-gold);--s3:var(--accent-emerald);--s4:var(--accent-violet);--grey:var(--chart-grey);--code:var(--bg-elevated);--red:var(--accent-rose);
--f-sans:"PingFang SC","Microsoft YaHei UI","Segoe UI",system-ui,sans-serif;--f-serif:"Noto Serif SC","Source Han Serif SC","Songti SC",Georgia,serif;--f-mono:"JetBrains Mono","Cascadia Code",Consolas,monospace}
*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:76px}
body{margin:0;background:var(--bg-base);color:var(--text-primary);font:15px/1.72 var(--f-sans);transition:background .15s,color .15s}
a{color:var(--accent-primary)}
.top-nav{position:sticky;top:0;z-index:50;background:var(--header-bg);backdrop-filter:blur(14px) saturate(1.4);-webkit-backdrop-filter:blur(14px) saturate(1.4);border-bottom:1px solid var(--border)}
.top-nav .in{max-width:1240px;margin:0 auto;padding:0 24px;height:58px;display:flex;align-items:center;gap:22px}
.brand{font-weight:800;color:var(--text-primary);text-decoration:none;display:flex;align-items:center;gap:9px;white-space:nowrap}
.brand .no{font:600 11.5px var(--f-mono);color:var(--accent-primary);background:var(--accent-primary-soft);border-radius:999px;padding:2px 9px}
.top-nav nav{display:flex;gap:4px;flex:1;overflow-x:auto}.top-nav nav a{color:var(--text-secondary);text-decoration:none;font-size:13.5px;padding:6px 10px;border-radius:8px;white-space:nowrap}
.top-nav nav a:hover{color:var(--text-primary);background:var(--bg-elevated)}
.theme-btn{font:inherit;font-size:13px;color:var(--text-primary);background:var(--bg-card);border:1px solid var(--border-strong);border-radius:10px;padding:6px 12px;cursor:pointer;white-space:nowrap}
.theme-btn:active,.pill:active{transform:scale(.97)}
#scrollProgress{position:absolute;left:0;bottom:-1px;height:2px;width:0;background:linear-gradient(90deg,var(--accent-primary),var(--accent-violet),var(--accent-emerald))}
.wrap{max-width:1240px;margin:0 auto;padding:0 24px}
.hero{position:relative;padding:58px 24px 34px}
body{overflow-x:hidden}
.hero:before{content:"";position:absolute;left:-30vw;right:-30vw;top:-160px;height:620px;background:radial-gradient(640px 320px at 38% 40%,var(--accent-primary-soft),transparent 70%),radial-gradient(560px 300px at 68% 20%,var(--accent-violet-soft),transparent 70%);pointer-events:none}
.hero>*{position:relative}
.eyebrow{display:inline-block;font:600 12px var(--f-mono);letter-spacing:.12em;color:var(--accent-primary);background:var(--accent-primary-soft);border:1px solid var(--border);border-radius:999px;padding:4px 14px}
.hero h1{font-family:var(--f-serif);font-size:clamp(28px,4.2vw,48px);line-height:1.22;margin:18px 0 10px;letter-spacing:.01em}
.hero h1 .hl{color:var(--accent-primary)}
.hero .sub{font-size:16px;color:var(--text-secondary);margin:0 0 14px}
.hero .lede{max-width:860px;color:var(--text-secondary);font-size:15.5px}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:26px 0 0}
.kpi{background:var(--bg-card);border:1px solid var(--border);border-radius:14px;padding:16px 20px;box-shadow:var(--shadow-lg);border-left:4px solid var(--kc,var(--accent-primary))}
.kpi .v{font:700 30px/1.2 var(--f-mono);color:var(--kc,var(--accent-primary))}.kpi .k{color:var(--text-secondary);font-size:13px;margin-top:4px}
.abstract{background:var(--bg-card);border:1px solid var(--border);border-left:4px solid var(--accent-primary);border-radius:14px;padding:18px 24px;margin:22px 0 0;box-shadow:var(--shadow-lg)}
.filter-bar{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin:26px auto 18px}
.pill{font:inherit;font-size:13px;color:var(--text-secondary);background:var(--bg-card);border:1px solid var(--border-strong);border-radius:999px;padding:5px 14px;cursor:pointer;transition:all .12s}
.pill.on{color:var(--on-accent);background:var(--accent-primary);border-color:var(--accent-primary)}
.filter-bar .cnt{margin-left:auto;font:12.5px var(--f-mono);color:var(--text-muted)}
.layout{display:grid;grid-template-columns:220px minmax(0,1fr);gap:26px;align-items:start;padding-bottom:70px}
aside{position:sticky;top:74px;max-height:calc(100vh - 90px);overflow:auto;font-size:13px;background:var(--bg-card);border:1px solid var(--border);border-radius:14px;padding:16px 14px}
aside a{display:block;color:var(--text-secondary);text-decoration:none;padding:3px 6px;border-radius:6px;line-height:1.45}aside a:hover{color:var(--accent-primary);background:var(--accent-primary-soft)}aside a.sub{padding-left:18px;font-size:12px}
aside a.hide{display:none}aside a.active{color:var(--accent-primary);background:var(--accent-primary-soft);font-weight:650;box-shadow:inset 3px 0 0 var(--accent-primary)}aside a.sub.active{font-weight:600}
.top-nav nav a.active{color:var(--accent-primary);background:var(--accent-primary-soft)}
@media(min-width:1760px){.layout{display:block}aside{position:fixed;top:74px;left:max(16px,calc((100vw - 1240px)/2 - 236px));width:220px;max-height:calc(100vh - 92px)}}aside .t{font-weight:700;color:var(--text-primary);margin:0 0 8px 6px}
main{min-width:0}
.section-card{background:var(--bg-card);border:1px solid var(--border);border-radius:20px;padding:24px 30px 30px;margin:0 0 22px;box-shadow:var(--shadow-lg);position:relative;overflow:hidden}
.section-card.hide{display:none}
.sec-head{margin:-24px -30px 18px;padding:24px 30px 18px;background:linear-gradient(135deg,var(--card-glow),transparent 65%);border-bottom:1px solid var(--border)}
.sec-num{font:600 11.5px var(--f-mono);letter-spacing:.14em;color:var(--accent-primary);text-transform:uppercase}
.sec-title{font-size:clamp(23px,3vw,33px);line-height:1.3;margin:6px 0 6px;font-weight:800}
.sec-desc{max-width:860px;color:var(--text-secondary);margin:0}
h3{font-size:18px;margin:30px 0 8px;padding-left:12px;border-left:3px solid var(--accent-primary)}
.table-wrap{overflow-x:auto;margin:12px 0;border:1px solid var(--border);border-radius:12px}
table{width:100%;border-collapse:collapse;font-size:14px;background:var(--bg-card)}
th,td{border-bottom:1px solid var(--border);padding:9px 12px;text-align:left;vertical-align:top}
tr:last-child td{border-bottom:0}tbody tr:hover td{background:var(--bg-card-hover)}
th{font-weight:600;color:var(--text-secondary);font-size:12.5px;letter-spacing:.04em;text-transform:uppercase;background:var(--bg-elevated)}
td.num,th.num{text-align:right;font-family:var(--f-mono);white-space:nowrap}
main figure img,.vg img{cursor:zoom-in}
.lightbox{position:fixed;inset:0;z-index:100;background:rgba(5,8,14,.86);display:none;align-items:center;justify-content:center;padding:30px;cursor:zoom-out}
.lightbox.on{display:flex}.lightbox img{max-width:96vw;max-height:92vh;border-radius:10px;box-shadow:0 20px 60px rgba(0,0,0,.6)}
details{background:var(--bg-console);border:1px solid var(--border);border-radius:12px;padding:10px 16px;margin:12px 0}details summary{cursor:pointer;font-weight:650}
footer{border-top:1px solid var(--border);color:var(--text-muted);font-size:12.5px;padding:22px 0 40px;text-align:center}
@media(max-width:980px){.layout{grid-template-columns:1fr}aside{display:none}.top-nav nav{display:none}}
@media(max-width:720px){.kpis{grid-template-columns:1fr 1fr}.section-card{padding:18px 16px}.sec-head{margin:-18px -16px 14px;padding:18px 16px 14px}}
@media print{.top-nav,aside,.filter-bar{display:none}.layout{display:block}figure{break-inside:avoid}.section-card{box-shadow:none}}
*{box-sizing:border-box}
h3{font-size:18px;margin:34px 0 8px}
p{margin:10px 0}
.callout{background:var(--surface);border:1px solid var(--line);border-left:4px solid var(--s3);border-radius:8px;padding:12px 18px;margin:16px 0}
.callout.tribute{border-left-color:var(--accent-violet);background:var(--accent-violet-soft)}.callout.warn{border-left-color:var(--accent-gold);background:var(--accent-gold-soft)}
figure{margin:22px 0}figcaption{color:var(--ink2);font-size:13px;margin-top:8px;line-height:1.6}
figure img{width:100%;border-radius:8px;display:block;border:1px solid var(--line)}
.vwrap{position:relative}.vwrap video{width:100%;height:auto;display:block;border-radius:8px;background:#000}
.playbig{position:absolute;left:50%;top:40%;transform:translate(-50%,-50%);display:flex;flex-direction:column;align-items:center;gap:10px;background:none;border:0;cursor:pointer;color:var(--on-accent);font:inherit;font-size:15px;font-weight:650;text-shadow:0 1px 6px rgba(0,0,0,.8)}
.playbig svg{width:96px;height:96px;padding:13px;border-radius:50%;background:rgba(10,34,56,.72);border:3px solid #fff;box-shadow:0 6px 24px rgba(0,0,0,.45);transition:transform .15s,background .15s}
.playbig:hover svg{transform:scale(1.08);background:var(--acc)}.playbig:focus-visible svg{outline:3px solid var(--s4);outline-offset:4px}.playbig.hide{display:none}
@media(max-width:600px){.playbig svg{width:64px;height:64px;padding:8px}.playbig span{font-size:12px}}
.g2{display:grid;grid-template-columns:1fr 1fr;gap:12px;align-items:start}.g2 figure{margin:0}
.chart,.diagram{width:100%;height:auto;display:block;background:var(--surface);border:1px solid var(--line);border-radius:8px}
.chart .grid{stroke:var(--line)}.chart .axis{stroke:var(--ink2)}.chart .tick{fill:var(--ink2);font-size:12px}
.chart .lab{fill:var(--ink);font-size:13px}.chart .val{fill:var(--ink);font-size:13px;font-weight:600}
.chart .bar{fill:var(--grey)}.chart .bar.hl{fill:var(--acc)}.chart .bar.exp{opacity:.5}.chart .bar.warn{fill:var(--acc2)}
.chart .hit{fill:transparent}.chart .row:hover .hit{fill:var(--code)}
.chart .hbar{fill:var(--acc)}.chart .hbar:hover{opacity:.75}
.chart .refl{stroke:var(--ink);stroke-width:1.5;stroke-dasharray:4 3}
.chart .inlab{fill:#fff;font-size:11.5px;font-weight:600}
.chart polyline{fill:none;stroke-width:2.2;stroke-linejoin:round}.chart .l1{stroke:var(--s1)}.chart .l2{stroke:var(--s2)}.chart .l3{stroke:var(--s3)}
.chart .dlab{fill:var(--ink);font-size:12px}.chart .rapid{stroke:var(--red);stroke-width:5;opacity:.35}
.chart .trk{fill:var(--code)}.chart .on{fill:var(--ink2)}.r0{fill:var(--grey)}.ign{fill:var(--surface);stroke:var(--grey);stroke-dasharray:3 2}
.chart .pos{fill:var(--red)}.chart .neg{fill:color-mix(in srgb,var(--red) 18%,var(--surface))}.chart .dxbar{fill:var(--grey)}.chart .inlab.dk{fill:var(--ink)}
.legend .r0,.legend .grey{background:var(--grey)}.legend .ign{background:var(--surface);border:1px dashed var(--grey)}.legend .pos{background:var(--red)}.legend .neg{background:color-mix(in srgb,var(--red) 18%,var(--surface))}
.chart .thin{fill:none;stroke:var(--grey);stroke-width:1;opacity:.55}.chart .dot1{fill:var(--s1)}.chart .dot2{fill:var(--s2)}.chart .ring3{fill:var(--surface);stroke:var(--s3);stroke-width:2.5}
.legend .ln.grey{background:var(--grey)}
.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:16px 0}
.card{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.card .ct{font-weight:650}.card .cm{color:var(--ink2);font-size:12.5px;margin-bottom:6px}
.card .cb{display:grid;grid-template-columns:34px 1fr 52px;align-items:center;gap:8px;font-size:13px;margin:3px 0}
.card .cb b{text-align:right;font-variant-numeric:tabular-nums}.card .cl{color:var(--ink2);font-size:12px}
.card .track{height:10px;background:var(--code);border-radius:5px;overflow:hidden;display:block}.card .track i{display:block;height:100%;border-radius:5px}
.card .before{background:var(--grey)}.card .after{background:var(--s3)}.card .worse{background:var(--red)}
.card .ch{color:var(--ink2);font-size:12px;margin-top:6px}
.vg{display:grid;grid-template-columns:44px repeat(3,1fr);gap:6px;align-items:center;margin:16px 0 0}
.vg img{width:100%;border-radius:6px;display:block}.vh{font-size:12.5px;color:var(--ink2);text-align:center}.vr{font-size:13px;font-weight:600;text-align:center}
@media(max-width:720px){.cards{grid-template-columns:1fr}}
.hcards{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:12px;margin:16px 0}
.hcard{background:var(--surface);border:1px solid var(--line);border-top:4px solid var(--acc);border-radius:10px;padding:12px 14px;font-size:13.5px;line-height:1.6}
.hcard .hq{font-weight:700;font-size:15.5px}.hcard .hs{color:var(--ink2);font-size:12.5px;margin-bottom:6px}
.hcard .hk{color:var(--acc);font-size:12px;font-weight:600;margin-top:6px}.hcard .hx{color:var(--ink2)}
.steps{counter-reset:st;list-style:none;padding:0}.steps>li{position:relative;padding:4px 0 10px 44px;margin:0}
.steps>li:before{counter-increment:st;content:counter(st);position:absolute;left:0;top:4px;width:30px;height:30px;border-radius:50%;background:var(--acc);color:var(--on-accent);font-weight:700;text-align:center;line-height:30px}
.check li{list-style:none;margin-left:-22px}.check li:before{content:"✓";color:var(--s3);font-weight:700;margin-right:8px}
.chart .dotbad{fill:var(--red)}
.hist{display:grid;grid-template-columns:repeat(6,1fr);gap:6px;margin-top:6px}.hist div{background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:6px 8px}.hist p{margin:0 0 6px;font-size:12px;line-height:1.5;padding-left:10px;border-left:3px solid var(--acc)}
@media(max-width:720px){.hist{grid-template-columns:1fr 1fr}}
.scards{display:flex;flex-direction:column;gap:10px;margin:16px 0}
.scard{display:grid;grid-template-columns:48px 1fr;background:var(--surface);border:1px solid var(--line);border-radius:10px;overflow:hidden;font-size:14px}
.scard .sn{background:var(--acc);color:var(--on-accent);font-size:22px;font-weight:700;display:flex;align-items:center;justify-content:center}
.scard .sb{padding:10px 14px;line-height:1.7}.scard .st{font-weight:700;font-size:15.5px}.scard .st span{font-weight:400;color:var(--ink2);font-size:12.5px;margin-left:10px}
.scard b{color:var(--acc);font-weight:600;font-size:12.5px}.scard .sx{color:var(--ink2)}
.s1{fill:var(--s1)}.s2{fill:var(--s2)}.s3{fill:var(--s3)}.s4{fill:var(--s4)}
.legend{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:13px;color:var(--ink2);margin:6px 0}
.legend .sw{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-1px}
.legend .ln{display:inline-block;width:18px;height:3px;border-radius:2px;margin-right:6px;vertical-align:3px}
.legend .s1,.legend .l1{background:var(--s1)}.legend .s2,.legend .l2{background:var(--s2)}.legend .s3,.legend .l3{background:var(--s3)}.legend .s4{background:var(--s4)}.legend .rapidsw{background:var(--red);opacity:.5}
.diagram text{fill:var(--ink);font-size:15px;text-anchor:middle;font-weight:600}.diagram text.sm{font-size:12px;font-weight:400;fill:var(--ink2)}
.diagram .box rect{fill:var(--code);stroke:var(--line);stroke-width:1.5}
.diagram .enc rect{fill:color-mix(in srgb,var(--acc) 14%,var(--surface));stroke:var(--acc)}
.diagram .head rect{fill:color-mix(in srgb,var(--s3) 14%,var(--surface));stroke:var(--s3)}
.diagram .ctl rect{fill:color-mix(in srgb,var(--acc2) 14%,var(--surface));stroke:var(--acc2)}
.diagram .int rect{fill:var(--surface);stroke:var(--grey);stroke-dasharray:4 3}
.diagram .ln{fill:none;stroke:var(--ink2);stroke-width:1.6}.diagram .dash{stroke-dasharray:5 4}.diagram .ah{fill:var(--ink2)}
code{background:var(--code);padding:1px 5px;border-radius:4px;font-size:.88em}
pre{background:var(--code);padding:14px 16px;border-radius:8px;overflow:auto;font-size:13px;line-height:1.6}
.tag{display:inline-block;font-size:12px;padding:1px 8px;border-radius:10px;border:1px solid var(--line);color:var(--ink2);white-space:nowrap}
.tag.ok{border-color:var(--s3);color:var(--s3)}
ul,ol{padding-left:22px}li{margin:4px 0}
.note{color:var(--ink2);font-size:13px}
@media(max-width:720px){.kpis{grid-template-columns:1fr 1fr}.g2{grid-template-columns:1fr}}
"""


def table(head, rows, num=()):
    th = "".join(f'<th class="{"num" if i in num else ""}">{h}</th>' for i, h in enumerate(head))
    trs = "".join("<tr>" + "".join(f'<td class="{"num" if i in num else ""}">{c}</td>' for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f"<table><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table>"


# ================================================================= sections
TOC = [
    ("intro", "引言", []), ("overview", "系统总览", []), ("io", "输入、输出与节拍", []),
    ("vfm", "视觉基础模型", []),
    ("perception", "感知模块", [("p-fish", "找鱼"), ("p-aim", "瞄准圈与跟鱼"), ("p-patrol", "巡岛与俯仰"), ("p-rod", "咬钩与竿状态"),
                               ("p-line", "红线连点"), ("p-count", "计数与体力"), ("p-dialog", "对话框"), ("p-reel", "拉鱼策略")]),
    ("control", "控制", []), ("data", "数据与标签", []), ("results", "实验结果", []), ("ablation", "关键改动对照", []),
    ("perf", "实时性能", []), ("failures", "失败案例分析", []), ("guide", "迁移到新游戏：方法指南", []), ("newplay", "开发新玩法：学习流程", []), ("limits", "局限与讨论", []), ("repro", "代码、致谢与许可证", []),
    ("appendix", "附录", []),
]


def h2(key):
    i = [k for k, _, _ in TOC].index(key)
    return f'<!--SEC:{key}-->'


def sub(key):
    for i, (_, _, subs) in enumerate(TOC):
        for j, (k, t) in enumerate(subs):
            if k == key:
                return f'<h3 id="{k}">{i+1}.{j+1}　{t}</h3>'


aside = '<div class="t">目录</div>' + "".join(
    f'<a href="#{k}">{i+1}. {t}</a>' + "".join(f'<a class="sub" href="#{sk}">{i+1}.{j+1} {st}</a>' for j, (sk, st) in enumerate(subs))
    for i, (k, t, subs) in enumerate(TOC))

runs_tbl = table(["运行", "有效时长", "抛竿", "钓上", "钓上率", "每 10 分钟", "备注"],
                 [(E(l), f"{a:.0f} min", k, c, f"{c/k:.0%}", f"<b>{p}</b>", E(n)) for _, l, a, k, c, p, n in RUNS], num=(1, 2, 3, 4, 5))
model_tbl = table(["模型", "输入 / 结构", "输出", "训练数据与标签", "作用"], [[f"<b>{E(m[0])}</b>"] + [E(x) for x in m[1:]] for m in MODELS])
abl_tbl = table(["改动", "对比", "指标", "之前", "之后", "结论"],
                [(E(a), E(b), E(c), E(d), E(e), f'<span class="tag {"ok" if f=="已上线" else ""}">{f}</span>') for a, b, c, d, e, f in ABLATIONS])
param_tbl = table(["参数", "取值", "说明"], [tuple(E(x) for x in r) for r in PARAMS])
patrol_tbl = table(["版本", "改动", "海角卡住", "直线海岸", "内陆回海", "普通海岸"], [tuple(E(x) for x in r) for r in PATROL], num=(2, 3, 4, 5))
rec = D["rec"]
rec_tbl = table(["类别", "来源", "数量", "时长", "用途"], [
    ("<b>训练用：人类示范</b>", "人手钓鱼（fishing）", f'{rec["fishing"][0]} 段', f'{rec["fishing"][1]*60:.0f} min', "咬钩、红线、竿状态、拉鱼策略等头的主要训练数据；统计瞄准增益与射程"),
    ("", "沿岸行走（coast）", f'{rec["coast"][0]} 段', f'{rec["coast"][1]*60:.0f} min', "巡岛头的起步数据"),
    ("", "纠正示范", "约 34 段", "每段 10–30 s", "巡岛约 28 段（码头 11、内陆 7、正对大海 4、直海滩 3、转身 3）+ 俯仰 6 段；Agent 出错后由人从出错处示范"),
    ("<b>调试用：Agent 实跑</b>", "Agent 自动钓鱼同步录像（autobase）", f'约 {rec["autobase"][0]-34} 段', f'约 {rec["autobase"][1]:.0f} h', "找失败、定位问题（F10 标记）、做离线考卷；少量片段被挑出来做找鱼伪标签、难负例和钓上弹窗候选"),
    ("", "早期自动录制测试（auto）", f'{rec["auto"][0]} 段', f'{rec["auto"][1]*60:.0f} min', "录制器与流程测试"),
], num=())
infer = hbars([("V-JEPA 2 双流编码", 140.3, "warn", "只在拉鱼阶段运行"), ("DINOv2 巡岛 224×168", 15.6, "hl", ""), ("DINOv2 高清 896×504", 15.0, "hl", ""),
               ("显卡预处理（含上传）", 14.0, "", "CPU 版约 36 ms"), ("DINOv2 448×336", 13.3, "hl", ""), ("拉鱼策略", 2.7, "", ""), ("红线头", 1.2, "", ""),
               ("找鱼 / 竿状态 / 咬钩头", 1.0, "", "各约 1 ms")], 160, " ms", ticks=(0, 50, 100, 150), left=210, aria="单次推理耗时")
bp = D["bite_pct"]

BODY = f"""
<header>
<div class="meta">技术报告 · v1.1 · 2026-12-21</div>
<h1>基于视觉基础模型的纯视觉游戏 Agent：《星布谷地》自动钓鱼</h1>
<div class="meta">VFM Game Agent · Pixel-to-Action Game Control with Frozen Vision Foundation Models<br>运行环境 Windows 11 · RTX 3090 24 GB</div>
</header>

<div class="abstract"><b>摘要</b>　我们实现了一个只看屏幕画面、只通过键盘鼠标操作的游戏 Agent，在《星布谷地》中自动绕岛巡游、发现鱼、走到岸边、拖动瞄准圈抛竿、起竿并拉鱼。感知由两个冻结的视觉基础模型（Vision Foundation Model，自监督预训练）提供：DINOv2-small 负责空间定位，V-JEPA 2 ViT-L 负责时序理解；其上挂 14 个轻量任务头。训练依赖的人类示范不到 1 小时（第一版可跑的 Agent 只用了约 20 分钟），标签绝大多数由程序从人类操作中自动反推；另有约 14 小时 Agent 自己实跑的录像，用于调试和考卷。控制是一个 5 Hz 的显式状态机。当前版本在 32 分钟实跑中抛竿 67 次、钓上 64 条（96%），每 10 分钟 19.8 条；此前版本完成过 4.4 小时连续运行（404 条）。报告详细介绍每个模块的输入、标签、训练与考卷结果，如实记录失败的尝试，并在第 12、13 节给出把这套方法迁移到其他游戏、开发其他玩法的完整指南与学习流程。</div>

<div class="kpis">
<div class="kpi"><div class="v">19.8</div><div class="k">条 / 10 分钟（当前版本）</div></div>
<div class="kpi"><div class="v">96%</div><div class="k">钓上率（67 竿 64 条）</div></div>
<div class="kpi"><div class="v">4.4 h</div><div class="k">最长连续运行（404 条）</div></div>
<div class="kpi"><div class="v">200 ms</div><div class="k">步间隔中位数（5 Hz）</div></div>
</div>

{h2("intro")}
<h3>背景</h3>
<p>让程序像人一样玩游戏，常见做法有三类：读取游戏内存或接口（不通用，也违背「像人一样」）；用多模态大模型看截图做决定（每次推理 1 秒以上，跟不上实时操作，也给不出像素级坐标）；从零训练卷积网络（需要大量人工标注，换天气、换光照容易失效）。本项目探索第四条路：<b>用冻结的视觉基础模型当「眼睛」，只训练很小的任务头</b>，在只有不到 1 小时人类示范的条件下做到实时、稳定的闭环控制。</p>
<h3>目标与约束</h3>
<ul>
<li><b>只看画面</b>：输入只有游戏窗口截屏，不读内存、不读游戏文件、不调用任何接口。</li>
<li><b>只用键鼠</b>：输出只有 Windows SendInput 发出的按键与鼠标相对位移，和真人设备一样。</li>
<li><b>人类节奏</b>：固定 5 Hz 决策，不做超人速度的操作。</li>
<li><b>无人值守</b>：能连续运行数小时，自己处理弹窗、卡住、体力不足等情况。</li>
</ul>
<h3>主要工作</h3>
<ol>
<li>一套完整的纯视觉钓鱼 Agent：巡岛、找鱼、贴岸、瞄准、起竿、拉鱼、计数、异常处理。</li>
<li>一套低成本的数据方法：从人类键鼠操作自动反推标签、前瞻标签、伪标签自训练、合成数据、纠正示范。</li>
<li>一套可复现的评估流程：离线考卷 + 实跑对照，所有改动有数据、有回退。</li>
<li>一份迁移指南：流程、选型、数据量与经验清单，用于训练其他游戏的 Agent（第 12 节）。</li>
<li>一套开发新玩法的学习流程：五个阶段、拆解工作表、录制计划、数据飞轮与过关标准（第 13 节）。</li>
</ol>

{h2("overview")}
{fig(ARCH, "系统架构。蓝色为冻结的视觉基础模型，绿色为训练的任务头，橙色为控制层；虚线表示键鼠操作改变游戏画面，形成闭环。", 1)}
<p>每一步（200 ms）的流程：截屏 → 整帧上传显卡并一次完成 5 种裁剪缩放 → DINOv2 计算一次特征格，所有空间类任务头共享 → 拉鱼阶段额外运行 V-JEPA 2，看最近 16 帧 → 状态机根据当前状态读取需要的任务头输出，合成按键和鼠标位移 → SendInput 发出。</p>
<h3>一次完整的钓鱼循环</h3>
{fig(episode_chart(), "当前版本实跑中一次完整循环（约 27 秒）的模型输出。顶部色带是状态机所处的状态。发现鱼后贴岸对准，鱼影置信度升到 0.7–0.8；松手抛竿后进入等咬钩，咬钩概率约在第 19 秒跳到 0.76 触发起竿；拉鱼中红线概率升到 0.98，红色竖条处执行连点；随后钓上，回到巡岛。数据：logs/autofish_20261221_015933.jsonl，340.6–367.5 s。", 2)}
<div class="g2">
<figure>{pic("patrol", "巡岛")}<figcaption>(a) 巡岛：找鱼头在远处水面发现鱼影（橙圈，0.79）。</figcaption></figure>
<figure>{pic("aim", "瞄准")}<figcaption>(b) 抛竿瞄准：绿圈为检测到的瞄准圈，箭头为闭环拖动方向，橙圈为跟踪中的鱼。</figcaption></figure>
<figure>{pic("line", "红线")}<figcaption>(c) 拉鱼：鱼线变红，红线头触发连点。</figcaption></figure>
<figure>{pic("dialog", "对话框")}<figcaption>(d) 中断：钓到稀有个体弹出对话框，对话框头识别后单击关闭。</figcaption></figure>
</div>
<p class="note"><b>图 {fn()}</b>　当前版本实跑录像截图（2026-12-21），叠加了日志中的模型输出。</p>

{h2("io")}
<h3>截屏</h3>
<p>使用 DXGI Desktop Duplication 截取游戏窗口客户区（2560×1600）。游戏需为窗口化或无边框窗口；独占全屏无法截取。录制器与 Agent 共用同一套窗口定位代码（<code>recorder/window.py</code>），并开启 DPI 感知，保证截屏坐标与鼠标坐标一致。</p>
<h3>显卡预处理</h3>
<p>整帧每步只上传一次显卡，在显卡上完成 5 种裁剪缩放：256×256 全局、256×256 中央裁剪（V-JEPA 2 两路输入）、896×504 高清（高分辨率任务头）、448×336（旧找鱼头与瞄准圈）、224×168（巡岛、俯仰、对话框），以及红线头的细线颜色通道。实现严格复刻 OpenCV 的 INTER_AREA：权重直接从 OpenCV 读出，按相同顺序累加、相同舍入，40 帧 × 6 种缩放逐像素比对 0 差异。预处理从 CPU 约 36 ms 降到显卡约 14 ms，也消除了每步大块数据在内存与显存间的来回拷贝。</p>
<figure><img src="{img('input_crops')}" alt="各模型的输入区域" loading="lazy"><figcaption><b>图 {fn()}</b>　同一帧画面上各模型看的区域。① 蓝框 0–86% 高度 → 896×504，供高分辨率找鱼、咬钩、竿状态、红线、计数、体力头；② 橙框 → 448×336，供旧找鱼头与瞄准圈；③ 绿框 → V-JEPA 2 的中央裁剪（另有一路全图），各 256×256、16 帧；灰色遮罩是巡岛 / 俯仰头（全图 224×168）遮掉的界面区域。底部任务栏与右下角 UID 不进入任何模型。</figcaption></figure>
<h3>输出与节拍</h3>
<ul>
<li>按键与鼠标通过 SendInput 发送扫描码和相对位移，游戏无法区分它与真实设备。</li>
<li>主循环按 5 Hz 固定节拍运行：推理快于 200 ms 时等待到下一拍，慢于节拍时立即开始下一步。</li>
<li>鼠标移动由独立线程平滑分摊到节拍内，避免瞬移；连点由独立线程执行，与主循环解耦。</li>
<li>游戏失去焦点或按 F8 暂停时，立即松开所有按键和鼠标，并重置状态机。</li>
</ul>

{h2("vfm")}
<div class="callout tribute"><b>🙏 致敬：</b>本项目的全部视觉能力都来自 Meta AI / FAIR 开源的两个自监督视觉基础模型——<b><a href="https://github.com/facebookresearch/dinov2">DINOv2</a></b>（Oquab et al., 2023, <a href="https://arxiv.org/abs/2304.07193">arXiv:2304.07193</a>）与 <b><a href="https://github.com/facebookresearch/vjepa2">V-JEPA 2</a></b>（Assran et al., 2025, <a href="https://arxiv.org/abs/2506.09985">arXiv:2506.09985</a>）。我们没有修改或微调它们的任何参数，只是在其特征上接了几个小网络。感谢作者团队开源模型、代码与论文。</div>
<p>两个编码器只负责「看」，权重全程冻结、从不训练。它们都由 Meta 用自监督方法在海量图片或视频上预训练，不需要人工标注。</p>
{table(["", "DINOv2-small", "V-JEPA 2 ViT-L"], [
    ("类型", "图像 ViT（ViT-S/14）", "视频 ViT（ViT-L，16 帧）"),
    ("参数量", "约 2200 万", "约 3 亿"),
    ("自监督目标", "自蒸馏：同一张图不同裁剪的特征保持一致", "JEPA：由可见部分预测被遮挡部分的特征"),
    ("擅长", "定位：画面里什么东西在哪", "时序：动作、变化、事件"),
    ("本项目输入", "896×504 / 448×336 / 224×168 单帧", "256px 全图 + 中央裁剪两路，各 16 帧"),
    ("输出", "每个 14×14 像素块一个 384 维特征", "时空特征"),
    ("用于", "11 个空间任务头", "3 个时序任务头（拉鱼阶段）"),
    ("单次耗时", "13–16 ms", "约 140 ms"),
])}
<h3>为什么冻结、为什么只训练小头</h3>
<ul>
<li><b>数据少</b>：人类示范不到 1 小时，画面大部分是同一片海。训练整个编码器容易过拟合，丢掉预训练带来的通用视觉能力（例如对光照、天气的鲁棒性）。</li>
<li><b>共享计算</b>：冻结后同一帧的特征可以被所有任务头共用，每步只算一次 DINOv2。</li>
<li><b>迭代快</b>：特征可以离线提取并缓存，一个任务头训练只需几分钟到几十分钟，改标签、改结构、重新训练的成本很低。</li>
</ul>
<h3>与其他路线的比较</h3>
{table(["路线", "优点", "在本任务中的问题"], [
    ("多模态大模型看截图", "通用、可用自然语言描述任务", "每次推理 1 秒以上，跟不上 200 ms 一次的决策；远处十几个像素的鱼影给不出准确坐标"),
    ("从零训练 CNN", "推理快", "需要大量人工标注；换天气、换光照容易失效"),
    ("<b>冻结视觉基础模型 + 小头（本项目）</b>", "通用视觉能力来自预训练，小头只学「这个游戏里什么特征代表什么」", "需要显卡；决策仍依赖手写状态机"),
])}

<h3>模型「眼里」的画面</h3>
<p>把 DINOv2 对每个 14×14 像素块输出的 384 维特征做主成分分析，取前 3 个主成分当作 RGB 上色（四张图共用同一组主成分），就能看到编码器怎样「理解」画面：海面、陆地、角色、界面各自形成稳定的颜色，而且在白天、黄昏、夜里、雪夜之间基本不变——光照差异在特征里被大幅抹平了。任务头只需在这样的特征上学「哪种特征是鱼」，右列就是找鱼头在同一帧上的输出。</p>
{vfm_grid()}
<p class="note"><b>图 {fn()}</b>　四种天气下的原画面、DINOv2 特征的主成分着色、找鱼头（v5）输出热力图。白圈为最高峰及置信度。画面取自找鱼考卷。</p>

{h2("perception")}
<p>14 个任务头的总览如下，之后逐个介绍关键模块。所有头都是 1–3 层卷积或 MLP，参数量几十 KB 到几 MB，单次推理约 1 ms。</p>
{model_tbl}

{sub("p-fish")}
<p><b>任务</b>：在整个画面中找出水里的鱼影，输出位置和置信度。远处的小鱼只有十几个像素，和波浪、海胆、浮漂、界面元素容易混淆；白天、黄昏、夜晚、雪夜的海面颜色和对比度差异很大。</p>
<p><b>结构</b>：DINOv2 在 896×504 输入上得到 64×36 的特征格，两层 3×3 卷积 + BatchNorm + GELU 输出每格的鱼影 logit，取最高峰为检测结果。</p>
<p><b>标签：伪标签 + 自训练</b>，没有逐帧人工画框：</p>
<ol>
<li>用早期的低分辨率找鱼头在录像上逐帧检测，把相邻帧中位置相近的检测连成轨迹。持续足够长、最高置信度足够高的轨迹视为真鱼，整条轨迹的每一帧都作为正例（包括中间置信度很低、被角色挡住的帧）。</li>
<li>用训练出的高分辨率头再跑一遍录像，它对角色身边和夜色中的鱼看得更清楚，把两路轨迹合并，得到更完整的标签，再训练下一版。</li>
<li>v5：对「最高置信度没到 0.8」的 149 条弱轨迹逐条看缩略图核对：107 条是真鱼，整条作为正例（新增 411 个鱼点）；22 条是海胆、螃蟹、界面、浮漂或空水，作为难负例（75 帧）。</li>
<li>训练时加入光照、色相、天气增强，并用 focal loss 处理正负样本极不平衡。</li>
</ol>
<div class="g2">
<figure>{pic("wx_day", "白天")}<figcaption>(a) 白天</figcaption></figure>
<figure>{pic("wx_dusk", "黄昏")}<figcaption>(b) 黄昏</figcaption></figure>
<figure>{pic("fish_v2", "雪夜 v2")}<figcaption>(c) 雪夜，v2：白圈处一条鱼，置信度只有 0.28，不够确认。</figcaption></figure>
<figure>{pic("fish_v4", "雪夜 v4")}<figcaption>(d) 雪夜，v4：同一条鱼 0.66，直接锁定。</figcaption></figure>
</div>
<p class="note"><b>图 {fn()}</b>　同一片海在不同天气下差异很大；雪夜鱼影与深蓝海水对比度最低，是最难的情况。</p>
<h4>训练样本长什么样</h4>
<p>下图是 v5 训练集里的真实样本（896×504 输入）。橙色是训练目标热力图：每个伪标签鱼点画一个高斯峰；白圈是「忽略区域」——轨迹太弱、无法确认的检测，这些格子不计损失，既不当鱼也不当背景。</p>
<div class="g2">
<figure>{pic("train_fish_0", "三条鱼")}<figcaption>(a) 同一帧三条鱼都被轨迹确认为正例，旁边一个弱检测设为忽略。</figcaption></figure>
<figure>{pic("train_fish_1", "夜色")}<figcaption>(b) 光线较暗的海面、瞄准中：两条鱼为正例，旁边一个不确定的光点设为忽略。</figcaption></figure>
<figure>{pic("train_fish_2", "角色身边的鱼")}<figcaption>(c) 紧贴角色、被提示条压着的鱼，靠第二轮高分辨率头补进标签。</figcaption></figure>
<figure>{pic("train_fish_3", "难负例")}<figcaption>(d) 难负例：正被拉出水的鱼和浮漂。人工核对后标为「不是水中鱼影」，目标全为 0。</figcaption></figure>
</div>
<p class="note"><b>图 {fn()}</b>　找鱼头的训练样本与目标热力图。训练集共 {D["counts"]["fish"][0]+D["counts"]["fish"][1]+75} 帧：有鱼 {D["counts"]["fish"][0]} 帧（{D["counts"]["fish"][3]} 个鱼点）、无鱼 {D["counts"]["fish"][1]} 帧、难负例 75 帧，全部没有逐帧人工画框。</p>
{fig(pic("train_aug", "光照增强"), "光照增强：左上为原图，其余为训练时随机生成的变体（曝光、对比度、伽马、色调、饱和度、模拟雪花噪点）。同一帧每轮都换一种光照，让模型在没录到的天气里也认得鱼。增强在显卡上进行，之后再送进冻结的 DINOv2。", 0)}
{fig(fish_exam(), "找鱼考卷：4 类天气共 48 条鱼的人工考卷，阈值 0.45 下的命中数，三个版本均无误报。v1 → v2 改为两路轨迹合并的标签，补上角色身边的鱼；v2 → v4 加入雪夜手动钓鱼录像并加光照/天气增强。雪夜考卷与训练录像同一晚录制，雪夜成绩偏乐观。", 5)}

{sub("p-aim")}
<p><b>任务</b>：按住左键后画面出现白色瞄准圈，Agent 要把圈拖到鱼身上再松手。鱼在游动，圈和鱼都要逐帧定位，形成闭环。</p>
<ul>
<li><b>瞄准圈头</b>：DINOv2 448×336 特征格上的热力图，训练数据为瞄准圈标注帧和 366 张负样本。</li>
<li><b>闭环拖动</b>：每步计算鱼与圈的偏差，按比例换算成鼠标位移（水平增益 2400、垂直 2300，单步上限 650 / 500 像素），圈与鱼距离 ≤ 0.05 且连续 2 步时松手。</li>
<li><b>跟鱼</b>：在上一次目标位置 0.30 范围内找鱼，用 85% 新位置 + 15% 旧位置平滑；附近找不到时全图重新找。</li>
</ul>
<div class="callout"><b>改进：跟鱼换成高分辨率找鱼头。</b>原来瞄准阶段一直用低分辨率旧找鱼头跟鱼，小鱼一动就跟丢，圈停在鱼原来的位置。用 2.5 小时录像中 489 帧瞄准画面离线对比：旧头在目标附近找到鱼的比例 41%，高分辨率头 95%。为防止它在瞄准圈上闪一帧误报导致空抛，要求连续 2 帧在 0.08 范围内看到才算数。</div>
{fig(aim_charts(), f"瞄准闭环的实测数据（当前版本 32 分钟实跑中 {len(D['aim_casts'])} 次瞄准）。左：按下左键后圈到鱼的距离（纵轴，画面宽度比例），蓝线为示例这一竿，约 1.2 秒内从 0.29 收敛到 0.01，跌破 0.05 并保持 2 步即松手。右：同一竿在屏幕上的轨迹，绿圈为瞄准圈每一步的位置，橙点为跟踪到的鱼，细线连接同一时刻的两者。", 0)}
{fig(pic("cast_zoom", "瞄准阶段跟鱼对比"), "旧找鱼头看不到、高分辨率头看得到的情况（局部放大）。绿圈 = 瞄准圈，红圈 = 高分辨率头的检测，黄点 = 当时跟踪的目标。高分辨率头盯住的是浮漂旁边的小鱼影；瞄准圈离鱼很远时，它在圈上误报 ≥ 0.4 的比例只有 2%。", 6)}

{sub("p-patrol")}
<p><b>任务</b>：沿海岸逆时针绕岛，视野里要能看到前方地形和海面；遇到码头、悬崖、海角要能绕开，走偏到内陆要能转回来。</p>
<p><b>结构</b>：DINOv2 224×168（顶部 9%、底部 12% 的界面区域置零），一个小网络输出水平转向 dx 和前进概率；俯仰头结构相同，只输出垂直视角 dy。</p>
<p><b>数据</b>：人类沿岸行走的录像，鼠标位移即标签。针对实跑中出错的地方补录纠正示范：绕码头 3 段、从码头上下来 3 段、悬崖与海角转身、方向跑偏后转身、调整俯仰角。</p>
<p><b>前瞻标签</b>：人类转弯前常先按住前进键走一小段，这些「已在走、尚未转」的帧如果用当前鼠标作标签，模型会学成「这里不用转」。改为用未来 1.6 秒（8 步）鼠标位移的均值作标签，表达「接下来该往哪转」。</p>
{patrol_tbl}
<p class="note">表中数值为各考卷片段上的平均水平转向（像素/步，负 = 左转）。沿海岸逆时针时，海角、直线海岸、普通海岸应左转；走到内陆时应右转回海（正值）。v12 另在实跑走向内陆的那一刻把错误右转从 +64 降到 +4，留出段符号一致率从 0.88 升到 1.00。</p>
<p><b>俯仰独立成头</b>：最初让巡岛头兼管俯仰，结果内陆回海能力下降（+30 → +5）。拆成独立的 pitch_head 后两者互不干扰：视角过平时应往下压，旧方法 +18，新头 +66；过陡时应抬起，旧 −8，新 −42；角度正常时两者都接近 0。</p>

{sub("p-rod")}
<p><b>咬钩头</b>：高分辨率 DINOv2 特征上的二分类，正例取人类起竿前 3 步。它看的是咬钩提示（黄色音符、按钮变黄），不会被鱼轻碰浮漂骗。</p>
<p><b>竿状态头</b>：4 分类（收回 / 瞄准 / 等待 / 拉鱼），标签由人类按键节奏自动生成（按住左键 = 瞄准，松开后无操作 = 等待，起竿后 = 拉鱼）。它决定该继续等、该拉，还是竿已收回、应回到巡岛。</p>
<div class="g2">
<figure>{pic("night_wait", "夜间等咬钩")}<figcaption>夜里浮漂在水里，旧的 V-JEPA 竿状态常判成「已收回」，3 秒就放弃，真咬钩时没人起竿。</figcaption></figure>
<div>{table(["夜间 36 步「等待」", "旧", "新 rod_head"], [("判对「等待」", "29", "<b>35</b>"), ("误判「已收回」", "2", "0"), ("误判「拉鱼」", "4", "1")], num=(1, 2))}
<p class="note">白天 4 局不变差：浮漂在水里却判收回 49 / 1179 步（旧 61），拉鱼漏判 54 / 603 步（旧 56）。</p></div>
</div>

{sub("p-line")}
<p><b>任务</b>：拉鱼时鱼线变红表示快断，必须连点；白线、黄线时长按收线。标签来自人类拉鱼时是否在连点。</p>
<p><b>问题与根因</b>：雪天一局里远处一像素宽的细红线只让模型给出 0.40 左右，晚了两步才连点，鱼跑了。只加雪天数据重训没有用。分析后发现，DINOv2 预训练时专门学过忽略颜色变化（颜色增强），对「细线是红是白」天然不敏感。</p>
<p><b>解决</b>：给红线头加一路细线颜色输入：只保留细长结构的颜色（头发这类大块粉色被滤掉），作为 2 个额外通道与 DINOv2 特征拼接。</p>
<div class="g2">
<figure>{pic("line_raw_208", "原画面")}<figcaption>(a) 原画面：红线很细，又和深蓝海水挨着。</figcaption></figure>
<figure>{pic("line_cue_208", "颜色通道")}<figcaption>(b) 颜色通道：只留细线，大块粉色被滤掉。</figcaption></figure>
</div>
<p>失败那一段红线出现后 4 步的连点概率：旧模型 0.41 / 0.40 / 0.44 / 0.41，颜色版 0.81 / 0.77 / 0.82 / 0.84（≥ 0.5 开始连点）。验证段 81 步红线中两版都认出 77 步；颜色版在红线出现当步就连点的比例为 13 次中 12 次。之后的 col13 又加入了大鱼把视角拉成水平时的红线样本。</p>

{sub("p-count")}
<p><b>钓上计数</b>：钓上时画面左侧必然弹出「图标 + 鱼名」，图标底色随稀有度变化。从三局实跑录像中按「白字像素持续 4–6 步」取候选，逐个看缩略图核对（人物白衬衫、鱼线造成的误报持续时间不同，被排除并作为难负例），得到 70 个弹窗样本训练二分类头。计数只认弹窗，不再依赖 V-JEPA 的钓上判定。</p>
<p><b>没体力</b>：体力不足时使用工具会弹出提示条。提示条位置固定，自动标注后训练二分类头，看到就按 Z 吃食物。</p>

{sub("p-dialog")}
<p><b>任务</b>：钓到新鱼种、稀有个体时会弹出米色对话框，必须单击才能继续。一次夜间运行在前 2.5 小时钓上 235 条后，被新鱼对话框挡住 5.5 小时。仅靠画面差分无法判断：真正卡在悬崖时画面差分也很小。</p>
<p><b>合成数据</b>：真实对话框很少见，等不来足够的样本。从一张截图中按米色像素分割出对话框，随机缩放（0.85–1.15）、水平偏移（±6%）、垂直位置（70%–78%）、亮度（0.85–1.1）后贴到 2913 张真实游戏画面上作为正例，原画面作为负例。</p>
{fig(pic("dialog_synth", "合成的对话框训练样本"), "合成的对话框训练样本：同一个对话框以不同大小、位置、亮度贴到不同场景上。", 7)}
<p><b>结果</b>：真实对话框帧 0.97–1.00，没有对话框的帧 ≤ 0.06；3598 帧无对话框画面中误报 0（最大 0.03）。之后实跑中出现的另一种对话框（稀有个体，框更宽、文字不同）也全程识别为 1.00，说明模型学到的是对话框本身，而不是那一张截图。</p>

{sub("p-reel")}
<p>拉鱼阶段运行 V-JEPA 2，看最近 16 帧的全图和中央裁剪两路视频。拉鱼策略用行为克隆模仿人类钓鱼录像中的按键（长按 / 松开），再与红线头的连点判断合成最终动作。V-JEPA 2 擅长时序，正好用来判断鱼线张力和鱼的挣扎节奏；它只在拉鱼时运行，不占用其他阶段的节拍。</p>

{h2("control")}
{fig(FSM, "控制状态机。实线为正常流程，虚线为放弃路径；底部为可在任意状态触发的中断。", 8)}
<h3>各状态</h3>
<ul>
<li><b>巡岛</b>：巡岛头输出转向与前进，俯仰头保持视角。每步检查找鱼头的最高峰，超过阈值且在短时间窗口内稳定出现才确认为鱼，避免一帧误报。刚钓完或刚放弃的位置附近有冷却，不会反复锁定同一处。</li>
<li><b>贴岸对准</b>：朝目标鱼转向并前进到水边。鱼进入抛竿射程（y ≥ 0.31）、水平误差足够小、且已到水边或走够步数后，进入瞄准。鱼稍远时沿岸横移最多 4 秒找更近的位置，仍够不着则放弃。</li>
<li><b>抛竿瞄准</b>：按住左键出瞄准圈，闭环拖动；瞄准圈迟迟不出现说明离岸太远，往前贴近重试；超时且未压中鱼则收竿。</li>
<li><b>等咬钩 / 拉鱼</b>：咬钩头触发起竿；拉鱼时由拉鱼策略、红线头、竿状态头共同决定按键；钓上由鱼名弹窗计数；11 秒无咬钩自动收竿；钓完后先左转回到与海岸平行的方向，并把被拉高的视角压回海平线。</li>
</ul>
<h3>中断与安全</h3>
<ul>
<li><b>对话框</b>：每 3 步检测一次，连续 2 次命中则停止所有按键，把光标移到窗口内对话框位置再单击，然后重置卡住计数。</li>
<li><b>没体力</b>：按 Z 吃食物，冷却 25 步。</li>
<li><b>卡住</b>：画面差分 &lt; 9.5 或 DINO 特征相似度 ≥ 0.80 连续 10 步，判断为卡住，执行后退 + 转向脱困。</li>
<li><b>失焦 / 暂停</b>：游戏不在前台或按 F8 时立即松开所有按键并重置状态。</li>
</ul>
<h3>关键参数</h3>
{param_tbl}

{h2("data")}
<h3>录像格式</h3>
<p>录制器每段输出 4 个文件：<code>video.mp4</code>（2560×1600，30 fps，NVENC 硬件编码）、<code>frames.csv</code>（每帧的真实时间戳、窗口是否在前台、光标位置）、<code>input.jsonl</code>（每个键鼠事件，Raw Input 采集，纳秒时间戳）、<code>meta.json</code>（窗口、分辨率、编码等）。Raw Input 也能收到 SendInput 注入的事件，所以 Agent 运行时同步录制，就能得到「Agent 示范」。F10 可在录制中打标记，用于事后定位问题。</p>
<h3>数据规模</h3>
{rec_tbl}
<p class="note"><b>训练真正依赖的人类示范不到 1 小时</b>（人手钓鱼 28 分钟、沿岸行走约 2 分钟、纠正示范约 34 段）。<b>第一版能跑起来的 Agent 只用了约 20 分钟人类录像</b>。其余约 14 小时是 Agent 自己实跑时同步录下的，主要用来调试：找失败、定位问题、做考卷。训练时按 5 Hz 对齐，编码器特征离线提取后缓存。</p>
<h3>标签方法</h3>
{fig(LABELS, "标签生成流程。绝大多数标签由程序自动生成，人只核对可疑样本；实跑录像回流为新的训练数据。", 9)}
{table(["方法", "做法", "用于"], [
    ("从操作反推", "人类起竿前 3 步 = 咬钩；拉鱼时是否连点 = 红线；按键节奏 = 竿状态；鼠标位移 = 转向", "咬钩、红线、竿状态、巡岛、俯仰、拉鱼策略"),
    ("前瞻标签", "转向标签取未来 1.6 秒鼠标位移均值，去掉示范前导帧的偏差", "巡岛"),
    ("伪标签 + 自训练", "旧模型的高置信轨迹作标签，新模型再扩充；弱轨迹人工核对", "找鱼"),
    ("合成数据", "截取的对话框随机贴到真实画面上", "对话框"),
    ("候选 + 人工核对", "规则找候选（如白字像素持续 4–6 步），逐个看缩略图确认", "钓上计数、找鱼难负例"),
    ("纠正示范", "Agent 实跑出错处，由人类录一段正确操作补进训练集（DAgger 思路）", "巡岛（码头、悬崖、内陆）"),
])}
<h3>训练数据可视化</h3>
<p>下面用真实数据展示两种最常用的自动标签，以及各任务头训练样本的构成。</p>
{fig(oplabel_chart(), "从人类操作自动生成标签（人类钓鱼录像 20261216_225724 的前 60 秒）。上面三行是录到的键鼠操作，下面两行是程序据此生成的标签：第一次按住左键 = 瞄准，松开后无操作 = 等待；再次按下时，若按得久或有连点 = 拉鱼，否则是收竿；中途走动则这一段标成「忽略」。拉鱼前 3 步记为咬钩正例，其余等待步为负例。", 0)}
{fig(patrol_la_chart(), "巡岛前瞻标签（人类沿岸示范 coast/20261217_175820 的一段）。灰色柱为每一步的鼠标位移，抖动很大，且人在转弯前常先直走；蓝线为未来 1.6 秒的平均位移，提前给出「接下来该往哪转」，也更平滑。", 0)}
{fig(counts_chart(), f"各任务头的训练样本构成（悬停可看具体数字）。正例普遍很少：咬钩 {D['counts']['bite'][0]} 步对 {D['counts']['bite'][1]} 步、钓上弹窗 {D['counts']['catch'][0]} 对 {D['counts']['catch'][1]}，因此训练时对负例降采样、用 focal loss；对话框正例全部是合成的。竿状态：收回 {D['counts']['rod'][0]}、瞄准 {D['counts']['rod'][1]}、等待 {D['counts']['rod'][2]}、拉鱼 {D['counts']['rod'][3]} 步。", 0)}
<h3>评估方法</h3>
<ul>
<li><b>离线考卷</b>：针对每类问题从录像中截取固定片段，如找鱼的 4 类天气 48 条鱼、巡岛的海角 / 直线海岸 / 内陆 / 普通海岸、俯仰的过平 / 过陡、红线的失败段。每次改动先过考卷。</li>
<li><b>留出段</b>：训练时留出整段录像，检查符号一致率等指标，避免同段帧泄漏。</li>
<li><b>实跑对照</b>：考卷通过后实跑，日志与录像按鼠标按下事件对齐，逐竿核对。主要指标为每 10 分钟钓上条数（不含暂停）和钓上率。</li>
<li><b>回退原则</b>：实跑变差就回退。所有改动都保留备份，并记录在 <code>docs/HANDOFF.md</code>。</li>
</ul>

{h2("results")}
<h3>实跑标注视频</h3>
<p>下面是 12-17 晚一局雪天实跑的完整录像（3 分 44 秒，无人操作）：连续抛竿 9 次、钓上 6 条、全程没卡住。录像和程序日志逐步对齐后渲染：画面上标出找到的鱼和置信度、白色瞄准圈、鼠标拖动方向；下方面板是当前模式、按键和各模型的输出，最底下是整局的找鱼置信度、咬钩概率、红线概率曲线。这是较早的版本（每 10 分钟约 16 条），之后又补了巡岛、跟鱼、计数和对话框等改进，当前版本的成绩见下表。</p>
{fig(video_block(), "12-17 雪天实跑标注视频（原速，15 fps）。", 0)}
<h3>各局成绩</h3>
{runs_tbl}
{fig(bar_chart(), "各局每 10 分钟钓上条数。蓝色为当前版本，浅灰为已回退的实验。只计有效运行时间（不含暂停和被挡住的时段）。", 10)}
{fig(share_chart(), "各模式时间占比。真正产出鱼的是「等咬钩 / 拉鱼」：当前版本把它提高到 45%；「原地等鱼」实验把时间耗在贴岸对准上（59%）。", 11)}
{fig(histogram(D["bite_hist"], 0, 0.5, "从松手抛竿到咬钩的时间（秒）", "咬钩时间分布", ref=11, reflab="11 s 无咬钩超时", unit=" s"),
     f"从松手抛竿到咬钩的时间分布（4 局共 {D['bite_n']} 次咬钩）。中位数 {bp[0]} 秒，90% 在 {bp[1]} 秒内，99% 在 {bp[2]} 秒内，因此 11 秒无咬钩即收竿几乎不会错过真咬钩。", 12)}
<h3>结果解读</h3>
<ul>
<li><b>效率</b>：当前版本每 10 分钟 19.8 条，是 12-20 下午版本（12.2）的 1.6 倍。主要来自瞄准阶段跟鱼换成高分辨率头：移动的小鱼不再跟丢，抛偏和取消减少，「等咬钩 / 拉鱼」的时间占比从 28% 升到 45%。</li>
<li><b>稳定性</b>：4.4 小时连续运行 439 竿钓上 404 条（92%），说明巡岛、卡住检测和异常处理可以长时间无人值守。</li>
<li><b>样本量</b>：当前版本只有 32 分钟有效时长，需要更长的运行来确认。</li>
</ul>

{h2("ablation")}
{ablation_cards()}
{abl_tbl}
<p class="note">每一行都是单独一次改动的前后对比；「回退」表示实跑变差后已撤销。</p>

{h2("perf")}
{fig(histogram(D["step_hist"], 150, 5, "相邻两步的时间间隔（毫秒）", "步间隔分布", ref=200, reflab="200 ms 节拍", unit=" ms"),
     f"当前版本 32 分钟实跑的步间隔分布（{D['step_n']} 步）。中位数 200 ms，90% 分位 222 ms，99% 分位 245 ms；各状态的中位数均为 200–203 ms。", 13)}
{fig(infer, "RTX 3090 上的单次推理耗时（GPU 同步计时，30 次平均）。V-JEPA 2 最重，只在拉鱼阶段运行；DINOv2 每步只算需要的分辨率；任务头各约 1 ms。", 14)}

{h2("failures")}
<p>以下是开发过程中失败或出过问题的尝试。如实记录，是因为它们比成功的改动更能说明系统的边界。</p>
<h3>案例 1：原地等远处的鱼（实跑变慢 30%，已回退）</h3>
<p><b>现象</b>：12-20 下午那局有 21% 的时间（31 分钟）耗在「走到岸边 → 鱼太远放弃 → 走开 → 又回来对准」。<b>当时的推断</b>：4 局统计中放弃后又回来、最终钓上有 243 次，一半在 4 秒内，于是判断「鱼会自己游近」，改为站在岸边最多等 15 秒。<b>结果</b>：每 10 分钟从 12.2 降到 8.6；114 次等待里只有 14 次鱼真的游近，99 次等满 15 秒。<b>教训</b>：之前能钓上，是因为放弃后沿岸走动换了位置，而不是鱼游近；离线统计的相关不等于因果，必须实跑验证。之后改为沿岸横移靠近（顺着地形去够鱼）。</p>
<h3>案例 2：盲抛保护导致死循环（已回退）</h3>
<p>为减少「抛竿时看不到鱼」的空抛，要求瞄准圈压中鱼才放竿。结果鱼一开始就藏在圈下时条件永远不满足，出现抛竿 / 取消反复 5 次的死循环。统计后发现看不到鱼时抛竿的钓上率仍有 83%（看得到时 91%），真正空等 10 秒以上的只占约 6%，且已有 11 秒超时兜底，于是撤销。</p>
<h3>案例 3：对话框点到窗口外（停住 10.7 分钟，已修复）</h3>
<p>对话框识别正确（1.00），但单击落在屏幕坐标 (181, 0)，即游戏窗口外，游戏失焦，Agent 按设计暂停。原因：对话框弹出时游戏释放鼠标光标，而之前转镜头的鼠标位移已把光标推到屏幕边缘。录像 <code>frames.csv</code> 中「前台」一列在 891.7 秒变为 0，1535.6 秒用户点回窗口后恢复。修复：单击前先把光标移到窗口内对话框位置，并确认游戏仍在前台。</p>
{fig(focus_chart(), "案例 3 的时间线（录像时间）：识别到对话框后单击落在窗口外，游戏失去前台，Agent 按设计暂停；直到用户点回窗口才恢复，期间 10.7 分钟没有钓鱼。数据来自录像 frames.csv 的前台标记与 Agent 日志。", 0)}
<h3>案例 4：一帧误报导致空抛（已修复）</h3>
<p>高分辨率找鱼头在瞄准圈上闪了一帧 0.42，程序判断圈已压中鱼，立即松手。同时，最初锁定的「鱼」其实是对话框关闭后仍在水里的上一根浮漂。修复：高分辨率检测必须连续 2 帧在 0.08 范围内出现才算数；真鱼几乎每帧都看得到，只多等约 0.2 秒。</p>
<h3>案例 5：巡岛与俯仰合并（能力互相干扰，已拆分）</h3>
<p>让一个头同时输出转向与俯仰并加入俯仰示范后，内陆回海的转向从 +30 降到 +5。拆成两个独立的头后各自恢复，且不增加推理耗时（共用同一份 DINOv2 特征）。</p>
<h3>案例 6：训练方差</h3>
<p>同一配方重复训练，内陆回海指标可能是 +41 也可能是 +14。因此每次改动都训练多次、在考卷上挑选，并以实跑结果为最终依据。</p>

{h2("guide")}
<p>本节写给想用同样方法训练其他游戏 Agent 的读者。核心思路只有一句：<b>编码器不动，只针对新游戏训练很多个小判断头，再用状态机把它们串起来</b>。下面是完整流程、每类问题该用哪种头、需要多少数据，以及我们踩过的坑。</p>
<h3>完整流程</h3>
{fig(LOOP, "从零到一个能跑的 Agent 的迭代流程。①–⑤ 只需走一遍；真正花时间的是 ⑥–⑧ 的循环：每次实跑找出失败处，补数据或改标签，过考卷后再实跑。本项目的巡岛头迭代到 v12、找鱼头到 v5，都是这样一轮轮来的。", 0)}
<ol class="steps">
<li><b>定义任务、动作与节拍。</b>写下 Agent 需要做的几个阶段（本项目：巡岛 → 对准 → 抛竿 → 拉鱼）、每个阶段要用的按键和鼠标操作，以及每个阶段需要「看懂」什么。决策频率先定 5 Hz：对大多数非竞技游戏足够，且给 DINOv2（约 15 ms）和多个小头留足余量。</li>
<li><b>录人类示范。</b>录制器同时保存画面与键鼠事件，按键表从录像中自动识别，不需要为新游戏改代码：
<pre>python -m recorder.record --window "游戏窗口标题" --task 任务名</pre>
游戏用窗口化或无边框；录制中按 F10 打标记，标出「这里很典型」「这里出错了」。每种情况录几段即可，比录一大段同质内容更有用。</li>
<li><b>对齐成 5 Hz 训练步。</b>把画面帧和键鼠事件对齐到每 200 ms 一步，得到每步的按键状态、鼠标位移、窗口是否在前台：
<pre>python -m dataset.build data/recordings/任务名/时间 --hz 5 --size 256</pre></li>
<li><b>决定每个判断头，并设计自动标签。</b>按下面的「选型」卡片为每个需要看懂的东西选一种头。标签尽量从人的操作中反推（比如「按下某键之前 3 步」= 出现了某个提示），只在必要时人工核对可疑样本。</li>
<li><b>提特征并训练小头。</b>冻结的 DINOv2 特征提一次就缓存，之后每个头训练几分钟到几十分钟。<code>agent/train_line.py</code>（高分辨率分类头）、<code>agent/fish_hr.py</code>（热力图头、伪标签、光照增强）、<code>agent/vision_nav.py</code>（回归头）可以作为三种头的模板。</li>
<li><b>做离线考卷。</b>从录像里截取固定片段作为考卷（不参与训练），每种难点一份，比如不同天气、不同地形、曾经出错的片段。每次改动先过考卷，避免「修好一处、坏了另一处」。</li>
<li><b>写状态机，实跑。</b>状态机只负责「什么时候看哪个头、做什么动作」。实跑时同步开录制器，Agent 的操作也会被录下来，日志与录像可以逐步对齐。</li>
<li><b>找失败，补数据。</b>每次实跑后逐个看失败处：是看错了（补数据 / 改标签 / 加难负例），还是做错了（补一段人类纠正示范，或改状态机）。不要用调阈值来掩盖看错的问题。</li>
</ol>
<h3>选型：要看懂什么，就用哪种头</h3>
{head_cards()}
<p class="note">所有头共用同一次 DINOv2 计算：同一分辨率的头再多，每步也只算一次编码器。</p>
<h3>需要多少数据</h3>
{fig(budget_chart(), f"本项目各任务头的正例数量。主要来自不到 1 小时的人类示范（找鱼和钓上计数另从 Agent 实跑录像中挑了片段），除钓上计数和找鱼弱轨迹经过人工核对外，没有逐帧人工标注；咬钩只有 {D['counts']['bite'][0]} 个正例步、钓上弹窗 {D['counts']['catch'][0]} 个，就已经能稳定工作。经验上，一个新的判断头先准备几百个正例即可起步，出错后再针对性补。", 0)}
<ul>
<li><b>人类示范</b>：本项目人手钓鱼约 28 分钟、沿岸行走和纠正示范若干段即足够起步；之后的大部分数据来自 Agent 自己实跑时的录像。</li>
<li><b>罕见画面</b>（弹窗、对话框、特殊提示）：不必等它自然出现，截一张图合成到大量普通画面上。</li>
<li><b>新天气 / 新光照</b>：先用光照增强覆盖，再补少量真实录像。</li>
</ul>
<h3>哪些可以直接复用</h3>
{table(["模块", "新游戏是否可复用", "说明"], [
    ("录制器 <code>recorder/</code>", "直接复用", "DXGI 截屏 + Raw Input 键鼠，按键表自动识别"),
    ("对齐 <code>dataset/build.py</code>", "直接复用", "任意 Hz、任意按键"),
    ("编码器封装 <code>DinoBackbone</code>、<code>agent/encoder.py</code>", "直接复用", "DINOv2 / V-JEPA 2，冻结"),
    ("显卡预处理 <code>agent/gpu_prep.py</code>", "直接复用", "只需改裁剪框"),
    ("键鼠输出 <code>agent/sendinput.py</code>", "直接复用", "扫描码 + 相对鼠标位移"),
    ("光照增强 <code>agent/photo_aug.py</code>", "直接复用", ""),
    ("三种头的训练脚本", "作为模板修改", "改输入区域、标签规则即可"),
    ("标签规则", "需要重写", "每个游戏的操作含义不同"),
    ("状态机 <code>agent/auto_fish.py</code>", "需要重写", "可参考其中的中断、卡住检测、失焦保护"),
])}
<h3>经验清单</h3>
<ul class="check">
<li>看错了就补数据、改标签，不要调阈值；阈值只在考卷上整体校准一次。</li>
<li>每次只改一处，先过考卷再实跑；实跑变差立即回退，所有版本留备份。</li>
<li>标签尽量从人的操作反推；不确定的样本设为「忽略」，不要硬标成正例或负例。</li>
<li>人的操作有前导（转弯前先直走、起竿前先等），控制类标签用未来 1–2 秒的均值。</li>
<li>遮掉固定界面区域（任务栏、按钮），否则模型会学到界面而不是场景。</li>
<li>DINOv2 对颜色不敏感：颜色是关键线索时（红线、颜色提示），显式加颜色通道。</li>
<li>同一配方多训练几次再挑：训练方差可能比改动带来的差异还大。</li>
<li>Agent 实跑时一定同步录像，并在日志里记录每步各头的输出，失败才能定位。</li>
<li>处理好「人会顺手做的事」：弹窗、焦点、光标位置、体力，这些比主流程更容易让 Agent 停摆。</li>
<li>离线统计的相关不等于因果（见案例 1），任何「看数据觉得会更好」的改动都要实跑验证。</li>
</ul>

{h2("newplay")}
<p>第 12 节讲的是方法本身；本节讲<b>开发一个新玩法（比如同一款游戏里的抓虫、采集，或另一款游戏）时，应该按什么顺序推进</b>：先做什么、每个阶段录什么、怎么判断可以进入下一步、出了问题怎么补。所有建议都来自钓鱼项目实际走过的路，包括走过的弯路。</p>

<h3>钓鱼 Agent 是怎么一步步学会的</h3>
{fig(history_chart(), "钓鱼 Agent 六天的开发过程。上：各次实跑的每 10 分钟钓上条数（红点为已回退的实验）；下：对应日期的关键改动。最大的转折在第二天：直接用 V-JEPA 2 特征端到端模仿人的全部按键，一条鱼也没钓上；改为「先有一个能跑的程序，再一块一块换成学出来的模型」之后，每一步都能单独验证和回退，效果开始稳定上升。", 0)}
<div class="callout"><b>最重要的一条经验：</b>不要一开始就训练「看画面直接出全部按键」的端到端模型。数据少的时候它学不会，出了错也不知道是哪里错。先拆成「看懂什么」和「做什么」，每个判断一个小头，再用状态机串起来；等每块都稳定了，才有条件考虑更端到端的做法。</div>
<div class="callout"><b>起步不需要很多数据：</b>第一版能跑的钓鱼 Agent 只用了约 20 分钟人类录像训练。它已经能自己绕岛巡游、发现鱼并钓上来，只是会卡在一些地形上、视角也处理得不好。之后的进步主要来自「实跑 → 找失败 → 补针对性示范」的循环，全程人类示范加起来也不到 1 小时。</div>

<h3>五个阶段</h3>
{stage_chart()}
<p class="note"><b>图 {fn()}</b>　开发过程中人与 Agent 的分工变化（示意）。越往后，人越少操作游戏，越多地只是看录像、标记失败、补示范。</p>
{stage_cards()}

<h3>第一步：拆解玩法</h3>
<p>动手录像之前，先把玩法拆成一张表：每个阶段要「看懂」什么、要做什么动作、标签能从哪里来、用哪种头、用什么考卷验证。下面是钓鱼的实际拆解，可以作为填写新玩法的样板。</p>
{table(["阶段", "要看懂什么", "动作", "标签从哪来", "头的类型", "考卷"], [
    ("巡岛找目标", "海岸走向；水里有没有鱼、在哪", "W + 鼠标转向、俯仰", "人类沿岸示范的鼠标位移；旧模型轨迹做伪标签", "回归头；热力图头", "海角 / 直线海岸 / 内陆 / 码头片段；4 种天气 48 条鱼"),
    ("接近目标", "目标是否进入射程", "朝目标走到水边", "人类 111 次抛竿统计（最远 y = 0.31）", "沿用找鱼头", "实跑：对准到放弃的比例"),
    ("执行动作", "瞄准圈和鱼的位置", "按住左键拖动，压中后松手", "瞄准圈标注帧；增益拟合人类操作", "热力图头", "489 帧瞄准画面的跟踪率"),
    ("等待与反应", "有没有咬钩；鱼线红不红", "起竿；长按 / 连点", "人类起竿、连点时刻反推", "分类头（+ 颜色通道）", "夜间等待段；雪天红线失败段"),
    ("确认结果", "有没有钓上", "计数，回到巡岛", "弹窗候选 + 人工核对", "分类头", "三局逐竿核对"),
    ("异常", "对话框、没体力、卡住", "单击、按 Z、脱困", "合成；提示条自动标注；特征相似度", "分类头；规则", "3598 帧无对话框画面误报数"),
])}
<p>新玩法用同样的表头填写即可。几乎所有「自动化一个玩法」都能套进「找目标 → 接近 → 执行动作 → 等待 / 反应 → 确认结果 → 回到找目标」这个循环，外加一组异常处理；区别只在每格的具体内容。表里的「标签从哪来」一列最关键：如果某个判断找不到自动标签的办法，就要考虑换一个更容易标注的判断方式。</p>

<h3>第二步：各阶段录什么、录多少</h3>
{table(["录像类型", "什么时候录", "钓鱼项目的实际量", "用途"], [
    ("正常游玩示范", "阶段 0：开始时", "人手钓鱼 12 段，共 28 分钟", "咬钩、红线、竿状态、拉鱼策略；统计操作习惯（瞄准增益、射程）"),
    ("针对性片段", "阶段 0–2：某个判断数据不够时", "沿岸行走 1 段；雪夜手动钓鱼；傍晚手动钓鱼", "覆盖特定场景（天气、光照、地形）"),
    ("Agent 实跑录像", "阶段 1 起：每次实跑都录", "66 段，共 14.4 小时", "伪标签、自训练、找失败，也是考卷的来源"),
    ("纠正示范", "阶段 3：Agent 出错后", "巡岛约 28 段（码头 11、内陆 7、正对大海 4、直海滩 3、转身 3）；俯仰 6 段", "教 Agent 在出错的地方该怎么做"),
    ("罕见画面截图", "遇到就截", "1 张对话框截图", "合成大量训练样本"),
])}
<p>经验：<b>前期多录短而有针对性的片段，后期让 Agent 自己跑出数据</b>。纠正示范每段 10–30 秒就够，关键是从出错的那个状态开始录，比如把角色故意走到码头边再示范绕开。</p>

<h3>第三步：转起数据飞轮</h3>
{fig(FLYWHEEL, "阶段 2 之后的主循环。Agent 每次实跑都同步录像，失败处经人工定位后分类补救，重训并过考卷后再上线。越往后，新增数据越多地来自 Agent 自己。", 0)}
<h4>失败分四类，对策各不相同</h4>
{failure_cards()}

<h3>第四步：判断能否进入下一阶段</h3>
{table(["阶段", "过关指标", "钓鱼项目的实际数值"], [
    ("0 → 1", "拆解表每格都有标签来源；每个阶段都有示范", "14 个任务头都找到了自动或半自动的标签来源"),
    ("1 → 2", "无人操作跑完一轮并能重复", "原版 2 分钟 4 竿 4 中"),
    ("2 → 3", "每个换上的头：考卷通过，实跑不比原来差", "例：找鱼考卷 23 条中 14 → 21，误报 0"),
    ("3 → 4", "已知失败不复发；产出稳定", "每 10 分钟 13.3 → 15.3；考卷全部保留重考"),
    ("4 → 完成", "连续数小时无人值守，异常可自行恢复", "4.4 小时 404 条；对话框、体力、卡住、失焦都能处理"),
])}

<h3>从钓鱼带到新玩法的能力</h3>
<p>同一款游戏里开发新玩法时，下面这些已经训练好的部分大概率可以直接使用或只需少量补充数据，新玩法只需专注于自己特有的判断：</p>
{table(["能力", "预期", "需要确认"], [
    ("两个编码器与全部基础设施（录制、对齐、显卡预处理、键鼠）", "直接使用", "—"),
    ("对话框头", "大概率直接可用", "新玩法的弹窗样式是否相同；不同就截图合成"),
    ("没体力头", "大概率直接可用", "提示条是否相同"),
    ("卡住检测、失焦保护、光标处理", "直接使用", "—"),
    ("巡岛 / 俯仰头", "海边玩法可用；内陆玩法需重训", "新玩法的移动路线"),
    ("找目标、动作状态、结果确认", "需要新训练", "用热力图头 / 分类头模板，按第一步的拆解表准备标签"),
])}

{h2("limits")}
<ul>
<li><b>对 JEPA 的利用停留在感知层</b>：使用了 JEPA 预训练得到的编码器，但没有使用 JEPA 的预测器（世界模型）；决策是手写状态机，而不是在特征空间里预测与规划。DINOv2 属于自蒸馏方法，严格说不属于 JEPA。</li>
<li><b>场景单一</b>：数据几乎全部来自海边钓鱼。换成抓虫、采集等玩法，编码器可以直接复用，但需要新的示范与任务头。</li>
<li><b>仍需人工的部分</b>：新类型的弹窗需要截图加入训练；背包满、长时间无产出等情况尚无自动处理。</li>
<li><b>评估依赖实跑</b>：离线考卷只覆盖已知场景，最终效果仍需在游戏中验证，每次验证需要人工开一局。</li>
<li><b>可能的方向</b>：利用已有的「画面 + 键鼠」录像训练动作条件的预测器（世界模型），用于离线试验改动、检测「操作后画面没按预期变化」的各类异常，以及短时规划。</li>
</ul>

{h2("repro")}
<pre>agent/auto_fish.py      5 Hz 主循环与状态机
agent/vision_nav.py     DINOv2 封装、找鱼 / 瞄准圈 / 巡岛头与训练
agent/fish_hr.py        高分辨率找鱼头（伪标签、自训练、增强）
agent/train_line.py     红线 / 竿状态 / 咬钩 / 计数 / 体力等高分辨率头
agent/dialog_head.py    对话框头与合成数据；agent/train_dialog.py 训练
agent/encoder.py        V-JEPA 2 封装；agent/policy.py 拉鱼策略
agent/gpu_prep.py       显卡预处理（与 OpenCV 逐像素一致）
agent/sendinput.py      SendInput 键鼠输出
recorder/               录制器：DXGI 截屏 + Raw Input 键鼠
dataset/                录像 → 5 Hz 训练样本
tools/panel/            本地控制面板（启动、加载进度、统计）</pre>
<p>运行：双击 <code>start_panel.bat</code> 打开控制面板，或 <code>python -m agent.auto_fish --window "星布谷地"</code>。模型权重、录像、日志不在仓库中。环境与完整命令见 <code>docs/HANDOFF.md</code>，操作步骤见 <code>docs/操作流程.md</code>。本报告由 <code>docs/tech_report/build.py</code> 生成。</p>

<h3>致谢</h3>
<p>感谢 Meta AI / FAIR 开源 <a href="https://github.com/facebookresearch/dinov2">DINOv2</a> 与 <a href="https://github.com/facebookresearch/vjepa2">V-JEPA 2</a>。如果本项目对你有帮助，请引用：</p>
<pre>@article{{oquab2023dinov2,
  title   = {{DINOv2: Learning Robust Visual Features without Supervision}},
  author  = {{Oquab, Maxime and Darcet, Timoth{{\\'e}}e and Moutakanni, Th{{\\'e}}o and others}},
  journal = {{Transactions on Machine Learning Research}}, year = {{2024}}
}}
@article{{assran2025vjepa2,
  title   = {{V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning}},
  author  = {{Assran, Mido and Bardes, Adrien and Fan, David and others}},
  journal = {{arXiv preprint arXiv:2506.09985}}, year = {{2025}}
}}</pre>
<h3>许可证</h3>
<ul>
<li><b>代码与模型</b>：<a href="https://polyformproject.org/licenses/noncommercial/1.0.0">PolyForm Noncommercial License 1.0.0</a>——允许学习、研究、个人使用与修改，<b>禁止商业用途</b>。</li>
<li><b>本报告与文档</b>：<a href="https://creativecommons.org/licenses/by-nc/4.0/deed.zh-hans">CC BY-NC 4.0</a>（署名-非商业性使用）。</li>
<li>第三方模型 DINOv2、V-JEPA 2 遵循其各自的原始许可证。</li>
</ul>
<div class="callout warn"><b>⚠ 注意：</b>游戏用户协议禁止第三方自动化工具。本项目仅供学习研究，请使用小号，自行承担账号风险。</div>

{h2("appendix")}
<h3>A. 术语</h3>
{table(["术语", "含义"], [
    ("视觉基础模型（VFM）", "在海量数据上预训练、可迁移到多种下游任务的视觉模型，如 DINOv2、V-JEPA 2"),
    ("自监督学习", "不依赖人工标注，从数据本身构造训练目标（如预测被遮挡部分）"),
    ("JEPA", "联合嵌入预测架构：在特征空间而非像素空间预测被遮挡或未来的内容"),
    ("冻结（frozen）", "预训练模型的权重在本项目中不更新"),
    ("任务头（head）", "接在编码器特征后的小网络，负责一个具体判断"),
    ("伪标签", "由模型自动生成、未经逐个人工标注的标签"),
    ("行为克隆", "直接模仿人类示范中的动作来训练策略"),
    ("DAgger / 纠正示范", "让 Agent 自己运行，在它出错的状态下补充人类的正确操作"),
    ("每 10 分钟钓上", "钓上条数 ÷ 有效运行时间 × 10 分钟；有效时间不含暂停和被挡住的时段"),
])}
<h3>B. 数据来源</h3>
<p>实跑统计：<code>logs/autofish_*.jsonl</code>（每步一行，含状态、各模型输出、按键、累计抛竿与钓上）。录像：<code>data/recordings/</code>。离线考卷与评估脚本的结果、每次改动的记录见 <code>docs/HANDOFF.md</code>。</p>
"""

import re as _re

SEC_META = {
    "intro": ("系统", "Introduction", "为什么用视觉基础模型做游戏 Agent：背景、目标与约束、主要工作。"),
    "overview": ("系统", "System Overview", "从截屏到键鼠的一步里发生了什么：整体架构、模块与数据流。"),
    "io": ("系统", "Input · Output · Timing", "Agent 看什么、按什么、多久做一次决定。"),
    "vfm": ("系统", "Vision Foundation Models", "DINOv2 与 V-JEPA 2：为什么冻结、模型「眼里」的画面长什么样。"),
    "perception": ("模块", "Perception Modules", "8 类感知模块逐一拆解：输入、标签来源、训练方法、考卷成绩与前后对比。"),
    "control": ("模块", "Control", "5 Hz 显式状态机：巡岛、贴岸、抛竿、拉鱼，以及各种中断与关键参数。"),
    "data": ("数据", "Data & Labels", "录像格式，训练示范与调试录像的规模，标签如何从人类操作中自动生成。"),
    "results": ("结果", "Results", "实跑标注视频与各局成绩。"),
    "ablation": ("结果", "Ablations", "每个关键改动上线前后的对照，包括被回退的实验。"),
    "perf": ("结果", "Real-time Performance", "每步耗时分布与各模型的推理开销。"),
    "failures": ("结果", "Failure Cases", "真实失败案例：现象、原因与修法。"),
    "guide": ("方法", "Transfer Guide", "把这套方法迁移到其他游戏：完整流程、选型、数据量与复用清单。"),
    "newplay": ("方法", "New Gameplay Playbook", "开发一个新玩法时按什么顺序推进：五个阶段、拆解表、录制计划与过关标准。"),
    "limits": ("其他", "Limitations", "目前做不到的事，以及值得讨论的问题。"),
    "repro": ("其他", "Code, Credits & License", "代码结构与复现步骤、致谢与许可证。"),
    "appendix": ("其他", "Appendix", "术语表与数据来源。"),
}
GROUPS = ["全部", "系统", "模块", "数据", "结果", "方法", "其他"]

_body = BODY
_abs = _re.search(r'<div class="abstract">.*?</div>', _body, _re.S).group(0)
_body = _re.sub(r'<header>.*?</header>', '', _body, flags=_re.S)
_body = _body.replace(_abs, '')
_body = _re.sub(r'<div class="kpis">.*?</div>\s*</div>', '', _body, count=1, flags=_re.S)
_parts = _re.split(r'<!--SEC:([\w-]+)-->', _body)
_secs = []
for n, (key, content) in enumerate(zip(_parts[1::2], _parts[2::2])):
    g, en, desc = SEC_META[key]
    title = [t for k, t, _ in TOC if k == key][0]
    if key == "appendix":
        content = f'<details open><summary>展开 / 收起附录</summary>{content}</details>'
    _secs.append(f'<section class="section-card" id="{key}" data-group="{g}"><div class="sec-head">'
                 f'<div class="sec-num">Section {n+1:02d} · {en}</div><h2 class="sec-title">{title}</h2>'
                 f'<p class="sec-desc">{desc}</p></div>{content}</section>')
MAIN = "".join(_secs)
MAIN = MAIN.replace("<table>", '<div class="table-wrap"><table>').replace("</table>", "</table></div>")

aside = '<div class="t">目录</div>' + "".join(
    f'<a href="#{k}" data-group="{SEC_META[k][0]}">{i+1}. {t}</a>' + "".join(
        f'<a class="sub" href="#{sk}" data-group="{SEC_META[k][0]}">{i+1}.{j+1} {st}</a>' for j, (sk, st) in enumerate(subs))
    for i, (k, t, subs) in enumerate(TOC))

_kc = ["var(--accent-primary)", "var(--accent-emerald)", "var(--accent-violet)", "var(--accent-gold)"]
_kp = [("19.8", "条 / 10 分钟（当前版本）"), ("96%", "钓上率（67 竿 64 条）"), ("4.4 h", "最长连续运行（404 条）"), ("200 ms", "步间隔中位数（5 Hz）")]
KPIS = '<div class="kpis">' + "".join(f'<div class="kpi" style="--kc:{c}"><div class="v">{v}</div><div class="k">{k}</div></div>' for c, (v, k) in zip(_kc, _kp)) + '</div>'

HERO = f"""<header class="hero wrap">
<span class="eyebrow">TECHNICAL REPORT · v1.2 · 2026-12-21</span>
<h1>基于视觉基础模型的<br><span class="hl">纯视觉游戏 Agent</span></h1>
<p class="sub">《星布谷地》自动钓鱼 · VFM Game Agent · Pixel-to-Action Game Control with Frozen Vision Foundation Models</p>
<p class="lede">只看屏幕画面、只用键盘鼠标。两个冻结的视觉基础模型当「眼睛」，14 个轻量任务头做判断，一个 5 Hz 状态机组织动作；训练依赖的人类示范不到 1 小时。第 12、13 节写给想用这套方法开发其他游戏、其他玩法的读者。运行环境 Windows 11 · RTX 3090 24 GB。</p>
{KPIS}
{_abs}
</header>"""

NAV = [("overview", "总览"), ("perception", "感知模块"), ("data", "数据"), ("results", "结果"), ("guide", "迁移指南"), ("newplay", "新玩法")]
TOPNAV = ('<div class="top-nav"><div class="in"><a class="brand" href="#top">VFM Game Agent <span class="no">技术报告</span></a><nav>'
          + "".join(f'<a href="#{k}">{t}</a>' for k, t in NAV)
          + '</nav><button type="button" class="theme-btn" id="themeBtn">🌙 暗夜模式</button></div><div id="scrollProgress"></div></div>')
FILTER = ('<div class="filter-bar wrap" role="toolbar" aria-label="按部分筛选章节">'
          + "".join(f'<button type="button" class="pill{" on" if g == "全部" else ""}" data-g="{g}">{g}</button>' for g in GROUPS)
          + f'<span class="cnt" id="secCount">显示 {len(_secs)} / {len(_secs)} 章</span></div>')

APP_JS = """<script>{
const root=document.documentElement,btn=document.getElementById('themeBtn');
const setT=t=>{root.setAttribute('data-theme',t);btn.textContent=t==='dark'?'☀️ 浅色模式':'🌙 暗夜模式';try{localStorage.setItem('vfm-theme',t)}catch(e){}};
let t0='light';try{t0=localStorage.getItem('vfm-theme')||(matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light')}catch(e){}
setT(t0);btn.addEventListener('click',()=>setT(root.getAttribute('data-theme')==='dark'?'light':'dark'));
const bar=document.getElementById('scrollProgress');const onS=()=>{const h=document.documentElement;const m=h.scrollHeight-h.clientHeight;bar.style.width=(m>0?h.scrollTop/m*100:0)+'%'};
addEventListener('scroll',onS,{passive:true});onS();
const secs=[...document.querySelectorAll('.section-card')],links=[...document.querySelectorAll('aside a')],cnt=document.getElementById('secCount');
document.querySelectorAll('.pill').forEach(p=>p.addEventListener('click',()=>{const g=p.dataset.g;
 document.querySelectorAll('.pill').forEach(x=>x.classList.toggle('on',x===p));let n=0;
 secs.forEach(s=>{const show=g==='全部'||s.dataset.group===g;s.classList.toggle('hide',!show);if(show)n++});
 links.forEach(a=>a.classList.toggle('hide',!(g==='全部'||a.dataset.group===g)));
 cnt.textContent='显示 '+n+' / '+secs.length+' 章';const f=secs.find(s=>!s.classList.contains('hide'));if(f)scrollTo({top:document.querySelector('.filter-bar').offsetTop-70})}));
const tocMap=new Map(links.map(a=>[a.getAttribute('href').slice(1),a]));const navMap=new Map([...document.querySelectorAll('.top-nav nav a')].map(a=>[a.getAttribute('href').slice(1),a]));
const targets=[...tocMap.keys()].map(id=>document.getElementById(id)).filter(Boolean);
const aside=document.querySelector('aside');let cur=null;
const spy=()=>{const y=scrollY+110;let act=null;for(const t of targets){if(t.offsetParent===null)continue;if(t.getBoundingClientRect().top+scrollY<=y)act=t;}
 if(act===cur)return;cur=act;links.forEach(a=>a.classList.remove('active'));navMap.forEach(a=>a.classList.remove('active'));if(!act)return;
 const a=tocMap.get(act.id);a.classList.add('active');const sec=act.closest('.section-card');
 if(sec&&sec.id!==act.id){const pa=tocMap.get(sec.id);if(pa)pa.classList.add('active')}
 const nv=sec&&navMap.get(sec.id);if(nv)nv.classList.add('active');
 if(aside){const ar=aside.getBoundingClientRect(),lr=a.getBoundingClientRect();if(lr.top<ar.top+40||lr.bottom>ar.bottom-40)aside.scrollTop+=lr.top-ar.top-ar.height/2}};
addEventListener('scroll',spy,{passive:true});addEventListener('resize',spy);spy();
const lb=document.createElement('div');lb.className='lightbox';lb.setAttribute('role','dialog');lb.setAttribute('aria-label','图片全屏查看');const li=document.createElement('img');lb.appendChild(li);document.body.appendChild(lb);
document.querySelectorAll('main figure img,.vg img').forEach(im=>im.addEventListener('click',()=>{li.src=im.src;li.alt=im.alt;lb.classList.add('on')}));
lb.addEventListener('click',()=>lb.classList.remove('on'));addEventListener('keydown',e=>{if(e.key==='Escape')lb.classList.remove('on')});
}</script>"""

page = f"""<!DOCTYPE html>
<html lang="zh-CN" data-theme="light"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>VFM Game Agent 技术报告</title><script>try{{document.documentElement.setAttribute("data-theme",localStorage.getItem("vfm-theme")||(matchMedia("(prefers-color-scheme: dark)").matches?"dark":"light"))}}catch(e){{}}</script><style>{CSS}</style></head>
<body id="top">{TOPNAV}{HERO}{FILTER}<div class="layout wrap"><aside>{aside}</aside><main>{MAIN}</main></div>
<footer class="wrap">VFM Game Agent 技术报告 · v1.2 · 2026-12-21 · 单文件离线可用（图片、图表与视频均已内嵌）<br>代码与模型 PolyForm Noncommercial 1.0.0 · 报告与文档 CC BY-NC 4.0 · 视觉能力来自 DINOv2 与 V-JEPA 2（Meta AI）</footer>
{VIDEO_JS}{APP_JS}</body></html>"""

with open(os.path.join(HERE, "index.html"), "w", encoding="utf-8") as f:
    f.write(page)
print("written", os.path.join(HERE, "index.html"), len(page) // 1024, "KB")
