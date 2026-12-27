"""Rebuild the success-rate figure from the verified, paired experiment files."""

import base64
import csv
import hashlib
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from fontTools import subset
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.patches import Rectangle

from .report import DOJO, ROOT, write

RESULTS = ROOT / "results"
FONT = DOJO / ".runtime/noto.ttf"
STYLES = dict(
    ink="#14293A",
    muted="#465967",
    grid="#D6E0E6",
    open="#496F9C",
    always="#AB6324",
    probe="#5260A7",
    world="#007863",
    refresh="#536A7A",
)
PRIMARY = (
    ("main", "none", "world", "小模型 · 正常抓取"),
    ("main", "shallow", "world", "小模型 · 下探受限"),
    ("refresh", "natural", "refresh", "FastWAM · 即时重规划"),
    ("transfer", "natural", "world", "FastWAM · 小模型接管"),
)
RULES = (
    ("open", "始终搬运"),
    ("always", "每次都重抓"),
    ("probe", "只看搬运分数"),
    ("world", "同时看两项分数"),
)
FAULTS = (("none", "正常抓取"), ("shallow", "下探受限"), ("slip", "短暂松爪"))


def read_row(source, fault, right):
    directory = RESULTS / source
    d = json.loads((directory / "metrics.json").read_text())[fault]
    samples = {}
    with (directory / "episodes.csv").open() as f:
        for r in csv.DictReader(f):
            if r["fault"] != fault:
                continue
            key = (r["seed"], r["layout"])
            group = samples.setdefault(key, {})
            if r["policy"] in group or r["success"] not in ("True", "False"):
                raise ValueError(key)
            group[r["policy"]] = int(r["success"] == "True")
    keys = [p for p in d if p != "paired"]
    counts = {k: sum(s[k] for s in samples.values()) for k in keys}
    for k, c in counts.items():
        assert d[k]["success"] == c and d[k]["n"] == len(samples)
    row = dict(keys=f"{source}/metrics.json → {fault}", counts=counts, n=len(samples))
    if right:
        outcome = d["paired"]["success"]
        dx = np.asarray([s[right] - s["open"] for s in samples.values()])
        assert np.isclose(outcome["difference"], dx.mean())
        assert outcome["gain"] == (dx > 0).sum() and outcome["loss"] == (dx < 0).sum()
        row.update(action=right, success=outcome)
    return row


def data():
    panels = dict(
        effects=[
            read_row(source, cond, arm) | {"label": label}
            for source, cond, arm, label in PRIMARY
        ],
        development=[
            read_row("ablation", k, None) | {"label": name} for k, name in FAULTS
        ],
    )
    files = [
        RESULTS / folder / f
        for folder in ("main", "refresh", "transfer", "ablation")
        for f in ("metrics.json", "episodes.csv")
    ]
    return dict(
        task="RoboDojo deposit_coin, ARX X5, 300 steps",
        statistic="Native success. Difference in percentage points, paired by (seed,layout).",
        interval="95% paired layout bootstrap, 20000 draws. No interval drawn if there are no discordant pairs.",
        splits={
            "main": "seeds 0..2, layouts 8..47",
            "transfer": "seed 0, layouts 8..39",
            "refresh": "seed 0, layouts 8..39, separate rerun",
            "ablation": "seeds 0..2, layouts 0..7",
        },
        sha256={
            str(f.relative_to(RESULTS)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in files
        },
        **panels,
        styles=STYLES,
    )


def draw(evidence):
    # Coordinates in points at the final 7-inch width.
    W, H = 504, 333
    fig = plt.figure(figsize=(W / 72, H / 72), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
    ax.axis("off")
    regular = FontProperties(fname=str(FONT))

    def label(x, y, value, size=8.6, ink="ink", align="left"):
        return ax.text(
            x,
            y,
            value,
            fontproperties=regular,
            fontsize=size,
            ha=align,
            va="center",
            color=STYLES[ink],
            linespacing=1.2,
        )

    def line(x1, x2, y, ink="grid", weight=0.6):
        ax.plot([x1, x2], [y, y], lw=weight, color=STYLES[ink], solid_capstyle="butt")

    def value(n):
        points = (100 * Decimal(str(n))).quantize(Decimal(".1"), rounding=ROUND_HALF_UP)
        return f"{points:+.1f}".replace("-", "−") if n else "0.0"

    label(9, 14, "A", 11, "world")
    label(25, 14, "改变下一步动作，能多完成多少次投币？", 10.9)
    label(494, 14, "RoboDojo   /   deposit_coin   /   ARX X5", 8.3, "muted", "right")
    line(9, 495, 26, "ink", 0.8)
    for x, title, align in [
        (10, "实验条件", "left"),
        (143, "对照", "center"),
        (191, "干预", "center"),
        (303, "成功率差（百分点）", "center"),
        (492, "差值及 95% 区间", "right"),
    ]:
        label(x, 37, title, 8.2, "muted", align)
    line(9, 495, 47)

    def xpos(n):
        return 239 + n * 2.02

    for tick in [0, 20, 40, 60]:
        ax.plot(
            [xpos(tick)] * 2,
            [49, 134],
            color=STYLES["muted" if tick == 0 else "grid"],
            lw=0.7,
            ls="-" if not tick else (0, (2, 2)),
        )
        label(xpos(tick), 143, str(tick), 8, "muted", "center")
    for i, r in enumerate(evidence["effects"]):
        y = [58, 78, 105, 125][i]
        kind = r["action"]
        label(10, y, r["label"])
        for x, key in [(143, "open"), (191, kind)]:
            label(x, y, f"{r['counts'][key]} / {r['n']}", 8.5, key, "center")
        p = r["success"]
        diff = p["difference"]
        lo, hi = p["interval_95"]
        x = xpos(100 * diff)
        if p["gain"] + p["loss"]:
            left, right = xpos(100 * lo), xpos(100 * hi)
            line(left, right, y, kind, 1.4)
            for x1 in (left, right):
                ax.plot([x1] * 2, [y - 2.6, y + 2.6], lw=1, color=STYLES[kind])
            text = f"{value(diff)}  [{value(lo)}, {value(hi)}]"
        else:
            text = "0.0  两组均未成功"
        ax.plot(
            x,
            y,
            marker="o" if i < 2 else "D",
            lw=0,
            ms=5.8 if i < 2 else 5.1,
            mfc=STYLES[kind] if i != 2 else "white",
            mec=STYLES[kind],
            mew=1.15,
        )
        label(493, y, text, 8.4, kind, "right")
    line(9, 495, 91)
    label(
        10,
        158,
        "各行按布局配对。上两行共用动作模型，下两行分别重跑 FastWAM。接管会切换执行器。",
        8,
        "muted",
    )
    label(9, 181, "B", 11, "world")
    label(25, 181, "开发区消融", 10.9)
    label(494, 181, "每格为 24 个布局中投进的次数", 8.3, "muted", "right")
    line(9, 495, 193, "ink", 0.8)
    label(10, 204, "抓取后的规则", 8.2, "muted")
    for j, group in enumerate(evidence["development"]):
        assert group["n"] == 24
        left = 115 + j * 130
        label(left + 51, 204, group["label"], 8.3, "muted", "center")
        for i, (key, name) in enumerate(RULES):
            y = 226 + i * 20
            if j == 0:
                label(10, y, name)
            count = group["counts"][key]
            ax.add_patch(Rectangle((left, y - 3), 86, 6, facecolor="#EDF1F4", lw=0))
            ax.add_patch(
                Rectangle(
                    (left, y - 3), 86 * count / 24, 6, facecolor=STYLES[key], lw=0
                )
            )
            label(left + 103, y, str(count), 8.7, key, "right")
    line(9, 495, 215)
    line(9, 495, 298)
    label(
        10,
        308,
        "A  横线为按布局重采样 20,000 次得到的配对区间。两组均为零的一行省略退化区间。",
        8,
        "muted",
    )
    label(
        10,
        322,
        "B  每个条件独立重置。短暂松爪属于训练时见过的干扰类型。开发区不计入上图。",
        8,
        "muted",
    )
    return fig


def fonts(folder, fig):
    # The console's variable font defaults to Thin. Instantiate actual
    # regular and bold outlines for both PDF embedding and the editable SVG.
    font = TTFont(FONT)
    sub = subset.Subsetter()
    sub.populate(text="lp " + "".join(t.get_text() for t in fig.axes[0].texts))
    sub.subset(font)
    styles = []
    for weight in (400, 700):
        path = Path(folder) / f"noto{weight}.ttf"
        face = instantiateVariableFont(font, {"wght": weight}, updateFontNames=True)
        face.save(path)
        fontManager.addfont(path)
        b64 = base64.b64encode(path.read_bytes()).decode()
        styles.append(
            "@font-face{font-family:'Noto Sans SC';font-weight:"
            + str(weight)
            + ";src:url(data:font/ttf;base64,"
            + b64
            + ") format('truetype')}"
        )
        for text in fig.axes[0].texts:
            if (text.get_fontsize() >= 10) == (weight == 700):
                text.set_fontproperties(
                    FontProperties(
                        fname=str(path),
                        family="Noto Sans SC",
                        weight="bold" if weight == 700 else "normal",
                        size=text.get_fontsize(),
                    )
                )
    return '<style type="text/css">' + "".join(styles) + "</style>"


def embed(svg, style):
    s = svg.read_text()
    if "<defs>" not in s:
        raise ValueError("SVG has no definitions")
    svg.write_text(s.replace("<defs>", "<defs>" + style, 1))


def main():
    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "sgrevidence",
            "axes.unicode_minus": False,
        }
    )
    out = RESULTS / "figure"
    out.mkdir(parents=True, exist_ok=True)
    evidence = data()
    write(out / "data.json", evidence)
    fig = draw(evidence)
    with TemporaryDirectory() as folder:
        style = fonts(folder, fig)
        for ext in ("pdf", "png", "svg"):
            fig.savefig(out / f"figure.{ext}", dpi=300)
        embed(out / "figure.svg", style)
    (out / "OFL.txt").write_bytes((DOJO / "web/static/OFL.txt").read_bytes())
    plt.close(fig)


if __name__ == "__main__":
    main()
