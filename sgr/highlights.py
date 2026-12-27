"""Short silent reel built only from the recorded RoboDojo cameras and event logs."""

import argparse
import json
import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont

from .report import DOJO, FPS, ROOT, write

BG = "#0A0D12"
TEXT = "#F2F7FF"
SUB = "#AAB8C9"
BLUE = "#95B8FF"
GREEN = "#66EDC8"
GOLD = "#FFC475"
WIDTH, HEIGHT = 1920, 824
WORDS = {"carry": "继续搬运", "hold": "停止推进", "retry": "重新抓取", "rescan": "重新观察并接管"}


@lru_cache
def font(size):
    face = ImageFont.truetype(str(DOJO / ".runtime/noto.ttf"), size)
    face.set_variation_by_axes([650 if size >= 30 else 450])
    return face


def choose(folder):
    base = json.loads((folder / "results.json").read_text())
    transfer = json.loads((folder / "fastwam.json").read_text())

    def rescue(c):
        return c["world"]["success"] and not c["open"]["success"] and len(c["world"]["events"]) == 2

    one = next(
        c
        for c in base["cases"]
        if c["fault"] == "shallow" and rescue(c) and c["open"]["events"][0]["travel_mm"] >= 60
    )
    two = next(c for c in transfer["cases"] if rescue(c) and c["open"]["motion"]["strict_toward_bank"])
    late = next(c for c in base["cases"] if (c["fault"], c["seed"], c["layout"]) == ("none", 1, 30))
    return [
        (
            one,
            "第一次下探受限，空抓后能否重来？",
            "两侧共享小模型和干扰设置。右侧在短抬升后重新选择动作。",
        ),
        (
            two,
            "自然空抓后，FastWAM 再次读到了新观测",
            "对照全程运行 FastWAM。右侧在搬运分数偏低时换成小模型接管。",
        ),
        (
            late,
            "硬币升高得晚，过早重抓也会误事",
            "未施加干扰。对照组在第 109 步才抬高 1.2 cm，右侧在第 104 步重抓后未能投进。",
        ),
    ]


def screen(index, case, title, description):
    transfer = case["fault"] == "natural"
    image = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(image)
    draw.text(
        (30, 10),
        f"0{index} / 03    SGR-WAM    ·    RoboDojo   /   deposit_coin",
        font=font(23),
        fill=GREEN,
        anchor="lt",
    )
    draw.text(
        (1890, 10),
        f"配对回放     种子 {case['seed']}     布局 {case['layout']:02d}     25 Hz",
        font=font(23),
        fill=SUB,
        anchor="rt",
    )
    draw.text((30, 48), title, font=font(39), fill=TEXT, anchor="lt")
    for j, (name, tone) in enumerate([("open", BLUE), ("world", GREEN)]):
        x = 960 * j + 28
        label = ("FastWAM" + (" + SGR" if j else "")) if transfer else "SGR-WAM" if j else "开环对照"
        draw.text((x, 106), label, font=font(26), fill=tone, anchor="lt")
        result = case[name]
        draw.text(
            (x + 904, 106),
            "投币成功" if result["success"] else "未完成",
            font=font(24),
            fill=GREEN if result["success"] else GOLD,
            anchor="rt",
        )
    draw.line((28, 730, 1892, 730), fill="#2B3648", width=2)
    draw.text((30, 746), description, font=font(26), fill=TEXT, anchor="lt")
    return image


def captions(img, j, clip, t, transfer):
    k = min(t, clip["steps"] - 1)
    stamp = "已结束" if k != t else f"第 {k:03d} 步"
    mm = clip["mm"][k]
    if abs(mm) < 0.5:
        mm = 0
    event = next((e for e in reversed(clip["events"]) if e["step"] <= k), None)
    x = j * 960 + 28
    tone = GREEN if j else BLUE
    draw = ImageDraw.Draw(img)
    word = "接近并夹取硬币"
    score = ""
    if event:
        word = WORDS[event["decision"]]
        if transfer and event["attempt"] == 1 and event["decision"] == "carry":
            word = "继续 FastWAM"
        word = f"{event['step']} 步 · " + word
        score = f"搬运 {event['carry'] * 100:.1f}%"
        if not transfer and event["attempt"] == 1:
            score += f"    重抓 {event['retry'] * 100:.1f}%"
    draw.text((x, 640), word, font=font(32), fill=tone, anchor="lt")
    draw.text((x + 904, 642), score, font=font(25), fill=TEXT, anchor="rt")
    draw.text((x, 682), f"{stamp}     硬币抬升   {mm / 10:.1f} cm", font=font(24), fill=SUB, anchor="lt")
    if transfer:
        query = max(q for q in clip["queries"] if q <= k)
        draw.text(
            (x + 904, 683), f"上次 FastWAM 规划   {query} 步", font=font(22), fill=SUB, anchor="rt"
        )
    draw.rectangle((x, 716, x + 904, 719), fill="#263044")
    draw.rectangle((x, 716, x + round(904 * (k + 1) / clip["steps"]), 719), fill=tone)


def render(folder, out):
    cases = choose(folder)
    tmp = out.with_suffix(".tmp.mp4")
    out.parent.mkdir(exist_ok=True, parents=True)
    ffmpeg = shutil.which("ffmpeg") or str(DOJO / ".runtime/bin/ffmpeg")
    cmd = [
        ffmpeg,
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-vcodec",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "19",
        "-preset",
        "fast",
        "-threads",
        "6",
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    plan = []
    total = 0
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        for i, (case, title, description) in enumerate(cases, 1):
            clips = case["open"], case["world"]
            plan.append(
                dict(
                    start_frame=total,
                    case=case["fault"],
                    seed=case["seed"],
                    layout=case["layout"],
                    files=[clip["stem"] + ".mp4" for clip in clips],
                )
            )
            sources = [cv2.VideoCapture(str(folder / (c["stem"] + ".mp4"))) for c in clips]
            static = screen(i, case, title, description)
            rgb = [None, None]
            try:
                for t in range(max(c["steps"] for c in clips)):
                    img = static.copy()
                    for j, clip in enumerate(clips):
                        if t < clip["steps"]:
                            ok, frame = sources[j].read()
                            if not ok:
                                raise ValueError(f"Missing {clip['stem']} frame {t}")
                            rgb[j] = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                        img.paste(rgb[j], (j * 960, 144))
                        captions(img, j, clip, t, case["fault"] == "natural")
                    draw = ImageDraw.Draw(img)
                    draw.line((959, 144, 959, 624), fill=BG, width=4)
                    draw.text(
                        (30, 785),
                        "高度仅用于事后分析。分数来自腕部图像，表示执行选项后的短期抬升预测。三例均为选例，完整结果见对照回放。",
                        font=font(21),
                        fill=SUB,
                        anchor="lt",
                    )
                    encoder.stdin.write(img.tobytes())
                    total += 1
            finally:
                for cap in sources:
                    cap.release()
            print(i, plan[-1], flush=True)
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("Video encoder failed")
    cap = cv2.VideoCapture(str(tmp))
    assert cap.get(cv2.CAP_PROP_FPS) == FPS and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == total
    count = 0
    while cap.grab():
        count += 1
    cap.release()
    assert count == total
    tmp.replace(out)
    write(out.with_suffix(".json"), dict(fps=FPS, frames=total, cases=plan))
    target = folder / "examples.mp4"
    if not target.exists() or not out.samefile(target):
        tmp = target.with_suffix(".part")
        tmp.unlink(missing_ok=True)
        try:
            os.link(out, tmp)
        except OSError:
            shutil.copyfile(out, tmp)
        tmp.replace(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--review", type=Path, default=DOJO / "eval_result/SGR_WAM/review")
    p.add_argument("--out", type=Path, default=ROOT / "results/examples.mp4")
    args = p.parse_args()
    render(args.review, args.out)
