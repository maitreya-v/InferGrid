"""Render a silent 18-second demo from measured traffic. Requires Pillow and imageio-ffmpeg."""

import csv
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg as ff
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
INK, MUTED, GREEN, BLUE, GOLD = "#152f39", "#536876", "#008465", "#4279ce", "#eba93c"
FPS = 24


def read(name):
    with (ROOT / f"{name}.csv").open() as file:
        return list(csv.DictReader(file))


requests = read("bursts")
end = max(float(r["end_ms"]) for r in requests)
reports = [read(k) for k in ("forward", "reverse")]
routes = [r["routing"] for r in reports[0]]


@lru_cache(None)
def font(size, bold):
    name = "Arial Bold" if bold else "Arial"
    for face in [f"/System/Library/Fonts/Supplemental/{name}.ttf",
                 "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"]:
        try:
            return ImageFont.truetype(face, size)
        except OSError:
            pass
    raise RuntimeError("Install Arial or DejaVu Sans")


def frame(t):
    im = Image.new("RGB", (1280, 720), "#f2f6f7")
    draw = ImageDraw.Draw(im)

    def label(x, y, value, size=20, color=INK, bold=False):
        draw.text((x, y), str(value), font=font(size, bold), fill=color)

    draw.rectangle((0, 0, 1280, 75), fill=INK)
    label(55, 19, "InferGrid", 30, "#81ebc2", True)
    label(935, 26, "Qwen2.5 0.5B   /   2 CPU workers", 19, "white")
    draw.rounded_rectangle((52, 205, 1228, 618), radius=23, fill="white")
    if t < 10:
        now = min(1, t / 8.5) * end
        done = [r for r in requests if float(r["end_ms"]) <= now]
        sent = sum(float(r["sent_ms"]) <= now for r in requests)
        label(55, 97, "Five bursts of eight requests", 40, bold=True)
        label(56, 154, "Recorded traffic   /   EDF scheduling   /   Adaptive routing   /   Accelerated replay", 22, MUTED)
        for x, color, key in [(90, GOLD, "Queue"), (230, BLUE, "Until first text"), (455, GREEN, "Generation")]:
            draw.ellipse((x, 241, x+13, 254), fill=color)
            label(x+24, 234, key)
        label(1040, 230, f"{now/1000:04.1f} s", 28, bold=True)
        for i, row in enumerate(requests):
            y = 287 + 7*i
            left = float(row["sent_ms"])
            if i % 8 == 0:
                label(76, y+12, f"#{i//8+1}", 18, MUTED, True)
            for right, color in [(left + float(row["queue_ms"]), GOLD), (float(row["first_ms"]), BLUE),
                                 (float(row["end_ms"]), GREEN)]:
                if now > left:
                    draw.rectangle((136+1030*left/end, y, 136+1030*min(now, right)/end, y+4), fill=color)
                left = right
        draw.line((136+1030*now/end, 279, 136+1030*now/end, 578), width=2, fill=INK)
        label(58, 648, f"{sent} sent      {len(done)} completed      "
              f"{sum(r['met_target']=='True' for r in done)} within target", 27, bold=True)
    else:
        label(55, 97, "Routing results changed with test order", 40, bold=True)
        label(56, 154, "Shared prompts   /   4 clients   /   100 requests per route per run   /   Output tokens per second", 22, MUTED)
        for j, (color, name) in enumerate([(GREEN, "Forward order"), (BLUE, "Reverse order")]):
            x = 78+240*j
            draw.ellipse((x, 241, x+13, 254), fill=color)
            label(x+24, 234, name)
            for i, route in enumerate(routes):
                y = 298+i*100+j*34
                if j == 0:
                    label(78, y+13, route.capitalize(), 24, bold=True)
                value = float(next(r for r in reports[j] if r["routing"] == route)["tokens_per_s"])
                width = 11*value*min(1, (t-10)/1.3)
                draw.rectangle((277, y, 277+width, y+25), fill=color)
                if t >= 11.3:
                    label(290+width, y, f"{value:.1f}", 21, bold=True)
        label(56, 650, "Calibrated routing stayed near 61 tokens/s. No consistent winner.", 26, bold=True)
    return im


def scaling_chart():
    rows = read('scale')
    im=Image.new('RGB',(1280,680),'#f2f6f7')
    d=ImageDraw.Draw(im)
    ink='#152f39'
    def label(x,y,s,size=21,color=ink,bold=False):
     f=font(size, bold)
     d.text((x,y),s,font=f,fill=color)
    d.rectangle((0,0,1280,72),fill=ink)
    label(50,17,'InferGrid    /    Kubernetes scale-out',30,'#81ebc2',True)
    label(896,22,'KEDA    +    Prometheus    /    CPU',19,'white')
    label(52,101,'Requests kept waiting as workers came online',40,ink,True)
    label(52,161,'Gateway observations over time    /    One local kind node    /    Four concurrent generations',22)
    end=float(rows[-1]['seconds'])
    x=lambda t: 250+930*t/end
    for top,key,title,color,high in [(230,'ready','Ready workers','#008465',4),(431,'waiting','Waiting','#4279ce',20)]:
     label(52,top+56,title,21,ink,True)
     for v in (0,high//2,high):
      y=top+140-140*v/high
      label(210,y-12,str(v),18)
      d.line((250,y,1180,y),fill='#cedce1',width=2)
     pts=[]
     for row in rows:
      px=x(float(row['seconds']))
      if pts:pts.append((px,pts[-1][1]))
      pts.append((px,top+140-int(row[key])*140/high))
     d.line(pts,fill=color,width=5)
     t=next(float(r['seconds']) for r in rows if int(r['ready'])>=4)
     d.line((x(t),top-8,x(t),top+145),fill='#ba7412',width=3)
    label(x(t)+12,196,f'4 workers at {t:g} s',19,'#925300',True)
    for t in range(0,int(end)+1,30):label(x(t)-10,586,f'{t}s',18)
    label(52,634,'Time starts at the first successful health poll. Samples are roughly three seconds apart.',19)
    im.save(ROOT/'scaling.png')


def recovery_chart():
    rows = read("scale-tuned")
    out = next(float(r["seconds"]) for r in rows if r["ready"] == "4")
    back = next(float(r["seconds"]) for r in rows
                if float(r["seconds"]) > out and r["ready"] == "2")
    image = Image.new("RGB", (1280, 660), "#f2f6f7")
    draw = ImageDraw.Draw(image)

    def label(x, y, text, size=20, color=INK, bold=False, anchor="lm"):
        draw.text((x, y), text, font=font(size, bold), fill=color, anchor=anchor)

    def x(seconds):
        return 235 + 951 * seconds / float(rows[-1]["seconds"])

    draw.rectangle((0, 0, 1280, 74), fill=INK)
    label(48, 37, "InferGrid    /    Kubernetes autoscaling", 30, "#81ebc2", True)
    label(1227, 37, "KEDA    /    One CPU node", 20, "white", anchor="rm")
    label(48, 119, "Workers doubled under load and returned to two", 38, INK, True)
    label(x(out), 178, f"4 ready at {out:g} s", 20, GREEN, True, "mm")
    label(x(back), 178, f"2 ready at {back:g} s", 20, GREEN, True, "rm")
    for top, key, title, color, ticks in [
        (208, "ready", "Workers", GREEN, (0, 2, 4)),
        (401, "limited", "HTTP 429", BLUE, (0, 500, 1000)),
    ]:
        label(43, top + 66, title, 21, INK, True)
        for tick in ticks:
            y = top + 132 * (1 - tick / ticks[-1])
            label(210, y, f"{tick:,}", 18, MUTED, anchor="rm")
            draw.line((235, y, 1186, y), fill="#cedce1", width=2)
        for second in (out, back):
            draw.line((x(second), top - 10, x(second), top + 142), fill="#a8bfc5", width=2)
        points = []
        for row in rows:
            px = x(float(row["seconds"]))
            if points:
                points.append((px, points[-1][1]))
            points.append((px, top + 132 * (1 - int(row[key]) / ticks[-1])))
        draw.line(points, fill=color, width=5)
        px, py = points[-1]
        draw.ellipse((px - 6, py - 6, px + 6, py + 6), fill=color)
        label(px + 14, py, rows[-1][key], 20, color, True)
    for second in range(0, int(float(rows[-1]["seconds"])) + 1, 30):
        label(x(second), 563, f"{second} s", 18, MUTED, anchor="mm")
    label(43, 618, "Time since the first health check. Samples are about 3 seconds apart. HTTP 429 counts are cumulative.", 20)
    image.save(ROOT / "recovery.png")


if __name__ == "__main__":
    scaling_chart()
    recovery_chart()
    frame(17).save(ROOT / "routing.png")
    output = ff.write_frames(str(ROOT / "demo.mp4"), (1280, 720), fps=FPS, codec="libx264",
                             output_params=["-movflags", "+faststart", "-threads", "2"])
    output.send(None)
    try:
        for n in range(18*FPS):
            output.send(frame(n/FPS).tobytes())
    finally:
        output.close()
