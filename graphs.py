from html import escape
from pathlib import Path


def table(headers, rows):
    head = "".join(f"<th>{escape(str(x))}</th>" for x in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(x))}</td>" for x in row) + "</tr>"
                   for row in rows)
    return f"<div class='table'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def label(x, y, text, anchor="middle", extra=""):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" {extra}>{escape(str(text))}</text>'


def curve(title, t, ylabel, series, xlabel="t, с"):
    left, top, width, height = 88, 18, 660, 206
    low = min(min(y) for _, y, _, _ in series)
    high = max(max(y) for _, y, _, _ in series)
    pad = (high - low) * 0.06
    low, high = min(0, low - pad), max(0, high + pad)

    def xy(x, y):
        return (left + width * (x - t[0]) / (t[-1] - t[0]),
                top + height * (high - y) / (high - low))

    parts = [f'<figure><h3>{escape(title)}</h3><svg viewBox="0 0 770 278" role="img">']
    for i in range(6):
        xval = t[0] + (t[-1] - t[0]) * i / 5
        yval = low + (high - low) * i / 5
        x, y = xy(xval, yval)
        parts.append(f'<path d="M {x} {top} v {height} M {left} {y} h {width}" stroke="#dbe2ea"/>')
        parts.append(label(x, top + height + 18, f"{xval:.0f}"))
        parts.append(label(left - 8, y + 4, f"{yval:.2g}", "end"))
    parts.append(f'<rect x="{left}" y="{top}" width="{width}" height="{height}" fill="none" stroke="#7b8693"/>')
    parts.append(label(left + width/2, 265, xlabel))
    parts.append(label(18, 121, ylabel, extra='transform="rotate(-90 18 121)"'))
    keys = []
    for name, yvalues, color, style in series:
        points = [xy(x, y) for x, y in zip(t, yvalues)]
        if style == "dots":
            parts.extend(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="1.25" fill="{color}" opacity=".72"/>'
                         for x, y in points)
            mark = "·"
        else:
            dash = 'stroke-dasharray="6 4"' if style == "dash" else ""
            coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
            parts.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="1.6" {dash}/>')
            mark = "╌" if style == "dash" else "━"
        keys.append(f'<span><b style="color:{color}">{mark}</b> {escape(name)}</span>')
    return "".join(parts) + "</svg><figcaption>" + "".join(keys) + "</figcaption></figure>"


def heatmap(title, axes, data, low, high, truth=None):
    left, top, size = 51, 15, 195
    n = len(axes)
    dx = size / n
    parts = [f'<figure><h3>{escape(title)}</h3><svg viewBox="0 0 330 260" role="img">']

    def color(value):
        u = (value - low) / (high - low)
        return f"hsl({240-199*u:.2f}, 67%, {25+58*u:.2f}%)"

    for i, row in enumerate(data):
        for j, value in enumerate(row):
            x, y = left + j*dx, top + (n-1-i)*dx
            parts.append(f'<rect x="{x:.3f}" y="{y:.3f}" width="{dx+.02:.3f}" height="{dx+.02:.3f}" fill="{color(value)}"/>')
    ticks = [round((n - 1) * i / 3) for i in range(4)]
    for i in ticks:
        x, y = left + (i+.5)*dx, top + size - (i+.5)*dx
        parts.extend([label(x, 227, f"{axes[i]:.2g}"), label(left-7, y+4, f"{axes[i]:.2g}", "end")])
    for i in range(40):
        y = top + size * (39-i) / 40
        parts.append(f'<rect x="260" y="{y:.3f}" width="10" height="{size/40+.02:.3f}" fill="{color(low+(high-low)*i/39)}"/>')
    for i in range(5):
        parts.append(label(275, top + size*(1-i/4) + 4, f"{low+(high-low)*i/4:.2g}", "start"))
    if truth is not None:
        a, b = [(x - axes[0]) / (axes[-1] - axes[0]) * (n-1) + .5 for x in truth]
        x, y = left + a*dx, top + size - b*dx
        parts.append(f'<path d="M {x-5} {y} h 10 m -5 -5 v 10" stroke="white" stroke-width="1.8"/>')
    parts.extend([label(148, 249, "A₁₂/A*"),
                  label(15, 112, "Aₒ/A*", extra='transform="rotate(-90 15 112)"'),
                  "</svg></figure>"])
    return "".join(parts)


def write_results(parts):
    path = Path(__file__).with_name("results.html")
    path.write_text("""<!doctype html>
<html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Проводимости двух отверстий</title>
<style>
body{font:16px/1.5 system-ui,sans-serif;color:#14263a;background:#fff;max-width:1080px;margin:32px auto;padding:0 20px}
h1,h2,h3{line-height:1.2}h2{margin-top:32px}
.table{overflow-x:auto}table{border-collapse:collapse;font-size:.88rem}
th,td{border-bottom:1px solid #d5dee7;padding:7px 10px;text-align:right;white-space:nowrap}th{background:#edf3f8}
figure{margin:18px 0;max-width:820px}svg{display:block;width:100%;height:auto}svg text{font:12px system-ui;fill:#14263a}
figcaption{display:flex;flex-wrap:wrap;gap:8px 20px;margin-top:8px}
.maps{display:grid;grid-template-columns:repeat(auto-fit,minmax(265px,1fr));gap:0 14px}
</style><main><h1>Проводимости двух отверстий</h1>
""" + "\n".join(parts) + "</main></html>", encoding="utf-8")
    return path
