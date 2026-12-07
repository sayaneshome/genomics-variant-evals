"""Inline-SVG chart helpers. Colours come from CSS custom properties so the
figures follow the page's light/dark theme without a second palette."""
W = 720
MINUS = "\u2212"


def _ticks(vmin, vmax, want=7):
    """Round tick values covering [vmin,vmax], always including 0 if in range."""
    import math
    span = vmax - vmin
    raw = span / max(want - 1, 1)
    mag = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 2.5, 4, 5, 10):
        if raw <= m * mag:
            step = m * mag
            break
    else:
        step = 10 * mag
    start = math.ceil(vmin / step) * step
    out = []
    v = start
    while v <= vmax + step * 1e-9:
        out.append(round(v, 10))
        v += step
    if vmin <= 0 <= vmax and not any(abs(t) < step * 1e-6 for t in out):
        out.append(0.0); out.sort()
    return out


def _declash(ys, gap):
    """Push label positions apart so none overlap, preserving order."""
    idx = sorted(range(len(ys)), key=lambda i: ys[i])
    out = list(ys)
    for n, i in enumerate(idx):
        if n == 0: continue
        prev = out[idx[n-1]]
        if out[i] - prev < gap:
            out[i] = prev + gap
    return out


def _esc(s):
    return (str(s).replace("&","&amp;").replace("<","&lt;").replace(">","&gt;"))

def _svg(h, body, label):
    return (f'<figure class="fig">\n<svg viewBox="0 0 {W} {h}" role="img" '
            f'aria-label="{_esc(label)}" class="chart">\n{body}\n</svg>\n')

def _cap(n, title, text):
    return (f'<figcaption><b>Figure {n}.</b> {title} {text}</figcaption>\n</figure>\n')


def hbar_ci(rows, *, lo_hi=True, vmin=0.5, vmax=1.0, ref=None, ref_label=None,
            unit="", left=168, h_row=30, pad_top=34, groups=None, n_col=True):
    right = 58
    plot = W - left - right
    h = pad_top + h_row*len(rows) + 44
    x = lambda v: left + (v - vmin)/(vmax - vmin)*plot
    bot = pad_top + h_row*len(rows)
    o = ['<g class="ax">']
    for v in _ticks(vmin, vmax):
        xv = x(v)
        o.append(f'<line x1="{xv:.1f}" y1="{pad_top-8}" x2="{xv:.1f}" y2="{bot}" class="grid"/>')
        lbl = f'{v:g}'.replace('-', MINUS)
        o.append(f'<text x="{xv:.1f}" y="{bot+18}" class="tick mid">{lbl}</text>')
    o.append('</g>')
    if ref is not None:
        xr = x(ref)
        o.append(f'<line x1="{xr:.1f}" y1="{pad_top-14}" x2="{xr:.1f}" y2="{bot}" class="ref"/>')
        if ref_label:
            o.append(f'<text x="{xr:.1f}" y="{pad_top-20}" class="reflab mid">{_esc(ref_label)}</text>')
    for i, r in enumerate(rows):
        yc = pad_top + i*h_row + h_row/2
        cls = r.get("cls","c1")
        xv = x(max(min(r["v"], vmax), vmin)); x0 = x(ref if ref is not None else vmin)
        o.append(f'<rect x="{min(x0,xv):.1f}" y="{yc-7:.1f}" width="{abs(xv-x0):.1f}" height="14" class="bar {cls}"/>')
        if lo_hi and r.get("lo") is not None:
            xl, xh = x(max(r["lo"],vmin)), x(min(r["hi"],vmax))
            o.append(f'<line x1="{xl:.1f}" y1="{yc:.1f}" x2="{xh:.1f}" y2="{yc:.1f}" class="whisk {cls}"/>')
            for xe in (xl, xh):
                o.append(f'<line x1="{xe:.1f}" y1="{yc-4.5:.1f}" x2="{xe:.1f}" y2="{yc+4.5:.1f}" class="whisk {cls}"/>')
        o.append(f'<text x="{left-10}" y="{yc+4:.1f}" class="lab end">{_esc(r["name"])}</text>')
        vv = r["v"]
        if abs(vv) < 5e-4: vv = 0.0
        val = f'{vv:.3f}'.replace('-', MINUS)
        o.append(f'<text x="{W-right+8}" y="{yc+4:.1f}" class="val">{val}{unit}</text>')
    return _svg(h, chr(10).join(o), "bar chart")

def forest(rows, *, vmin=-0.05, vmax=0.12, left=186):
    right = 62
    plot = W - left - right
    h_row = 34
    h = 34 + h_row*len(rows) + 46
    x = lambda v: left + (v - vmin)/(vmax - vmin)*plot
    o = ['<g class="ax">']
    for v in _ticks(vmin, vmax):
        xv = x(v)
        o.append(f'<line x1="{xv:.1f}" y1="26" x2="{xv:.1f}" y2="{34+h_row*len(rows)}" class="grid"/>')
        lbl = ('0' if abs(v) < 1e-9 else f'{v:+g}'.replace('-', MINUS))
        o.append(f'<text x="{xv:.1f}" y="{34+h_row*len(rows)+18}" class="tick mid">{lbl}</text>')
    o.append('</g>')
    x0 = x(0)
    o.append(f'<line x1="{x0:.1f}" y1="14" x2="{x0:.1f}" y2="{34+h_row*len(rows)}" class="ref"/>')
    o.append(f'<text x="{x0:.1f}" y="10" class="reflab mid">no difference</text>')
    for i, r in enumerate(rows):
        yc = 34 + i*h_row + h_row/2
        xl, xh, xv = x(r["lo"]), x(r["hi"]), x(r["v"])
        sig = r["lo"] > 0 or r["hi"] < 0
        cls = "c1" if sig else "czero"
        o.append(f'<line x1="{xl:.1f}" y1="{yc:.1f}" x2="{xh:.1f}" y2="{yc:.1f}" class="whisk {cls}"/>')
        for xe in (xl, xh):
            o.append(f'<line x1="{xe:.1f}" y1="{yc-5:.1f}" x2="{xe:.1f}" y2="{yc+5:.1f}" class="whisk {cls}"/>')
        o.append(f'<circle cx="{xv:.1f}" cy="{yc:.1f}" r="5" class="dot {cls}"/>')
        o.append(f'<text x="{left-10}" y="{yc+4:.1f}" class="lab end">{_esc(r["name"])}</text>')
        o.append(f'<text x="{W-right+8}" y="{yc+4:.1f}" class="val">{r["p"]}</text>')
    return _svg(h, "\n".join(o), "paired differences")


def roc(curves, *, band=0.10):
    left, top, right = 62, 26, 212
    S = 330
    h = top + S + 56
    X = lambda v: left + v*S
    Y = lambda v: top + (1-v)*S
    o = []
    o.append(f'<rect x="{X(0):.1f}" y="{Y(1):.1f}" width="{band*S:.1f}" height="{S}" class="band"/>')
    o.append('<g class="ax">')
    for t in (0,.25,.5,.75,1):
        o.append(f'<line x1="{X(t):.1f}" y1="{Y(0):.1f}" x2="{X(t):.1f}" y2="{Y(1):.1f}" class="grid"/>')
        o.append(f'<line x1="{X(0):.1f}" y1="{Y(t):.1f}" x2="{X(1):.1f}" y2="{Y(t):.1f}" class="grid"/>')
        o.append(f'<text x="{X(t):.1f}" y="{Y(0)+18:.1f}" class="tick mid">{t:g}</text>')
        o.append(f'<text x="{X(0)-9:.1f}" y="{Y(t)+4:.1f}" class="tick end">{t:g}</text>')
    o.append('</g>')
    o.append(f'<line x1="{X(0):.1f}" y1="{Y(0):.1f}" x2="{X(1):.1f}" y2="{Y(1):.1f}" class="diag"/>')
    o.append(f'<text x="{X(.5):.1f}" y="{Y(0)+40:.1f}" class="axlab mid">False-positive rate</text>')
    o.append(f'<text transform="translate({X(0)-40:.1f},{Y(.5):.1f}) rotate(-90)" class="axlab mid">True-positive rate</text>')
    o.append(f'<text x="{X(band)+7:.1f}" y="{Y(1)+15:.1f}" class="reflab">FPR &#8804; 0.10</text>')
    # legend sits clear of the plot, to its right, anchored at each curve's height at FPR=1
    lx = X(1) + 22
    for i, (nm, pts, cls) in enumerate(curves):
        d = " ".join(f'{"M" if j==0 else "L"}{X(a):.1f},{Y(b):.1f}' for j,(a,b) in enumerate(pts))
        o.append(f'<path d="{d}" class="line {cls}"/>')
        yy = top + 26 + i*26
        o.append(f'<line x1="{lx}" y1="{yy-4}" x2="{lx+22}" y2="{yy-4}" class="line {cls}"/>')
        o.append(f'<text x="{lx+30}" y="{yy}" class="leg">{_esc(nm)}</text>')
    return _svg(h, chr(10).join(o), "ROC curves")

def slope(rows, *, labels=("Concordant half","Adversarial half"), vmin=-0.30, vmax=0.85):
    left, right, top = 118, 206, 44
    H = 260
    h = top + H + 46
    xA, xB = left, W-right
    Y = lambda v: top + (vmax - v)/(vmax-vmin)*H
    o = ['<g class="ax">']
    for v in _ticks(vmin, vmax):
        o.append(f'<line x1="{xA}" y1="{Y(v):.1f}" x2="{xB}" y2="{Y(v):.1f}" class="grid"/>')
        lbl = ('0' if abs(v) < 1e-9 else f'{v:+g}'.replace('-', MINUS))
        o.append(f'<text x="{xA-46}" y="{Y(v)+4:.1f}" class="tick end">{lbl}</text>')
    o.append('</g>')
    o.append(f'<line x1="{xA}" y1="{Y(0):.1f}" x2="{xB}" y2="{Y(0):.1f}" class="ref"/>')
    o.append(f'<text x="{xA}" y="{top-18}" class="axlab mid">{_esc(labels[0])}</text>')
    o.append(f'<text x="{xB}" y="{top-18}" class="axlab mid">{_esc(labels[1])}</text>')
    # de-collide the right-hand labels, each a two-line block
    ends = [Y(r["b"]) for r in rows]
    placed = _declash(ends, 34)
    for r, ytrue, ylab in zip(rows, ends, placed):
        a, b, cls = r["a"], r["b"], r.get("cls","c3")
        o.append(f'<line x1="{xA}" y1="{Y(a):.1f}" x2="{xB}" y2="{ytrue:.1f}" class="slope {cls}"/>')
        o.append(f'<circle cx="{xA}" cy="{Y(a):.1f}" r="4.5" class="dot {cls}"/>')
        o.append(f'<circle cx="{xB}" cy="{ytrue:.1f}" r="4.5" class="dot {cls}"/>')
        # leader line from the point to its label block when they were pushed apart
        if abs(ylab - ytrue) > 2:
            o.append(f'<path d="M{xB+6},{ytrue:.1f} L{xB+14},{ylab-4:.1f}" class="leader"/>')
        o.append(f'<text x="{xB+18}" y="{ylab-3:.1f}" class="leg">{_esc(r["name"])}</text>')
        aa = 0.0 if abs(a) < 5e-4 else a; bb = 0.0 if abs(b) < 5e-4 else b
        va = (f'{aa:+.3f}' if aa else '0.000').replace("-", MINUS)
        vb = (f'{bb:+.3f}' if bb else '0.000').replace("-", MINUS)
        o.append(f'<text x="{xB+18}" y="{ylab+12:.1f}" class="val sm">{va} &#8594; {vb}</text>')
    return _svg(h, chr(10).join(o), "slope chart")

def scatter(groups, *, xlab="phyloP conservation score", ylab="Measured effect (percentile)",
            xmin=-4, xmax=10, notes=()):
    left, bot, top, right = 64, 56, 30, 24
    PW, PH = W-left-right, 300
    h = top + PH + bot
    X = lambda v: left + (v-xmin)/(xmax-xmin)*PW
    Y = lambda v: top + (1-v)*PH
    o = ['<g class="ax">']
    for v in _ticks(xmin, xmax):
        o.append(f'<line x1="{X(v):.1f}" y1="{top}" x2="{X(v):.1f}" y2="{top+PH}" class="grid"/>')
        o.append(f'<text x="{X(v):.1f}" y="{top+PH+18}" class="tick mid">{f"{v:g}".replace("-", MINUS)}</text>')
    for t in (0,.25,.5,.75,1):
        o.append(f'<line x1="{left}" y1="{Y(t):.1f}" x2="{left+PW}" y2="{Y(t):.1f}" class="grid"/>')
        o.append(f'<text x="{left-9}" y="{Y(t)+4:.1f}" class="tick end">{t:.2f}</text>')
    o.append('</g>')
    o.append(f'<text x="{left+PW/2:.1f}" y="{top+PH+42}" class="axlab mid">{_esc(xlab)}</text>')
    o.append(f'<text transform="translate({left-44},{top+PH/2:.1f}) rotate(-90)" class="axlab mid">{_esc(ylab)}</text>')
    for nm, pts, cls in groups:
        for a,b in pts:
            a = max(min(a,xmax),xmin)
            o.append(f'<circle cx="{X(a):.0f}" cy="{Y(b):.0f}" r="2.6" class="pt {cls}"/>')
    # in-plot annotations instead of a legend, placed in the empty mid-band
    for tx, ty, anchor, cls, line1, line2 in notes:
        a = {"start":"", "mid":" mid", "end":" end"}[anchor]
        o.append(f'<text x="{X(tx):.1f}" y="{Y(ty):.1f}" class="note {cls}{a}">{_esc(line1)}</text>')
        o.append(f'<text x="{X(tx):.1f}" y="{Y(ty)+15:.1f}" class="note sub{a}">{_esc(line2)}</text>')
    return _svg(h, chr(10).join(o), "quadrant scatter")
