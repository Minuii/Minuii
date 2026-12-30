"""Draws the pixel-art spinning Earth from real NASA imagery: python make_globe.py  (needs numpy, pillow)
nasa/earth.jpg   Blue Marble with ocean depth (NASA Earth Observatory, via NASA GIBS)
nasa/clouds.jpg  Suomi NPP / VIIRS true colour, 20 March 2024 (NASA GIBS); only its clouds are used
nasa/moon.jpg    LRO camera colour map (NASA's Scientific Visualization Studio, CGI Moon Kit)"""
import numpy as np
from PIL import Image, ImageEnhance
W, H, S, FRAMES, MS = 300, 96, 3, 180, 100
BG, TILT = (11, 12, 34), np.radians(23.4)
BAYER = np.array([[0,8,2,10],[12,4,14,6],[3,11,1,9],[15,7,13,5]]) / 16
LIGHT = np.array([-.62, -.38, .69]); LIGHT /= np.linalg.norm(LIGHT)
load = lambda n: Image.open(f'nasa/{n}.jpg').convert('RGB').resize((1024, 512), Image.LANCZOS)

def flatten(im, n):               # reduce a map to n flat colours
    p = im.quantize(n, dither=0); pal = np.array(p.getpalette()[:n*3], float).reshape(-1, 3)
    return pal
def earth_map():
    e = ImageEnhance.Brightness(ImageEnhance.Color(load('earth')).enhance(1.45)).enhance(1.5)
    c = np.array(load('clouds'), float); base = np.array(load('earth'), float)
    white = c.min(-1) - .9*(c.max(-1)-c.min(-1)) - .55*base.mean(-1)
    a = np.clip((white-125)/75, 0, .92)
    lat = np.abs(np.linspace(90, -90, 512))[:, None]; a = a*np.clip((62-lat)/14, 0, 1)
    m = np.array(e, float); return m*(1-a[..., None]) + np.array([244, 247, 255])*a[..., None]
def moon_map(): return np.clip((np.array(load('moon').convert('L').convert('RGB'), float)-45)*1.2, 0, 255)*[.96, .97, 1.06]

def sphere(img, tex, pal, cx, cy, r, lon0, tilt):
    x0, y0, n = int(cx-r-1), int(cy-r-1), int(2*r+4); ys, xs = np.mgrid[y0:y0+n, x0:x0+n]
    acc = np.zeros((n, n, 3)); cnt = np.zeros((n, n))
    for ox in (.17, .5, .83):     # average several map samples per pixel, so nothing flickers
        for oy in (.17, .5, .83):
            X, Y = (xs+ox-cx)/r, (ys+oy-cy)/r; q = X*X+Y*Y; ok = q < 1; Z = np.sqrt(np.clip(1-q, 0, 1))
            a, b = X*np.cos(tilt)+Y*np.sin(tilt), -X*np.sin(tilt)+Y*np.cos(tilt)
            u = ((np.arctan2(a, Z)+lon0)/(2*np.pi)+.5) % 1; v = np.arcsin(np.clip(b, -1, 1))/np.pi+.5
            acc += tex[np.minimum((v*512).astype(int), 511), (u*1024).astype(int) % 1024]*ok[..., None]; cnt += ok
    X, Y = (xs+.5-cx)/r, (ys+.5-cy)/r; m = (X*X+Y*Y <= 1) & (cnt > 0); Z = np.sqrt(np.clip(1-X*X-Y*Y, 0, 1))
    col = acc/np.maximum(cnt, 1)[..., None]
    col = pal[((col[:, :, None]-pal)**2).sum(-1).argmin(-1)]
    lit = X*LIGHT[0]+Y*LIGHT[1]+Z*LIGHT[2]
    s = np.clip(np.floor((lit*1.2+.3)*3+BAYER[ys % 4, xs % 4]), 0, 3).astype(int)
    col = col*np.array([.2, .5, .8, 1])[s][..., None] + np.array([8, 8, 28])*(1-s/3)[..., None]
    img[ys[m], xs[m]] = np.clip(col[m], 0, 255)

r = np.random.default_rng(11); STARS = [(r.integers(W), r.integers(H), r.random(), r.random() < .12) for _ in range(110)]
def frame(t):
    img = np.zeros((H, W, 3)); img[:] = BG
    for x, y, ph, big in STARS:
        tw = np.sin(2*np.pi*(t*3+ph)); img[y, x] = (190, 196, 235) if tw > .3 else (110, 116, 170) if tw > -.6 else (62, 66, 112)
        if big and tw > .3:
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                if 0 <= x+dx < W and 0 <= y+dy < H: img[y+dy, x+dx] = (62, 66, 112)
    cx, cy, th = W/2, H/2, 2*np.pi*t
    # the Moon keeps its near side towards Earth, as the real one does
    moon = lambda: sphere(img, MOON, MPAL, cx-80*np.cos(th), cy+19*np.sin(th)+7*np.cos(th), 8+1.2*np.sin(th), 1.5*np.pi-th, .1)
    if np.sin(th) < 0: moon()
    ys, xs = np.mgrid[0:H, 0:W]; d = np.hypot(xs+.5-cx+1, ys+.5-cy+1)
    img[(d < 42.5) & (BAYER[ys % 4, xs % 4] < .45)] = (36, 66, 128)
    sphere(img, EARTH, EPAL, cx, cy, 40, -th, TILT)
    if np.sin(th) >= 0: moon()
    return img.astype(np.uint8)

EARTH, MOON = earth_map(), moon_map()
# separate palettes for sea, land and cloud, so the greens and deserts survive
_p = EARTH.reshape(-1, 3); _w = _p.min(-1) > 150; _s = ~_w & (_p[:, 2] > _p[:, 0]*1.1) & (_p[:, 2] > _p[:, 1])
_f = lambda q, n: flatten(Image.fromarray(q[:len(q)//512*512].reshape(-1, 512, 3).astype(np.uint8)), n)
EPAL = np.concatenate([_f(_p[_s], 8), _f(_p[~_w & ~_s], 14), _f(_p[_w], 4)]); MPAL = flatten(Image.fromarray(np.clip(MOON, 0, 255).astype(np.uint8)), 7)
if __name__ == '__main__':
    fr = [frame(i/FRAMES) for i in range(FRAMES)]; al = Image.fromarray(np.concatenate(fr)); n = len(al.getcolors(1 << 24))
    pal = al.quantize(min(n, 255), dither=0); out = [Image.fromarray(f).quantize(palette=pal, dither=0).resize((W*S, H*S), 0) for f in fr]
    out[0].save('assets/earth.gif', save_all=True, append_images=out[1:], duration=MS, loop=0, optimize=False); print(n, 'colours')
