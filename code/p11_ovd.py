"""
Phase 11 W7 - open-vocabulary detection (OVD), light re-implementations on ONE small detector and one synthetic data set, S-train.
Data: 192x192 images with 2-6 coloured shapes (8 colours x 6 shapes = 48 categories). 32 BASE categories have boxes in training; objects of the 16 NOVEL
categories (new colour-shape pairs) appear in the training images WITHOUT any label. Extra supervision a method may use, as in its paper: frozen public CLIP
ViT-B/32, class-agnostic proposals (simulated: jittered object boxes + random background boxes), image captions (list of the categories present),
1,500 single-object images with an image-level label.
value = AP50 of the 16 novel categories on 500 fixed images. Reference = the TRUE boxes with a random category; pass >= reference + 0.20.
Common part: small convolutional detector from scratch (stride 8), centre heat map (proposals without a base label are ignored), box, 512-D region embedding
compared with CLIP text embeddings. Loss rule: last-10% <= 0.8 x first-10% (per phase for methods with several phases: mean of the relative curves).
Usage: p11_ovd.py --model prep|<name> --name NAME [--minutes 9]
"""
import argparse
import copy
import math
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment as hung
import p2common as P

CK = "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"; FAKE = os.environ.get("P11_FAKE") == "1"; S, G, ST, NP = 192, 24, 8, 8
COL = ["red", "green", "blue", "yellow", "purple", "orange", "white", "black"]; SHP = ["circle", "square", "triangle", "star", "cross", "heart"]
RGB = torch.tensor([[.85, .1, .1], [.1, .65, .2], [.1, .25, .9], [.95, .85, .1], [.5, .1, .7], [1., .5, .05], [.97, .97, .97], [.04, .04, .04]])
NAMES = [f"{c} {s}" for c in COL for s in SHP]; C = 48; NOV = torch.tensor([(c + s) % 3 == 0 for c in range(8) for s in range(6)]); BASE = (~NOV).nonzero()[:, 0]; NV = NOV.nonzero()[:, 0]
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------- data
def mask(k, u, v):                              # k B; u,v B,h,w in -1..1 (v down)
    r = (u ** 2 + v ** 2).sqrt(); a = torch.atan2(u, -v); m = [r < .95, torch.maximum(u.abs(), v.abs()) < .85, (v < .85) & (v > 1.75 * u.abs() - .95), r < .42 + .53 * (1 - ((a * 5 / math.pi + 1) % 2 - 1).abs()) ** 1.3, ((u.abs() < .3) | (v.abs() < .3)) & (torch.maximum(u.abs(), v.abs()) < .95), ((1.25 * u) ** 2 + (-1.15 * v + .15) ** 2 - .75) ** 3 - (1.25 * u) ** 2 * (-1.15 * v + .15) ** 3 < 0]; return torch.stack(m, 1).gather(1, k.view(-1, 1, 1, 1).expand(-1, 1, *u.shape[1:]))[:, 0]


def make(B, g, single=False):                   # x B,3,S,S uint8 ; box B,6,4 xyxy ; lab B,6 (-1 = none)
    r = lambda *s: torch.rand(*s, generator=g, device=dev); x = F.interpolate(r(B, 3, 6, 6), size=(S, S), mode="bilinear") * .35 + .35 + (F.interpolate(r(B, 1, 48, 48), size=(S, S)) - .5) * .12; n = torch.ones(B, device=dev) if single else (r(B) * 5).long() + 2; cell = r(B, 9).argsort(1)[:, :6]; sz = r(B, 6) * 32 + 28; cx = (cell % 3) * 64 + 32 + (r(B, 6) - .5) * (64 - sz) * .9; cy = (cell // 3) * 64 + 32 + (r(B, 6) - .5) * (64 - sz) * .9
    if single:
        sz[:, 0] = r(B) * 70 + 70; cx[:, 0], cy[:, 0] = 96 + (r(B) - .5) * 40, 96 + (r(B) - .5) * 40
    lab = (r(B, 6) * C).long(); lab[torch.arange(6, device=dev)[None] >= n[:, None]] = -1; a = (r(B, 6) - .5) * .5; yy, xx = torch.meshgrid(torch.arange(S, device=dev) + .5, torch.arange(S, device=dev) + .5, indexing="ij"); box = torch.zeros(B, 6, 4, device=dev)
    for i in range(6):
        u, v = (xx - cx[:, i, None, None]) / sz[:, i, None, None] * 2, (yy - cy[:, i, None, None]) / sz[:, i, None, None] * 2; c, s = a[:, i, None, None].cos(), a[:, i, None, None].sin(); l = lab[:, i].clamp(min=0); m = mask(l % 6, c * u + s * v, c * v - s * u) & (lab[:, i] >= 0)[:, None, None]; col = RGB.to(dev)[l // 6] * (.88 + .12 * r(B, 1)); x = torch.where(m[:, None], col[..., None, None], x); q, w = m.any(1), m.any(2); f = lambda z: (z.float().argmax(1), S - z.flip(1).float().argmax(1)); (x0, x1), (y0, y1) = f(q), f(w); box[:, i] = torch.stack([x0, y0, x1, y1], 1).float() * (lab[:, i] >= 0)[:, None]
    return ((x + torch.randn(x.shape, generator=g, device=dev) * .02).clamp(0, 1) * 255).byte(), box, lab


def proposals(box, lab, g):                     # 6 jittered object boxes + 2 random boxes; valid flags
    B = len(box); r = lambda *s: torch.rand(*s, generator=g, device=dev); w = (box[..., 2:] - box[..., :2]); j = torch.cat([box[..., :2] + (r(B, 6, 2) - .5) * .16 * w, box[..., 2:] + (r(B, 6, 2) - .5) * .16 * w], -1); c, z = r(B, 2, 2) * 150 + 21, r(B, 2, 2) * 20 + 14; b = torch.cat([c - z, c + z], -1); return torch.cat([j, b], 1).clamp(0, S), torch.cat([lab >= 0, torch.ones(B, 2, dtype=torch.bool, device=dev)], 1)


# ---------------------------------------------------------------- CLIP (frozen)
class Clip(nn.Module):
    TM = ["a photo of a {}.", "a drawing of a {}.", "a {} on a grey background.", "the {} in the scene."]

    def __init__(s):
        super().__init__()
        if FAKE:                                # code check without the weights: compositional random vectors
            g = torch.Generator().manual_seed(0); s.c, s.h = torch.randn(8, 512, generator=g).to(dev), torch.randn(6, 512, generator=g).to(dev); s.w = nn.Parameter(torch.zeros(512, device=dev)); return
        from transformers import AutoTokenizer, CLIPModel
        s.m = CLIPModel.from_pretrained(CK).to(dev).eval().requires_grad_(False); s.t = AutoTokenizer.from_pretrained(CK)

    def text(s, sent, ctx=None):                # ctx: B,m,512 vectors that replace the placeholder tokens "x"
        t = s.t(sent, padding=True, return_tensors="pt").to(dev); hook = None
        if ctx is not None:
            X = s.t("x")["input_ids"][1]; k = t["input_ids"] == X; hook = s.m.text_model.embeddings.token_embedding.register_forward_hook(lambda m, i, o: o.masked_scatter(k[..., None], ctx.to(o.dtype)))
        try:
            return F.normalize(s.m.text_projection(s.m.text_model(**t).pooler_output).float(), dim=-1)
        finally:
            if hook is not None:
                hook.remove()

    @torch.no_grad()
    def names(s):
        if FAKE:
            return F.normalize((s.c[:, None] + s.h[None]).flatten(0, 1), dim=-1)
        return F.normalize(sum(s.text([t.format(n) for n in NAMES]) for t in s.TM), dim=-1)

    def prompt(s, ctx, ids):                    # learned context (m,512) in front of the category names -> text embeddings
        return F.normalize(s.names()[ids] + ctx.mean(0) * .1, dim=-1) if FAKE else s.text([" ".join(["x"] * len(ctx)) + " " + NAMES[i] + "." for i in ids.tolist()], ctx[None].expand(len(ids), -1, -1))

    def words(s, w):                            # w B,m,512 pseudo words of a bag of regions
        return F.normalize(w.mean(1), dim=-1) if FAKE else s.text(["a photo of " + " ".join(["x"] * w.shape[1]) + "."] * len(w), w)

    def crops(s, x, idx, b, enl=1.2, grad=False, lab=None):  # x uint8 images, idx n, b n,4 -> normalised embeddings of enlarged square crops
        if FAKE:
            l = lab.clamp(min=0); return F.normalize(F.normalize(s.c[l // 6] + s.h[l % 6], dim=-1) * (lab >= 0)[:, None] + torch.randn(len(b), 512, device=dev) * .03 + s.w, dim=-1)
        c, h = (b[:, :2] + b[:, 2:]) / 2, (b[:, 2:] - b[:, :2]).amax(1).clamp(min=8) / 2 * enl; a = torch.linspace(-1, 1, 224, device=dev); yy, xx = torch.meshgrid(a, a, indexing="ij"); o = []; mu, sd = torch.tensor([.4815, .4578, .4082], device=dev).view(1, 3, 1, 1), torch.tensor([.2686, .2613, .2758], device=dev).view(1, 3, 1, 1)
        for i in torch.arange(len(b), device=dev).split(200):
            q = (c[i, None, None] + torch.stack([xx, yy], -1) * h[i, None, None, None]) * 2 / S - 1; y = (F.grid_sample(x[idx[i]].float() / 255, q, padding_mode="border", align_corners=False) - mu) / sd
            with torch.set_grad_enabled(grad), torch.autocast(dev.type, dtype=torch.bfloat16):
                e = s.m.visual_projection(s.m.vision_model(pixel_values=y).pooler_output)
            o.append(F.normalize(e.float(), dim=-1))
        return torch.cat(o)

    def tune(s):                                # the few visual parameters that DAT adapts (layer norms and the projection, < 0.8 M)
        if FAKE:
            return [s.w]
        p = [p for n, p in s.m.named_parameters() if (n.startswith("vision_model") and "norm" in n) or n.startswith("visual_projection")]
        for q in p:
            q.requires_grad_(True)
        return p


def data(n, clip):
    f = P.DATA / f"p11_ovd_{'fake_' if FAKE else ''}{n}.pt"
    if not f.exists():
        g = torch.Generator(dev).manual_seed(777); x, b, l = map(torch.cat, zip(*[make(100, g) for _ in range(n // 100)])); p, v = proposals(b, l, g); N = len(x); i = torch.arange(N, device=dev)[:, None].expand(-1, NP).flatten(); pl = torch.cat([l, torch.full((N, 2), -1, device=dev)], 1).flatten(); E = clip.crops(x, i, p.flatten(0, 1), lab=pl).view(N, NP, 512); Eo = clip.crops(x, i, p.flatten(0, 1), 1.6, lab=pl).view(N, NP, 512); full = torch.tensor([[0., 0, S, S]], device=dev).expand(N, -1); fl = l[:, 0]; Eg = clip.crops(x, i[::NP], full, 1., lab=fl)
        q = torch.tensor([[0., 0, 96, 96], [96, 0, 192, 96], [0, 96, 96, 192], [96, 96, 192, 192]], device=dev); Eb = clip.crops(x, torch.arange(N, device=dev).repeat_interleave(4), q.repeat(N, 1), 1., lab=fl.repeat_interleave(4)).view(N, 4, 512); u = torch.stack([torch.cat([torch.minimum(p[:, a, :2], p[:, c, :2]), torch.maximum(p[:, a, 2:], p[:, c, 2:])], 1) for a, c in ((0, 1), (0, 2), (1, 2))], 1); Eu = clip.crops(x, torch.arange(N, device=dev).repeat_interleave(3), u.flatten(0, 1), 1.05, lab=l[:, :1].expand(-1, 3).flatten()).view(N, 3, 512)
        w = [make(100, g, True) for _ in range(max(1, n * 3 // 8 // 100))]; wx, wb, wl = map(torch.cat, zip(*w)); T = [make(100, torch.Generator(dev).manual_seed(12345 + k)) for k in range(max(1, min(5, n // 100)))]; h = lambda v: v.half() if v.is_floating_point() else v; D = dict(x=x, b=b, l=l, p=p, v=v, E=h(E), Eo=h(Eo), Eg=h(Eg), Eb=h(Eb), Eu=h(Eu), wx=wx, wl=wl[:, 0], T=clip.names(), tx=torch.cat([t[0] for t in T]), tb=torch.cat([t[1] for t in T]), tl=torch.cat([t[2] for t in T])); t = f.with_suffix(f".{os.getpid()}"); torch.save({k: v.cpu() for k, v in D.items()}, t); os.replace(t, f)
    return {k: v.to(dev) for k, v in torch.load(f).items()}


# ---------------------------------------------------------------- detector
def cbr(i, o, st=1, k=3):
    return nn.Sequential(nn.Conv2d(i, o, k, st, k // 2, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class Rb(nn.Module):
    def __init__(s, c):
        super().__init__(); s.f = nn.Sequential(cbr(c, c), nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c))

    def forward(s, x):
        return F.relu(x + s.f(x))


def iou(a, b):                                  # ...,n,4  ...,m,4
    l, r = torch.maximum(a[..., :, None, :2], b[..., None, :, :2]), torch.minimum(a[..., :, None, 2:], b[..., None, :, 2:]); w = (r - l).clamp(min=0).prod(-1); A = lambda x: (x[..., 2:] - x[..., :2]).clamp(min=0).prod(-1); return w / (A(a)[..., :, None] + A(b)[..., None, :] - w + 1e-6)


def giou_l(a, b):                               # paired boxes: IoU loss + L1
    l, r = torch.maximum(a[:, :2], b[:, :2]), torch.minimum(a[:, 2:], b[:, 2:]); w = (r - l).clamp(min=0).prod(1); A = lambda x: (x[:, 2:] - x[:, :2]).clamp(min=0).prod(1); return (1 - w / (A(a) + A(b) - w + 1e-6)).mean() + (a - b).abs().mean() / 16


class Det(nn.Module):                           # common dense detector; methods override the text matrix, the losses and the scoring
    phases, bs = (1.,), 32

    def __init__(s, D, clip, d=128):
        super().__init__(); s.D = {"T": D["T"].float()}; s.clip = [clip]; s.b = nn.Sequential(cbr(3, 32, 2), Rb(32), cbr(32, 64, 2), Rb(64), Rb(64), cbr(64, d, 2), Rb(d), Rb(d)); s.dn, s.up = nn.Sequential(cbr(d, 2 * d, 2), Rb(2 * d), Rb(2 * d)), cbr(2 * d, d); s.f = Rb(d); s.h, s.bx, s.e = nn.Sequential(cbr(d, d), nn.Conv2d(d, 1, 1)), nn.Sequential(cbr(d, d), nn.Conv2d(d, 4, 1)), nn.Sequential(cbr(d, 256), nn.Conv2d(256, 512, 1)); nn.init.constant_(s.h[1].bias, -3.); s.tau = nn.Parameter(torch.tensor(3.)); s.d = d; a = (torch.arange(G, device=dev) + .5) * ST; s.gx = torch.stack(torch.meshgrid(a, a, indexing="xy")); s.build()

    def build(s):
        pass

    def T(s):                                   # 48 x 512 category embeddings
        return s.D["T"]

    def feat(s, x):
        f = s.b((x.float() / 255 - .5) * 4); return s.f(f + F.interpolate(s.up(s.dn(f)), scale_factor=2))

    def maps(s, x):
        f = s.feat(x); r = F.softplus(s.bx(f)) * 16; return f, s.h(f)[:, 0], torch.cat([s.gx - r[:, :2], s.gx + r[:, 2:]], 1), s.e(f)

    def at(s, m, b):                            # B,C,G,G sampled at box centres B,n,4 -> B,n,C
        c = (b[..., :2] + b[..., 2:]) / S - 1; return F.grid_sample(m, c[:, :, None], align_corners=False)[..., 0].transpose(1, 2)

    def cos(s, e, T):
        return F.normalize(e.float(), dim=-1) @ T.t() * s.tau.exp().clamp(max=100)

    def heat(s, h, b, on, ign):                 # b B,n,4 boxes; on = positives; ign = regions without a loss
        c = (b[..., :2] + b[..., 2:]) / 2; w = (b[..., 2:] - b[..., :2]).amin(-1).clamp(min=8); d = ((s.gx[None, None] - c[..., None, None]) ** 2).sum(2); t = (torch.exp(-d / (2 * (w * .15)[..., None, None] ** 2)) * on[..., None, None]).amax(1); ps = t > .75; q = d.masked_fill(~on[..., None, None], 1e9).flatten(2).argmin(2); ps = ps.flatten(1).scatter(1, q, ps.flatten(1).gather(1, q) | on).view_as(ps); m = ((d < (w * .6)[..., None, None] ** 2) & ign[..., None, None]).any(1) & ~ps; p = h.float().sigmoid().clamp(1e-5, 1 - 1e-5); return -(torch.where(ps, (1 - p) ** 2 * p.log(), (1 - t) ** 4 * p ** 2 * (1 - p).log()) * ~m).sum() / on.sum().clamp(min=1)

    def basel(s, b, o, T, ids, extra=None):     # detection loss on labelled boxes (base; optionally pseudo-labelled proposals)
        f, h, bx, e = o; lab = b["l"]; on = (lab >= 0) & ~NOV.to(dev)[lab.clamp(min=0)]; box = b["b"]
        if extra is not None:
            box, lab, on = torch.cat([box, b["p"]], 1), torch.cat([lab, extra], 1), torch.cat([on, extra >= 0], 1)
        ign = torch.cat([torch.zeros_like(on), b["v"]], 1); l = s.heat(h, torch.cat([box, b["p"]], 1), torch.cat([on, torch.zeros_like(b["v"])], 1), ign); pb = s.at(bx, box)[on]; l = l + 2 * giou_l(pb.float(), box[on]); mp = torch.full((C,), -1, device=dev); mp[ids] = torch.arange(len(ids), device=dev); return l + F.cross_entropy(s.cos(s.at(e, box)[on], T), mp[lab[on]])

    def loss(s, b, ph):
        return s.basel(b, s.maps(b["x"]), s.T()[BASE], BASE)

    def score(s, x, e, box):                    # region embeddings n,512 (image index not needed) -> class probabilities n,48
        return s.cos(e, s.T()).softmax(-1)

    def raw(s, x):                              # top 20 peaks of an image batch: score B,20 ; box B,20,4 ; emb B,20,512
        f, h, bx, e = s.maps(x); p = h.float().sigmoid(); p = p * (p == F.max_pool2d(p[:, None], 3, 1, 1)[:, 0]); v, i = p.flatten(1).topk(20, 1); g = lambda m: m.flatten(2).transpose(1, 2).gather(1, i[..., None].expand(-1, -1, m.shape[1])); return v, g(bx).float(), g(e).float()

    def detect(s, x, lab=None):
        v, b, e = s.raw(x); B = len(x); pr = s.score(x, e.flatten(0, 1), b.flatten(0, 1)).view(B, 20, C); return v[..., None].sqrt() * pr, b


def nms_ap(det, tb, tl, cls):                   # det: list of (scores B,n,48 ; boxes B,n,4); 11-point AP50 per class
    P_ = torch.cat([d[0] for d in det]).float(); B_ = torch.cat([d[1] for d in det]).float(); N, n = P_.shape[:2]; I = iou(B_, B_); O = iou(B_, tb); im = torch.arange(N, device=dev)[:, None].expand(-1, n); out = []
    for c in cls.tolist():
        p = P_[..., c].clone(); o = p.argsort(1, descending=True); keep = torch.zeros_like(p, dtype=torch.bool); sup = torch.zeros_like(keep)
        for k in range(min(n, 8)):              # per image and class: greedy suppression among the 8 best boxes
            j = o[:, k:k + 1]; ok = ~sup.gather(1, j); keep.scatter_(1, j, ok); sup |= (I.gather(1, j[..., None].expand(-1, -1, n))[:, 0] > .5) & ok
        keep &= p > .01; sc, ii = p[keep], im[keep]; ov = O[keep]; z = sc.argsort(descending=True).cpu().numpy(); g = (tl == c).cpu().numpy(); ov = np.where(g[ii.cpu().numpy()], ov.cpu().numpy(), 0.); ii = ii.cpu().numpy(); used = np.zeros_like(g); tp = np.zeros(len(z))
        for r, q in enumerate(z):
            a = np.where(used[ii[q]], 0, ov[q]); j = a.argmax()
            if a[j] >= .5:
                used[ii[q], j] = True; tp[r] = 1
        if g.sum() == 0:
            continue
        if len(z) == 0:
            out.append(0.); continue
        t = np.cumsum(tp); rc, pr = t / g.sum(), t / np.arange(1, len(t) + 1); out.append(float(np.mean([pr[rc >= q].max() if (rc >= q).any() else 0 for q in np.linspace(0, 1, 11)])))
    return float(np.mean(out))


# ---------------------------------------------------------------- distillation methods
def l1n(a, b):
    return (F.normalize(a.float(), dim=-1) - b.float()).abs().sum(-1)


class ViLD(Det):                                # region embeddings of class-agnostic proposals follow the CLIP image embeddings
    def loss(s, b, ph):
        o = s.maps(b["x"]); return s.basel(b, o, s.T()[BASE], BASE) + .3 * l1n(s.at(o[3], b["p"]), b["E"])[b["v"]].mean()


class HierKD(Det):                              # instance-level distillation + global-level: caption words collect image regions by attention, contrast across images
    def build(s):
        s.q = nn.Linear(512, 512)

    def loss(s, b, ph):
        o = s.maps(b["x"]); e = F.normalize(o[3].float().flatten(2).transpose(1, 2), dim=-1); T = s.T(); w = torch.zeros(len(e), C + 1, device=dev).scatter_(1, torch.where(b["l"] < 0, C, b["l"]), 1.)[:, :C]; a = torch.einsum("cd,bnd->bcn", F.normalize(s.q(T), dim=-1), e) * 20; v = F.normalize(torch.einsum("bcn,bnd->bcd", a.softmax(-1), e), dim=-1); g = torch.einsum("bcd,cd->bc", v, T); L = torch.einsum("jc,bc->jb", w, g) / w.sum(1, keepdim=True) * 20; y = torch.arange(len(e), device=dev); return s.basel(b, o, T[BASE], BASE) + .3 * l1n(s.at(o[3], b["p"]), b["E"])[b["v"]].mean() + .5 * (F.cross_entropy(L, y) + F.cross_entropy(L.t(), y)) / 2


class OADP(Det):                                # distillation pyramid: whole image, 2x2 blocks, objects; object crops adaptively enlarged (two scales averaged)
    def build(s):
        s.g, s.bl = nn.Linear(s.d, 512), nn.Conv2d(s.d, 512, 1)

    def loss(s, b, ph):
        o = s.maps(b["x"]); t = F.normalize(b["E"].float() + b["Eo"].float(), dim=-1); k = s.bl(F.adaptive_avg_pool2d(o[0], 2)).flatten(2).transpose(1, 2); return s.basel(b, o, s.T()[BASE], BASE) + .3 * l1n(s.at(o[3], b["p"]), t)[b["v"]].mean() + .1 * l1n(s.g(o[0].mean((2, 3))), b["Eg"]).mean() + .1 * l1n(k, b["Eb"]).mean()


class BARON(Det):                               # bag of regions: two region embeddings become pseudo words, the text encoder's sentence matches CLIP's image embedding of the bag
    bs = 24

    def build(s):
        s.w = nn.Linear(512, 4 * 512)

    def loss(s, b, ph):
        o = s.maps(b["x"]); r = s.at(o[3], b["p"]).float(); k = torch.tensor([[0, 1], [0, 2], [1, 2]], device=dev); ok = b["v"][:, k].all(2); w = (s.w(F.normalize(r, dim=-1)) * .02).view(len(r), NP, 4, 512); g = torch.stack([w[:, i].flatten(1, 2) for i in k], 1)[ok]; t = s.clip[0].words(g); L = t @ b["Eu"].float()[ok].t() * 30; y = torch.arange(len(t), device=dev); return s.basel(b, o, s.T()[BASE], BASE) + .5 * (F.cross_entropy(L, y) + F.cross_entropy(L.t(), y)) / 2 + .15 * l1n(r, b["E"])[b["v"]].mean()


# ---------------------------------------------------------------- pseudo labels, image-level labels, captions
def teach(s, b, th):                            # CLIP labels of proposals: novel category with probability > th, else -1
    q = (b["E"].float() @ s.D["T"].t() * 100).softmax(-1); v, i = q.max(-1); return torch.where((v > th) & NOV.to(dev)[i] & b["v"], i, -1)


class VLPLM(Det):                               # pseudo boxes and labels of novel categories from the vision-language model train the detector
    def loss(s, b, ph):
        return s.basel(b, s.maps(b["x"]), s.T(), torch.arange(C, device=dev), teach(s, b, .6))


class RegionCLIP(Det):                          # phase 1: regions matched to concepts by the CLIP teacher (contrast + distillation); phase 2: detector on base boxes
    phases = (.4, .6)

    def params(s, ph):
        return [{"params": [p for n, p in s.named_parameters() if not n.startswith("e.")], "lr": 1e-3}, {"params": list(s.e.parameters()), "lr": 1e-3 if ph == 0 else 1e-4}]

    def loss(s, b, ph):
        o = s.maps(b["x"])
        if ph:
            return s.basel(b, o, s.T()[BASE], BASE)
        v = b["v"]; q = (b["E"].float()[v] @ s.T().t() * 100).softmax(-1); L = s.cos(s.at(o[3], b["p"])[v], s.T()); return F.cross_entropy(L, q.argmax(-1)) + F.kl_div(L.log_softmax(-1), q, reduction="batchmean")


class OVRCNN(Det):                              # phase 1: grounding loss between image grid and caption words; phase 2: base boxes with the visual-semantic layer almost fixed
    phases, params = (.45, .55), RegionCLIP.params

    def loss(s, b, ph):
        o = s.maps(b["x"])
        if ph:
            return s.basel(b, o, s.T()[BASE], BASE)
        e = F.normalize(o[3].float().flatten(2).transpose(1, 2), dim=-1); T = s.T(); w = torch.zeros(len(e), C + 1, device=dev).scatter_(1, torch.where(b["l"] < 0, C, b["l"]), 1.)[:, :C]; a = torch.einsum("cd,bnd->bcn", T, e); g = ((a * 15).softmax(-1) * a).sum(-1); L = torch.einsum("jc,bc->jb", w, g) / w.sum(1, keepdim=True) * 20; y = torch.arange(len(e), device=dev); return F.cross_entropy(L, y) + F.cross_entropy(L.t(), y) + F.binary_cross_entropy_with_logits((g - .3) * 15, w)


class VLDet(Det):                               # caption words and proposals of an image are matched as two sets (Hungarian), matched pairs train the classifier
    def loss(s, b, ph):
        o = s.maps(b["x"]); r = s.at(o[3], b["p"]); L = s.cos(r.flatten(0, 1), s.T()).view(len(r), NP, C); l = s.basel(b, o, s.T()[BASE], BASE); i_, j_, c_ = [], [], []
        with torch.no_grad():
            Q = L.float().log_softmax(-1).cpu().numpy(); lab, v = b["l"].cpu().numpy(), b["v"].cpu().numpy()
        for k in range(len(r)):
            w = np.unique(lab[k][lab[k] >= 0]); p = v[k].nonzero()[0]; a, z = hung(-Q[k][p][:, w]); i_ += [k] * len(a); j_ += p[a].tolist(); c_ += w[z].tolist()
        return l + F.cross_entropy(L[i_, j_], torch.tensor(c_, device=dev))


class Detic(Det):                               # images with only an image-level label: the label supervises the largest proposal
    def weak(s, b, T):
        o = s.maps(b["wx"]); r = o[2].flatten(2).transpose(1, 2).detach(); a = ((r[..., 2:].clamp(max=S) - r[..., :2].clamp(min=0)).clamp(min=0)).prod(-1); k = (a * (o[1].flatten(1).sigmoid() > .1) + a * 1e-3).argmax(1); e = o[3].flatten(2).transpose(1, 2)[torch.arange(len(k), device=dev), k]; return F.cross_entropy(s.cos(e, T), b["wl"])

    def loss(s, b, ph):
        return s.basel(b, s.maps(b["x"]), s.T(), torch.arange(C, device=dev)) + .5 * s.weak(b, s.T())


# ---------------------------------------------------------------- prompt learning
class DetPro(Det):                              # phase 1: continuous prompt learned offline on CLIP embeddings of base proposals, background pushed to uniform; phase 2: ViLD with it
    phases, m = (.1, .9), 8

    def build(s):
        s.ctx = nn.Parameter(torch.randn(s.m, 512) * .02); s.TT = None

    def params(s, ph):
        return [{"params": [s.ctx], "lr": 2e-3}] if ph == 0 else [{"params": [p for n, p in s.named_parameters() if n != "ctx"], "lr": 1e-3}]

    def begin(s, ph):
        if ph:
            with torch.no_grad():
                s.TT = s.clip[0].prompt(s.ctx, torch.arange(C, device=dev)).detach()

    def T(s):
        return s.D["T"] if s.TT is None else s.TT

    def pl(s, b, bg=True):
        v = b["v"][:, :6]; l = b["l"]; on = v & ~NOV.to(dev)[l.clamp(min=0)]; t = s.clip[0].prompt(s.ctx, BASE); mp = torch.full((C,), -1, device=dev); mp[BASE] = torch.arange(len(BASE), device=dev); e = b["E"].float(); y = F.cross_entropy(e[:, :6][on] @ t.t() * 50, mp[l[on]]); return y - (.2 * (e[:, 6:].flatten(0, 1) @ t.t() * 50).log_softmax(-1).mean() if bg else 0)

    def loss(s, b, ph):
        if ph == 0:
            return s.pl(b)
        o = s.maps(b["x"]); return s.basel(b, o, s.T()[BASE], BASE) + .3 * l1n(s.at(o[3], b["p"]), b["E"])[b["v"]].mean()


class PromptDet(DetPro):                        # regional prompt learning, then self-training on image-level labelled ("web") images with the detector's own best box
    phases = (.1, .45, .45)

    def loss(s, b, ph):
        if ph == 0:
            return s.pl(b, False)
        l = s.basel(b, s.maps(b["x"]), s.T()[BASE], BASE)
        if ph == 2:
            o = s.maps(b["wx"]); e = o[3].flatten(2).transpose(1, 2)
            with torch.no_grad():
                k = o[1].flatten(1).argmax(1)
            l = l + .5 * F.cross_entropy(s.cos(e[torch.arange(len(k), device=dev), k], s.T()), b["wl"])
        return l


# ---------------------------------------------------------------- detector + CLIP at test time
class CORA(Det):                                # region prompt adapts CLIP's region embedding; localisation conditioned on the pre-matched category text
    phases, pseudo = (.15, .85), False

    def build(s):
        s.rp = nn.Sequential(nn.Linear(512, 128), nn.ReLU(), nn.Linear(128, 512)); nn.init.zeros_(s.rp[2].weight); s.fl = nn.Linear(512, 2 * s.d); s.hc = nn.Sequential(nn.Linear(s.d, s.d), nn.ReLU(), nn.Linear(s.d, 1))

    def params(s, ph):
        return [{"params": list(s.rp.parameters()), "lr": 1e-3}] if ph == 0 else [{"params": [p for n, p in s.named_parameters() if not n.startswith("rp.")], "lr": 1e-3}]

    def reg(s, E):
        return F.normalize(E.float() + s.rp(E.float()), dim=-1)

    def cond(s, f, T):                          # f n,d region features, T n,512 text of the pre-matched category -> object logit
        a, b = s.fl(T * 20).chunk(2, -1); return s.hc(f * (1 + a.tanh()) + b)[:, 0]

    def loss(s, b, ph):
        l = b["l"]; on = (l >= 0) & ~NOV.to(dev)[l.clamp(min=0)]; T = s.T(); mp = torch.full((C,), -1, device=dev); mp[BASE] = torch.arange(len(BASE), device=dev)
        if ph == 0:
            return F.cross_entropy(s.reg(b["E"][:, :6][on]) @ T[BASE].t() * 50, mp[l[on]]) + .3 * l1n(s.reg(b["E"][b["v"]]), b["E"][b["v"]]).mean()
        o = s.maps(b["x"]); ex = None
        if s.pseudo:
            with torch.no_grad():
                q = (s.reg(b["E"].flatten(0, 1)) @ T.t() * 50).softmax(-1).view(len(l), NP, C); v, i = q.max(-1); ex = torch.where((v > .5) & NOV.to(dev)[i] & b["v"], i, -1)
        L = s.basel(b, o, T if ex is not None else T[BASE], torch.arange(C, device=dev) if ex is not None else BASE, ex); f = s.at(o[0], b["p"]); y = torch.zeros(len(l), NP, device=dev); y[:, :6] = on.float(); w = y.bool() | (torch.arange(NP, device=dev)[None] >= 6)
        with torch.no_grad():
            c = (b["E"].float() @ T.t()).argmax(-1)
        return L + F.binary_cross_entropy_with_logits(s.cond(f[w], T[c[w]]).float(), y[w])

    def detect(s, x, lab=None):
        v, b, _ = s.raw(x); B = len(x); f = s.at(s.feat(x), b).flatten(0, 1); idx = torch.arange(B, device=dev).repeat_interleave(20); fl = None
        if FAKE:
            m = iou(b, lab[0]); fl = torch.where(m.amax(-1) > .3, lab[1].gather(1, m.argmax(-1)), -1).flatten()
        E = s.clip[0].crops(x, idx, b.flatten(0, 1).clamp(0, S), lab=fl); q = (s.reg(E) @ s.T().t() * 50).softmax(-1); o = s.cond(f, s.T()[q.argmax(-1)]).float().sigmoid(); return (v.flatten()[:, None].sqrt() * o[:, None].sqrt() * q).view(B, 20, C), b


class CORAPlus(CORA):                           # CORA + detector training on additional pseudo boxes of novel categories
    pseudo = True


class CFM(Det):                                 # cooperative models: closed-set detector for base categories, CLIP names every box, both are combined (no SAM refinement here)
    def crop(s, x, b, lab):
        B = len(x); fl = None
        if FAKE:
            m = iou(b, lab[0]); fl = torch.where(m.amax(-1) > .3, lab[1].gather(1, m.argmax(-1)), -1).flatten()
        return s.clip[0].crops(x, torch.arange(B, device=dev).repeat_interleave(20), b.flatten(0, 1).clamp(0, S), lab=fl)

    def build(s):
        s.cls = nn.Linear(512, len(BASE))

    def loss(s, b, ph):                         # closed-set classifier: no text at all
        o = s.maps(b["x"]); l = s.basel(b, o, s.T()[BASE], BASE); on = (b["l"] >= 0) & ~NOV.to(dev)[b["l"].clamp(min=0)]; mp = torch.full((C,), -1, device=dev); mp[BASE] = torch.arange(len(BASE), device=dev); return l + F.cross_entropy(s.cls(s.at(o[3], b["b"])[on]).float(), mp[b["l"][on]])

    def detect(s, x, lab=None):
        v, b, e = s.raw(x); q = (s.crop(x, b, lab) @ s.T().t() * 100).float().softmax(-1).view(len(x), 20, C); k = torch.zeros_like(q); k[..., BASE] = s.cls(e).float().softmax(-1); n = q[..., NV].sum(-1, keepdim=True); return v[..., None].sqrt() * torch.where(NOV.to(dev), q, (1 - n) * k), b


class DAT(CFM):                                 # the cooperative detector teaches CLIP: its own pseudo-labelled regions tune < 0.8 M visual parameters, then weights are interpolated
    phases = (.6, .4)

    def params(s, ph):
        if ph == 0:
            return [{"params": list(s.parameters()), "lr": 1e-3}]
        s.tp = s.clip[0].tune(); s.w0 = [p.detach().clone() for p in s.tp]; return [{"params": s.tp, "lr": 2e-5}]

    def loss(s, b, ph):
        if ph == 0:
            return super().loss(b, 0)
        n = 6; x, p = b["x"][:n], b["p"][:n]
        with torch.no_grad():                   # region labels: closed-set detector for confident base regions, CLIP's own label for the others
            o = s.maps(x); k = s.cls(s.at(o[3], p)).float().softmax(-1); kv, ki = k.max(-1); q = (b["E"][:n].float() @ s.T().t() * 100).softmax(-1); qv, qi = q.max(-1); y = torch.where((kv > .9) & ~NOV.to(dev)[qi], BASE.to(dev)[ki], torch.where(qv > .6, qi, -1)); m = (y >= 0) & b["v"][:n]
        i = torch.arange(n, device=dev)[:, None].expand(-1, NP)[m]; e = s.clip[0].crops(x, i, p[m], grad=True, lab=torch.cat([b["l"][:n], torch.full((n, 2), -1, device=dev)], 1)[m]); return F.cross_entropy(e @ s.T().t() * 100, y[m], label_smoothing=.05)

    def end(s):
        with torch.no_grad():
            for p, w in zip(s.tp, s.w0):
                p.copy_((p + w) / 2)


# ---------------------------------------------------------------- transformer detectors
class Qd(Det):                                  # proposals from image tokens -> queries -> decoder, set matching
    Q, bs = 12, 24

    def build(s):
        d = s.d; s.pe = nn.Sequential(nn.Linear(2, d), nn.GELU(), nn.Linear(d, d)); L = lambda k: k(d, 4, 3 * d, 0., batch_first=True, norm_first=True, activation="gelu"); s.en = nn.ModuleList(L(nn.TransformerEncoderLayer) for _ in range(2)); s.dc = nn.ModuleList(L(nn.TransformerDecoderLayer) for _ in range(2)); s.tk = nn.Linear(s.d, d); s.ob = nn.ModuleList(nn.Linear(d, 1) for _ in range(2)); s.rb = nn.ModuleList(nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 4)) for _ in range(2)); s.em = nn.Linear(d, 512); s.tt = nn.Linear(512, d); s.ln = nn.LayerNorm(d)
        for r in s.rb:
            nn.init.zeros_(r[2].weight); nn.init.zeros_(r[2].bias)
        for o in s.ob:
            nn.init.constant_(o.bias, -2.)

    def tokens(s, f, T=None):                   # stride-16 tokens, optional text tokens in the same encoder
        z = F.avg_pool2d(f, 2).flatten(2).transpose(1, 2); a = (torch.arange(12, device=dev) + .5) / 6 - 1; p = s.pe(torch.stack(torch.meshgrid(a, a, indexing="xy"), -1).view(-1, 2)); z = s.tk(z) + p; n = z.shape[1]
        if T is not None:
            z = torch.cat([z, s.tt(T * 20).expand(len(z), -1, -1)], 1)
        for l in s.en:
            z = l(z)
        return z[:, :n] + p, z[:, n:]

    def enc_q(s, o):                            # selected dense proposals -> queries with boxes
        f, h, bx, e = o; p = h.float().sigmoid().detach(); p = p * (p == F.max_pool2d(p[:, None], 3, 1, 1)[:, 0]); i = p.flatten(1).topk(s.Q, 1)[1]; g = lambda m: m.flatten(2).transpose(1, 2).gather(1, i[..., None].expand(-1, -1, m.shape[1])); b = g(bx).float().detach(); return s.ln(s.tk(g(f))) + s.pe((b[..., :2] + b[..., 2:]) / S - 1), b

    def dec(s, q, b, z, mod=None):
        out = []
        for i, l in enumerate(s.dc):
            q = l(q, z)
            if mod is not None:
                q = mod(q)
            b = b.detach() + s.rb[i](q).float() * 16; out.append((s.ob[i](q)[..., 0].float(), b, q))
        return out

    def match(s, out, b, lab, on, cls):         # cls(q) -> class log-probabilities B,Q,k for local labels lab; loss of both decoder layers
        L = 0; ign = b["p"]
        for ob, bx, q in out:
            lp = cls(q).float()
            with torch.no_grad():
                Cm = torch.cdist(bx, b["b"], p=1) / 64 - 2 * iou(bx, b["b"]) - ob.sigmoid()[..., None] - lp.exp().gather(2, lab.clamp(min=0)[:, None].expand(-1, s.Q, -1)); Cn, o_ = Cm.cpu().numpy(), on.cpu().numpy(); I = [(k,) + hung(Cn[k][:, o_[k]]) for k in range(len(Cn))]; bi = torch.tensor(np.concatenate([[k] * len(a) for k, a, _ in I]), device=dev, dtype=torch.long); qi = torch.tensor(np.concatenate([a for _, a, _ in I]), device=dev, dtype=torch.long); gi = torch.tensor(np.concatenate([o_[k].nonzero()[0][c] for k, _, c in I]), device=dev, dtype=torch.long); y = torch.zeros_like(ob); y[bi, qi] = 1.; w = 1 - ((iou(bx, ign) * b["v"][:, None]).amax(-1) > .4).float() * (1 - y)
            p = ob.sigmoid(); L = L + (F.binary_cross_entropy_with_logits(ob, y, reduction="none") * (p - y).abs() ** 2 * w).sum() * 2 / y.sum().clamp(min=1) + giou_l(bx[bi, qi], b["b"][bi, gi]) + F.nll_loss(lp[bi, qi], lab[bi, gi])
        return L


class OVDINO(Qd):                               # language-aware selective fusion in the decoder; image-text pairs treated as detection of one image-size box (caption as its name)
    def build(s):
        super().build(); d = s.d; s.fu, s.ga, s.gl = nn.MultiheadAttention(d, 4, batch_first=True), nn.Linear(2 * d, d), nn.Linear(d, 512)

    def mod(s, T):
        t = s.tt(T * 20)

        def f(q):
            c = s.fu(q, t.expand(len(q), -1, -1), t.expand(len(q), -1, -1), need_weights=False)[0]; return q + s.ga(torch.cat([q, c], -1)).sigmoid() * c
        return f

    def loss(s, b, ph):
        o = s.maps(b["x"]); T = s.T(); z, _ = s.tokens(o[0]); q, bx = s.enc_q(o); on = (b["l"] >= 0) & ~NOV.to(dev)[b["l"].clamp(min=0)]; mp = torch.full((C,), 0, device=dev); mp[BASE] = torch.arange(len(BASE), device=dev); cl = lambda v: s.cos(s.em(v), T[BASE]).log_softmax(-1); l = s.basel(b, o, T[BASE], BASE) + s.match(s.dec(q, bx, z, s.mod(T[BASE])), b, torch.where(on, mp[b["l"].clamp(min=0)], 0), on, cl)
        w = torch.zeros(len(z), C + 1, device=dev).scatter_(1, torch.where(b["l"] < 0, C, b["l"]), 1.)[:, :C]; cap = F.normalize(w @ T, dim=-1); full = torch.tensor([0., 0, S, S], device=dev); c = s.gl(z.mean(1)); r = s.cos(c, T); return l + .5 * F.cross_entropy(F.normalize(c.float(), dim=-1) @ cap.t() * 20, torch.arange(len(z), device=dev)) - .5 * (r.log_softmax(-1) * w).sum(1).div(w.sum(1)).mean()

    def detect(s, x, lab=None):
        o = s.maps(x); z, _ = s.tokens(o[0]); q, b = s.enc_q(o); ob, b, q = s.dec(q, b, z, s.mod(s.T()))[-1]; return ob.sigmoid()[..., None].sqrt() * s.cos(s.em(q), s.T()).softmax(-1), b


class MDETR(Qd):                                # image and phrase tokens share the encoder; every query is aligned with a phrase token (soft-token prediction / contrast)
    K = 16

    def lp(s, t):
        return lambda q: (F.normalize(s.em(q).float(), dim=-1) @ F.normalize(s.em(t).float(), dim=-1).transpose(1, 2) * s.tau.exp().clamp(max=100)).log_softmax(-1)

    def loss(s, b, ph):                         # one phrase list per batch: 16 base categories; boxes of other categories are ignored
        o = s.maps(b["x"]); ids = BASE[torch.randperm(len(BASE))[:s.K]].to(dev); T = s.T()[ids]; mp = torch.full((C,), -1, device=dev); mp[ids] = torch.arange(s.K, device=dev); y = torch.where(b["l"] >= 0, mp[b["l"].clamp(min=0)], -1); z, t = s.tokens(o[0], T); q, bx = s.enc_q(o); return s.basel(b, o, s.T()[BASE], BASE) + s.match(s.dec(q, bx, torch.cat([z, t], 1)), b, y.clamp(min=0), y >= 0, s.lp(t))

    def detect(s, x, lab=None):
        o = s.maps(x); R, X = [], []
        for ids in torch.arange(C, device=dev).split(s.K):
            z, t = s.tokens(o[0], s.T()[ids]); q, b = s.enc_q(o); ob, b, q = s.dec(q, b, torch.cat([z, t], 1))[-1]; a = (F.normalize(s.em(q).float(), dim=-1) @ F.normalize(s.em(t).float(), dim=-1).transpose(1, 2)); p = torch.zeros(len(x), s.Q, C, device=dev); p[..., ids] = ob.sigmoid()[..., None].sqrt() * (a * s.tau.exp().clamp(max=100)); R.append(p); X.append(b); V = s.tau.exp()
        A = torch.stack(R).sum(0); pb = torch.stack(X).mean(0); ob = ob.sigmoid(); A = A / ob[..., None].sqrt().clamp(min=1e-4); return ob[..., None].sqrt() * A.softmax(-1), pb


class OVDETR(Qd):                               # conditional matching: queries carry a CLIP text or image embedding and answer "is there an object of this kind, and where"
    NC, two = 12, 2

    def build(s):
        super().build(); s.ci, s.ct, s.mh = nn.Linear(512, s.d), nn.Linear(512, s.d), nn.Linear(512, s.d)

    def run(s, o, z, c, img):                   # c B,n,512 conditions; reference = the two places that answer the condition best
        k = torch.einsum("bnd,bdhw->bnhw", F.normalize(s.mh(c * 20), dim=-1), F.normalize(o[0], dim=1)) * 15; B, n = c.shape[:2]; m = k.detach().flatten(0, 1)[:, None]; m = torch.where(m == F.max_pool2d(m, 3, 1, 1), m, -99.)[:, 0]; i = m.flatten(1).topk(s.two, 1)[1].view(B, n * s.two); g = lambda v: v.flatten(2).transpose(1, 2).gather(1, i[..., None].expand(-1, -1, v.shape[1])); b = g(o[2]).float().detach(); e = torch.where(img[None, :, None], s.ci(c * 20), s.ct(c * 20)).repeat_interleave(s.two, 1); return k, s.dec(s.ln(s.tk(g(o[0])) + e) + s.pe((b[..., :2] + b[..., 2:]) / S - 1), b, z)

    def loss(s, b, ph):
        o = s.maps(b["x"]); z, _ = s.tokens(o[0]); B = len(z); l = b["l"]; bn = BASE.to(dev); nn_ = s.NC; r = torch.randint(0, len(bn), (B, nn_), device=dev); c = bn[r]; on = (l >= 0) & ~NOV.to(dev)[l.clamp(min=0)]; c[:, :6] = torch.where(on, l, c[:, :6]); T = s.T()[c]; E = b["E"][:, :6].float(); cond = torch.cat([T, E], 1); img = torch.arange(nn_ + 6, device=dev) >= nn_; k, out = s.run(o, z, cond, img); hit = c[:, :, None] == torch.where(on, l, -5)[:, None]; own = torch.eye(6, dtype=torch.bool, device=dev)[None] & b["v"][:, :6, None]; hit = torch.cat([hit, own], 1); valid = torch.cat([torch.ones(B, nn_, dtype=torch.bool, device=dev), b["v"][:, :6]], 1); t = b["b"]; cen = (t[..., :2] + t[..., 2:]) / 2; d = ((s.gx[None, None] - cen[..., None, None]) ** 2).sum(2); w = (t[..., 2:] - t[..., :2]).amin(-1).clamp(min=8); H = (torch.exp(-d / (2 * (w * .15)[..., None, None] ** 2))[:, None] * hit[..., None, None]).amax(2); L = (F.binary_cross_entropy_with_logits(k.float() - 4, H, reduction="none") * (1 + 20 * H) * valid[..., None, None]).mean() * 5
        for ob, bx, q in out:
            i = iou(bx, t) * hit.repeat_interleave(s.two, 1); v, j = i.max(-1); y = (v > .4).float() * (v.view(B, -1, s.two) == v.view(B, -1, s.two).amax(-1, keepdim=True)).flatten(1); m = valid.repeat_interleave(s.two, 1); P1 = y.bool() & m; L = L + (F.binary_cross_entropy_with_logits(ob, y, reduction="none") * m).mean() * 3 + (giou_l(bx[P1], t[torch.arange(B, device=dev)[:, None].expand_as(j)[P1], j[P1]]) if P1.any() else 0)
        return L + s.basel(b, o, s.T()[BASE], BASE)

    def detect(s, x, lab=None):
        o = s.maps(x); z, _ = s.tokens(o[0]); B = len(x); R, X = [], []
        for ids in torch.arange(C, device=dev).split(24):
            _, out = s.run(o, z, s.T()[ids][None].expand(B, -1, -1), torch.zeros(len(ids), dtype=torch.bool, device=dev)); ob, b, _ = out[-1]; p = torch.zeros(B, b.shape[1], C, device=dev); p.scatter_(2, ids.repeat_interleave(s.two)[None, :, None].expand(B, -1, 1), ob.sigmoid()[..., None]); R.append(p); X.append(b)
        return torch.cat(R, 1), torch.cat(X, 1)


class YOLOE(Det):                               # re-parameterisable text refinement (folded into the text matrix at test time) + visual prompts from another image (prompt encoder)
    def build(s):
        s.r1, s.r2 = nn.Linear(512, 512), nn.Linear(256, 512); nn.init.zeros_(s.r2.weight); nn.init.zeros_(s.r2.bias); s.ve = nn.Sequential(cbr(s.d, s.d), nn.Conv2d(s.d, 512, 1)); s.va = nn.Conv2d(s.d, 1, 1)

    def T(s):
        t = s.D["T"]; a, b = s.r1(t * 20).chunk(2, -1); return F.normalize(t + s.r2(F.silu(a) * b), dim=-1)

    def loss(s, b, ph):                         # visual prompt of a category = attention pooling inside its box, used to classify the same category elsewhere in the batch
        o = s.maps(b["x"]); l = b["l"]; on = (l >= 0) & ~NOV.to(dev)[l.clamp(min=0)]; bi, qi = on.nonzero(as_tuple=True); t = b["b"][bi, qi]; m = ((s.gx[None, 0] > t[:, 0, None, None]) & (s.gx[None, 0] < t[:, 2, None, None]) & (s.gx[None, 1] > t[:, 1, None, None]) & (s.gx[None, 1] < t[:, 3, None, None])).flatten(1); m = m | (m.sum(1, keepdim=True) == 0); w = s.va(o[0])[bi, 0].flatten(1).float().masked_fill(~m, -1e4).softmax(-1); v = F.normalize(torch.einsum("nk,nck->nc", w, s.ve(o[0])[bi].flatten(2).float()), dim=-1); r = F.normalize(s.at(o[3], b["b"])[bi, qi].float(), dim=-1); y = l[bi, qi]; same = y[:, None] == y[None]; eye = torch.eye(len(y), dtype=torch.bool, device=dev); L = (r @ v.t() * 20).masked_fill(eye, -1e4); p = same & ~eye; k = p.any(1); vl = -(torch.logsumexp(L.masked_fill(~p, -1e4), 1) - torch.logsumexp(L, 1))[k].mean() if k.any() else 0; return s.basel(b, o, s.T()[BASE], BASE) + .5 * vl


MO = {"ovrcnn": OVRCNN, "vild": ViLD, "hierkd": HierKD, "vlplm": VLPLM, "regionclip": RegionCLIP, "detic": Detic, "detpro": DetPro, "promptdet": PromptDet, "ovdetr": OVDETR, "cora": CORA, "coraplus": CORAPlus, "vldet": VLDet, "baron": BARON, "oadp": OADP, "cfm": CFM, "mdetr": MDETR, "dat": DAT, "ovdino": OVDINO, "yoloe": YOLOE}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True, choices=["prep", *MO]); ap.add_argument("--name", required=True); ap.add_argument("--minutes", type=float, default=9); ap.add_argument("--n", type=int, default=4000); a = ap.parse_args(); M = MO.get(a.model)
    BASE, NV = BASE.to(dev), NV.to(dev)

    def body(job):
        torch.manual_seed(P.SEED); np.random.seed(P.SEED); clip = Clip(); D = data(a.n, clip)
        if M is None:
            job.res["criteria"] = {}; q = (D["E"][:, :6].float() @ D["T"].float().t()).argmax(-1); v = D["v"][:, :6]; job.extra(clip_top1_on_object_crops=(q == D["l"])[v].float().mean().item()); job.finish(1.); return
        net = M(D, clip).to(dev); g = torch.Generator().manual_seed(P.SEED); job.extra(params=sum(p.numel() for p in net.parameters()), light_reimplementation=True, data="synthetic", seed=P.SEED, bs=M.bs, images=len(D["x"])); K = ["x", "b", "l", "p", "v", "E", "Eo", "Eg", "Eb", "Eu"]; t0 = time.time(); st = 0; curves = []
        for ph, fr in enumerate(M.phases):
            if hasattr(net, "begin"):
                net.begin(ph)
            net.train(); pg = net.params(ph) if hasattr(net, "params") else [{"params": list(net.parameters()), "lr": 1e-3}]; opt = torch.optim.AdamW(pg, weight_decay=1e-4); l0 = [q["lr"] for q in opt.param_groups]; t1, n = time.time(), 0; cv = []; dur = a.minutes * 60 * fr
            while time.time() - t1 < dur:
                z = (time.time() - t1) / dur
                for q, l in zip(opt.param_groups, l0):
                    q["lr"] = l * min(1., (n + 1) / 200) * (.52 + .48 * math.cos(math.pi * z))
                i = torch.randint(0, len(D["x"]), (M.bs,), generator=g).to(dev); b = {k: D[k][i] for k in K}; j = torch.randint(0, len(D["wx"]), (M.bs // 2,), generator=g).to(dev); b.update(wx=D["wx"][j], wl=D["wl"][j])
                with torch.autocast(dev.type, dtype=torch.bfloat16):
                    l = net.loss(b, ph)
                opt.zero_grad(set_to_none=True); l.backward(); q = nn.utils.clip_grad_norm_([p for u in pg for p in u["params"]], 5.)
                if not torch.isfinite(q):
                    job.finish(None, "fail", "non_finite_gradient"); return
                opt.step(); n += 1; st += 1; cv.append(l.item())
                if st % 500 == 0:
                    print(st, ph, round(cv[-1], 4), f"{(time.time() - t0) / 60:.1f} min", flush=True)
            curves.append(np.array(cv))
        if hasattr(net, "end"):
            net.end()
        main = [c for c, f in zip(curves, M.phases) if f >= .3 and len(c) >= 10]; main = main or [max(curves, key=len)]; m = min(len(c) for c in main); cv = np.mean([np.interp(np.linspace(0, 1, m), np.linspace(0, 1, len(c)), c) / max(1e-6, abs(c[:max(1, len(c) // 10)].mean())) for c in main], 0) if len(main) > 1 else main[0]   # several long phases: mean of the relative curves
        for k, v in enumerate(cv):
            job.log_step(k, 0, float(v))
        net.eval(); torch.save({k: v for k, v in net.state_dict().items()}, job.dir / "model.pth"); det = []
        with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16):
            for i in torch.arange(len(D["tx"]), device=dev).split(50):
                s, b = net.detect(D["tx"][i], (D["tb"][i], D["tl"][i])); det.append((s.float(), b.float()))
        v = nms_ap(det, D["tb"], D["tl"], NV); ba = nms_ap(det, D["tb"], D["tl"], BASE); gr = torch.Generator(dev).manual_seed(1); rs = torch.zeros(len(D["tl"]), 6, C, device=dev).scatter_(2, torch.randint(0, C, D["tl"].shape, generator=gr, device=dev)[..., None], torch.rand(*D["tl"].shape, 1, generator=gr, device=dev)) * (D["tl"] >= 0)[..., None]; ref = nms_ap([(rs, D["tb"])], D["tb"], D["tl"], NV); job.res["criteria"]["metric_min"] = round(ref + .2, 4); job.res["baseline"] = ref; job.extra(ap50_base=ba, simple_reference=ref, steps_total=st, train_min=round((time.time() - t0) / 60, 1)); job.finish(v)
    P.run_guarded(lambda: P.Job(a.name, "OVD", "S-train", "AP50_novel", baseline=0., criteria={"loss_drop": .8, "metric_min": 0.}), body)
