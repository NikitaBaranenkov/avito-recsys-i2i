from common import *
import torch as t, torch.nn as nn, math

L, N, G, S = nn.Linear, nn.LayerNorm, nn.GELU, nn.Sequential


X47 = W[:21] + W[29:47] + W[21:29]


class Net(nn.Module):
    def __init__(self, arch, seed=193, features=W):
        super().__init__()
        self.arch = arch
        self.start = S(L(2 * len(features), 128), G())
        self.blocks = nn.ModuleList(
            [
                S(N(128), L(128, 256), G(), L(256, 128), nn.Dropout(0.1))
                for _ in range(2)
            ]
        )
        self.h = S(N(128), L(128, 64), N(64))
        self.b = L(64, 1)
        self.head = S(N(256), L(256, 64), G(), nn.Dropout(0.1), L(64, 1))
        if arch == "A0":
            self.context = S(L(64, 128), G(), L(128, 64), N(64))
        elif arch == "A1P":
            self.pool = S(L(64, 64), G())
            self.context = S(L(128, 64), N(64))
        else:
            check(arch in ("A1", "K32"))
            self.qkv = nn.ModuleList([L(64, 64, bias=False) for _ in range(3)])
            self.context = S(L(64, 64), N(64))
        for name, m in self.named_modules():
            if isinstance(m, L):
                t.manual_seed(int(key([name, seed])[:12], 16))
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        t.manual_seed(seed)

    def forward(self, x, mask):
        b, n, _ = x.shape
        if not n:
            return x[:, :, 0]
        u = self.start(x)
        for layer in self.blocks:
            u = u + layer(u)
        h = self.h(u)
        count = mask.sum(1, keepdim=True)
        if self.arch == "A0":
            c = self.context(h)
        elif self.arch == "A1P":
            v = self.pool(h).float()
            avg = (v * mask[:, :, None]).sum(1) / count.clamp_min(1)
            mx = v.masked_fill(~mask[:, :, None], -1e8).amax(1)
            c = self.context(t.cat([avg, mx.masked_fill(count == 0, 0)], 1))[
                :, None
            ].expand_as(h)
        else:
            q, k, v = [l(h).reshape(b, n, 4, 16).transpose(1, 2) for l in self.qkv]
            ok = mask[:, None, None, :] & ~t.eye(n, dtype=t.bool, device=x.device)
            if self.arch == "K32":
                # Dataset and inference frames are kept in ascending original rank.
                ok = ok & (ok.long().cumsum(-1) <= 32)
            logits = (q @ k.transpose(-1, -2)).float() / 4
            z = logits.masked_fill(~ok, -t.inf)
            alpha = t.softmax(
                t.where(ok.any(-1, keepdim=True), z, 0.0), -1
            ).masked_fill(~ok, 0)
            c = self.context((alpha @ v).transpose(1, 2).reshape(b, n, 64))
        scores = (
            self.b(h)
            + self.head(t.cat([h, c, h - c, h * c], -1)) * (count > 1)[:, :, None]
        )
        return scores.squeeze(-1).float().masked_fill(~mask, 0)


def scale(x, starts, stats=None, features=W):
    a = x.select(pl.col(features).cast(pl.Float32)).to_numpy(
        order="fortran", writable=True
    )
    missing = np.isnan(a)
    fitted = []
    for j, k in enumerate(features):
        v = a[:, j]
        if k in ["seen", "fav", "local"]:
            fitted.append(None)
            continue
        if k in W[14:18]:
            v[:] = np.sign(v) * np.log1p(abs(v))
        elif (
            k
            not in "fresh lp lm trend fraction conv dev share votes head mp mlp rel localconv cosine decay".split()
        ):
            check(not (v < 0).any(), k)
            np.log1p(v, out=v)
        if stats is None:
            y = v[starts] if k in W[21:29] else v
            y = y[np.isfinite(y)].astype(float)
            if not len(y):
                f = None
            else:
                l, h = np.quantile(y, [0.001, 0.999])
                if l < h:
                    y = y.clip(l, h)
                f = list(map(float, [l, h, y.mean(), max(y.std(), 1e-6)]))
        else:
            f = stats[j]
        fitted.append(f)
        if f is None:
            v[:] = 0
            missing[:, j] = True
        else:
            l, h, m, s = f
            if l < h:
                np.clip(v, l, h, out=v)
            v[:] = (v - m) / s
    a[missing] = 0
    check(np.isfinite(a).all())
    return np.concatenate([a, missing], 1), fitted


def loss(s, m, y):
    return -(s.masked_fill(~m, -1e8).float().log_softmax(1) * y).sum(1) / y.sum(
        1
    ).clamp_min(1)


@t.no_grad()
def predict(net, a):
    net.eval()
    x, i, m, y, d = a
    return t.cat(
        [net(x[i[j]], m[j]) for j in t.arange(len(m), device=x.device).split(256)]
    )


