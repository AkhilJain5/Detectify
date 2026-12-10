"""Rebuild a Darknet YOLOv7-tiny network from its .cfg, load the .weights, export to ONNX.

The exported model takes a 1x3x416x416 RGB float tensor (0..1, stretched like
cv2.dnn.blobFromImage(..., (416,416), swapRB=True, crop=False)) and returns
detections shaped [N, 85] = [cx, cy, w, h, objectness, 80 class scores], with
coordinates relative to the image (0..1) and class scores = objectness * class prob,
the same layout cv2.dnn returns for Darknet YOLO output layers.

usage: python yolo_convert.py <cfg> <weights> <out.onnx>
"""
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def parse_cfg(path):
    blocks, cur = [], None
    for line in open(path):
        line = line.split('#')[0].strip()
        if not line:
            continue
        if line.startswith('['):
            cur = {'type': line[1:-1].strip()}
            blocks.append(cur)
        else:
            k, v = line.split('=', 1)
            cur[k.strip()] = v.strip()
    return blocks[0], blocks[1:]


class Darknet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.net, self.blocks = parse_cfg(cfg)
        self.inp_w, self.inp_h = int(self.net['width']), int(self.net['height'])
        self.mods = nn.ModuleList()
        chans, ch = [], int(self.net.get('channels', 3))
        for b in self.blocks:
            t = b['type']
            if t == 'convolutional':
                bn = int(b.get('batch_normalize', 0))
                f, k, s = int(b['filters']), int(b['size']), int(b['stride'])
                pad = k // 2 if int(b.get('pad', 0)) else 0
                seq = nn.Sequential()
                seq.add_module('conv', nn.Conv2d(ch, f, k, s, pad, bias=not bn))
                if bn:
                    seq.add_module('bn', nn.BatchNorm2d(f, eps=1e-6))
                act = b.get('activation', 'linear')
                if act == 'leaky':
                    seq.add_module('act', nn.LeakyReLU(0.1))
                elif act == 'logistic':
                    seq.add_module('act', nn.Sigmoid())
                elif act != 'linear':
                    raise ValueError(act)
                self.mods.append(seq)
                ch = f
            elif t == 'maxpool':
                self.mods.append(nn.Identity())
            elif t == 'route':
                idx = [int(x) for x in b['layers'].split(',')]
                i = len(chans)
                idx = [x if x >= 0 else i + x for x in idx]
                b['_idx'] = idx
                ch = sum(chans[x] for x in idx)
                self.mods.append(nn.Identity())
            elif t in ('upsample', 'yolo'):
                self.mods.append(nn.Identity())
            else:
                raise ValueError(t)
            chans.append(ch)

    def load_weights(self, path):
        with open(path, 'rb') as fh:
            major, minor, _rev = np.fromfile(fh, np.int32, 3)
            np.fromfile(fh, np.int64 if (major * 10 + minor) >= 2 else np.int32, 1)
            w = np.fromfile(fh, np.float32)
        p = 0

        def take(t):
            nonlocal p
            n = t.numel()
            t.data.copy_(torch.from_numpy(w[p:p + n]).view_as(t))
            p += n

        for b, m in zip(self.blocks, self.mods):
            if b['type'] != 'convolutional':
                continue
            conv = m.conv
            if 'bn' in m._modules:
                bn = m.bn
                take(bn.bias); take(bn.weight); take(bn.running_mean); take(bn.running_var)
            else:
                take(conv.bias)
            take(conv.weight)
        assert p == len(w), f'weights left over: {len(w) - p}'

    def forward(self, x):
        outs, dets = [], []
        for b, m in zip(self.blocks, self.mods):
            t = b['type']
            if t == 'convolutional':
                x = m(x)
            elif t == 'maxpool':
                k, s = int(b['size']), int(b['stride'])
                pad = k - 1                       # darknet default padding
                lo = pad // 2
                x = F.pad(x, (lo, pad - lo, lo, pad - lo), value=float('-inf'))
                x = F.max_pool2d(x, k, s)
            elif t == 'route':
                x = torch.cat([outs[i] for i in b['_idx']], 1) if len(b['_idx']) > 1 else outs[b['_idx'][0]]
            elif t == 'upsample':
                x = F.interpolate(x, scale_factor=int(b['stride']), mode='nearest')
            elif t == 'yolo':
                dets.append(self.decode(x, b))
            outs.append(x)
        return torch.cat(dets, 0)

    def decode(self, x, b):
        # new_coords=1: activations are already logistic (applied in the conv layer)
        assert int(b.get('new_coords', 0)) == 1
        mask = [int(v) for v in b['mask'].split(',')]
        anc = [float(v) for v in b['anchors'].split(',')]
        anc = torch.tensor([[anc[2 * m], anc[2 * m + 1]] for m in mask])
        na, nc = len(mask), int(b['classes'])
        scale = float(b.get('scale_x_y', 1.0))
        _, _, H, W = x.shape
        # rows ordered (y, x, anchor) like OpenCV's region layer
        x = x.view(na, 5 + nc, H, W).permute(2, 3, 0, 1)          # H, W, na, 85
        gy, gx = torch.meshgrid(torch.arange(H, dtype=torch.float32),
                                torch.arange(W, dtype=torch.float32), indexing='ij')
        sx = x[..., 0] * scale - 0.5 * (scale - 1)
        sy = x[..., 1] * scale - 0.5 * (scale - 1)
        cx = (gx[..., None] + sx) / W
        cy = (gy[..., None] + sy) / H
        w = (x[..., 2] * 2) ** 2 * anc[:, 0] / self.inp_w
        h = (x[..., 3] * 2) ** 2 * anc[:, 1] / self.inp_h
        obj = x[..., 4]
        cls = x[..., 5:] * obj[..., None]
        out = torch.cat([torch.stack([cx, cy, w, h, obj], -1), cls], -1)
        return out.reshape(-1, 5 + nc)


if __name__ == '__main__':
    cfg, weights, out = sys.argv[1:4]
    m = Darknet(cfg)
    m.load_weights(weights)
    m.eval()
    with torch.no_grad():
        torch.onnx.export(m, torch.zeros(1, 3, m.inp_h, m.inp_w), out,
                          input_names=['images'], output_names=['detections'],
                          opset_version=13, dynamo=False)
    print('exported', out)
