"""Kiểm thử các phép toán của chay_numpy bằng cách tính trực tiếp (vòng lặp thuần)."""
import math
import numpy as np
from backend import chay_numpy as cn

r = np.random.default_rng(0)

def test_conv3d():
    x = r.normal(size=(3, 5, 4, 6)).astype(np.float32); w = r.normal(size=(2, 3, 3, 3, 3)).astype(np.float32); b = r.normal(size=2).astype(np.float32)
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1), (1, 1))); ref = np.zeros((2, 5, 4, 6))
    for o in range(2):
        for i in range(5):
            for j in range(4):
                for k in range(6):
                    ref[o, i, j, k] = (xp[:, i:i + 3, j:j + 3, k:k + 3] * w[o]).sum() + b[o]
    assert np.allclose(cn.conv3d(x, w, b), ref, atol=1e-4)
    w1 = r.normal(size=(4, 3, 1, 1, 1)).astype(np.float32)
    assert np.allclose(cn.conv3d(x, w1), np.einsum('oi,ixyz->oxyz', w1[:, :, 0, 0, 0], x), atol=1e-5)

def test_conv_t2():
    x = r.normal(size=(3, 2, 3, 2)).astype(np.float32); w = r.normal(size=(3, 4, 2, 2, 2)).astype(np.float32); b = r.normal(size=4).astype(np.float32)
    ref = np.zeros((4, 4, 6, 4))
    for i in range(2):
        for j in range(3):
            for k in range(2):
                ref[:, 2*i:2*i+2, 2*j:2*j+2, 2*k:2*k+2] += np.einsum('c,coabd->oabd', x[:, i, j, k], w)
    assert np.allclose(cn.conv_t2(x, w, b), ref + b[:, None, None, None], atol=1e-5)

def test_group_norm():
    x = r.normal(3, 2, size=(16, 3, 4, 5)).astype(np.float32); w = r.normal(size=16).astype(np.float32); b = r.normal(size=16).astype(np.float32)
    y = cn.group_norm(x, 8, w, b)
    for g in range(8):
        s = x[2*g:2*g+2]; ref = (s - s.mean()) / np.sqrt(s.var() + 1e-5)
        assert np.allclose(y[2*g:2*g+2], ref * w[2*g:2*g+2, None, None, None] + b[2*g:2*g+2, None, None, None], atol=1e-4)

def test_mha():
    C, N = 16, 5
    P = {'m.in_proj_weight': r.normal(size=(3*C, C)).astype(np.float32), 'm.in_proj_bias': r.normal(size=3*C).astype(np.float32),
         'm.out_proj.weight': r.normal(size=(C, C)).astype(np.float32), 'm.out_proj.bias': r.normal(size=C).astype(np.float32)}
    q, k = r.normal(size=(N, C)).astype(np.float32), r.normal(size=(7, C)).astype(np.float32)
    W, B = P['m.in_proj_weight'], P['m.in_proj_bias']; out = []
    for h in range(4):
        s = slice(4*h, 4*h+4)
        Q = (q @ W[:C].T + B[:C])[:, s]; K = (k @ W[C:2*C].T + B[C:2*C])[:, s]; V = (k @ W[2*C:].T + B[2*C:])[:, s]
        a = Q @ K.T / 2.0; a = np.exp(a - a.max(1, keepdims=True)); a /= a.sum(1, keepdims=True); out.append(a @ V)
    ref = np.concatenate(out, 1) @ P['m.out_proj.weight'].T + P['m.out_proj.bias']
    assert np.allclose(cn.mha(q, k, k, P, 'm', so_dau=4), ref, atol=1e-3)

def test_cua_so_monai():
    assert cn.vi_tri_cua_so((300, 128, 70), (128, 128, 64)) == [[0, 96, 172], [0], [0, 6]]

def test_noi_suy():
    a = np.arange(4, dtype=np.float32).reshape(4, 1, 1)
    # torch: interpolate([0,1,2,3], size=8, trilinear, align_corners=False) = [0,0.25,0.75,1.25,1.75,2.25,2.75,3]
    assert np.allclose(cn.noi_suy_tt(a, (8, 1, 1))[:, 0, 0], [0, .25, .75, 1.25, 1.75, 2.25, 2.75, 3])

if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'): f(); print('✓', k)
