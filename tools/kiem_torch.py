"""Kiểm tra bản tăng tốc PyTorch cho ra cùng kết quả với bản numpy trên máy này, và đo tốc độ.
  python kiem_torch.py <dn_day_du.pt>   → in một dòng JSON {ok, lech_logit, lech_p, giay_numpy, giay_torch}"""
import json, os, subprocess, sys
from pathlib import Path

if len(sys.argv) > 2:                                       # tiến trình con: chạy một lần forward với backend hiện tại
    import time
    import numpy as np
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from backend import chay_numpy as cn
    m = cn.MangNumpy(cn.doc_checkpoint(sys.argv[1]))
    rng = np.random.default_rng(0)
    g = np.stack(np.meshgrid(*[np.arange(64)] * 3, indexing='ij'), -1) - 31.5
    b = np.where((g ** 2).sum(-1) < 64, 0.2, -0.75).astype(np.float32) + rng.normal(0, 0.05, (64, 64, 64)).astype(np.float32)
    m.logit_mat_na(b, (1.0, 1.0, 1.0))                     # khởi động
    t = time.time(); d, bo = m.ma_hoa(b[None], (1.0, 1.0, 1.0)); lg = m.phan_doan(d, bo)
    p = float(1 / (1 + np.exp(-m.phan_loai(d, np.ones((64, 64, 64), np.float32)))))
    np.save(sys.argv[2], lg); print(json.dumps(dict(giay=time.time() - t, p=p, torch=cn.DUNG_TORCH)))
    sys.exit(0)

import numpy as np
ck = sys.argv[1]; tam = Path(os.environ.get('TEMP', '/tmp'))
kq = {}
for ten, env in [('numpy', {'LUNGSCAN_TORCH': '0'}), ('torch', {'LUNGSCAN_TORCH': '1'})]:
    r = subprocess.run([sys.executable, __file__, ck, str(tam / f'kiem_{ten}.npy')], env=dict(os.environ, **env), capture_output=True, text=True)
    if r.returncode: print(json.dumps(dict(ok=False, loi=f'{ten}: ' + r.stderr[-500:]))); sys.exit(0)
    kq[ten] = json.loads(r.stdout.strip().splitlines()[-1])
a, b = np.load(tam / 'kiem_numpy.npy'), np.load(tam / 'kiem_torch.npy')
lech = float(np.abs(a - b).max()); lech_p = abs(kq['numpy']['p'] - kq['torch']['p']); dong_y = float(((a > 0) == (b > 0)).mean())
ok = kq['torch']['torch'] and lech < 1e-2 and lech_p < 1e-4 and dong_y > 0.9999
print(json.dumps(dict(ok=bool(ok), lech_logit=lech, lech_p=lech_p, dong_y_mat_na=dong_y, giay_numpy=round(kq['numpy']['giay'], 2), giay_torch=round(kq['torch']['giay'], 2))))
