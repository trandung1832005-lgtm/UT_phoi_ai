import sys, time, numpy as np
sys.path.insert(0, '/home/claude/lung-cancer-ai')
from backend.ung_vien import de_xuat
t = time.time()
a = np.load(sys.argv[1]); phoi = np.load(sys.argv[2]); hu = a * 1400 - 1000
uv = de_xuat(hu, phoi, (0.7, 0.7, 2.0))
print(len(uv), 'ứng viên,', round(time.time() - t), 's')
for c, d, s in uv[:12]: print('  ', np.round(c).astype(int), 'điểm %.1f' % d, 'σ', s, 'HU tâm', round(float(hu[tuple(np.round(c).astype(int))])))
