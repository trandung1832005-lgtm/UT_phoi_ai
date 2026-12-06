// Thông tin con trỏ (HU, tọa độ) cập nhật liên tục: để ngoài React state để di chuột
// không làm dựng lại bốn khung ảnh.
import { useSyncExternalStore } from 'react';
import type { Hover } from '../types';

let cur: Hover | null = null;
const subs = new Set<() => void>();
export const hoverStore = {
  set(h: Hover | null) { cur = h; subs.forEach(f => f()); },
  get: () => cur,
  sub(f: () => void) { subs.add(f); return () => { subs.delete(f); }; },
};
export const useHover = () => useSyncExternalStore(hoverStore.sub, hoverStore.get);
