import type { Vec3 } from './viewers/mpr';

export interface KiemTra { ma: string; ten: string; ket_qua: 'dat' | 'canh_bao' | 'loi'; chi_tiet: string }

export interface Meta {
  study_id: string; study_uid: string; series_uid: string; nguon: string;
  benh_nhan: { PatientID: string; PatientName: string; gioi: string | null; tuoi: number | null; ngay_chup: string; kernel: string; hang_may: string; mo_ta_series: string };
  kich_thuoc: Vec3; spacing: Vec3; origin: Vec3; direction: number[];
  so_lat: number; do_day_lat: number | null; khoang_cach_lat: number;
  kiem_tra: KiemTra[]; ghi_chu: string[];
}

export interface Nguong { ten: string; mo_ta: string; gia_tri_tho: number; gia_tri_hieu_chuan: number | null }
export type PhanLoai = 'ac_tinh' | 'lanh_tinh' | 'chua_xac_dinh';
export interface HU { tb: number; min: number; max: number }

export interface Not {
  id: number; ma: string; khoa: string;
  tam_lps: Vec3; tam_chi_so_goc: Vec3; lat_tam: number; cac_lat: number[]; so_lat: number;
  bbox_chi_so: { min: Vec3; max: Vec3 } | null; bbox_mm: Vec3 | null;
  thuy: string | null; phoi: string | null;
  so_voxel_lv: number; the_tich_mm3: number; duong_kinh_mm: number; so_voxel_goc: number; the_tich_goc_mm3: number;
  hu_mo_hinh: HU; hu_goc: HU | null;
  p_tho: number; p_hieu_chuan: number | null; nguong: Nguong | null;
  phan_loai: PhanLoai; ly_do_chua_xac_dinh: string | null; diem_pd: number;
  trang_thai_phan_doan: 'thanh_cong' | 'khong_hien_tren_luoi_goc';
}

export interface CapTienTrien {
  track: number; tu: { study_id: string; nodule_id: number; the_tich_mm3: number }; den: { study_id: string; nodule_id: number; the_tich_mm3: number };
  khoang_cach_sau_dang_ky_mm: number; dt_ngay: number; log_ty_le_do: number; pct_do: number;
  xu_huong_do: 'tang' | 'giam' | 'on_dinh'; log_ty_le_mo_hinh: number; pct_mo_hinh: number; tang_truong_mo_hinh: boolean; vdt_ngay: number | null;
}
export interface TienTrien {
  thoi_diem: { study_id: string; ngay: string; nhan: string; so_not: number }[];
  cap: { tu: string; den: string; dt_ngay: number; dang_ky: { metric_mattes: number; so_vong: number; dung: string }; cap_not: CapTienTrien[] }[];
  tracks: { track: number; diem: { study_id: string; nodule_id: number; ngay: string; the_tich_mm3: number; duong_kinh_mm: number; ma: string }[] }[];
  quy_uoc: Record<string, string | number>;
}

export interface KetQua {
  study_id: string; trang_thai: 'da_phan_tich' | 'chua_phan_tich'; thoi_diem?: string; thoi_gian_s?: number;
  mo_hinh?: { checkpoint: { sha256: string; auc_val?: number }; nguong: Nguong | null; hieu_chuan: boolean; thu_tu_truc_khoi: string; canh_bao: string[] };
  tien_xu_ly?: { luoi_lam_viec: Vec3; buoc_luoi_mm: Vec3; nguon_mat_na_phoi: string; ung_vien_tho: number; ung_vien_trong_phoi: number; ung_vien_sau_loc_kich_thuoc: number; so_cua_so: number };
  kiem_tra?: KiemTra[];
  tong_quan?: { tong: number; lanh: number; ac: number; chua_xac_dinh: number; phan_doan_thanh_cong: number };
  nots?: Not[];
  tien_trien?: TienTrien | null;
}

export interface CongViec {
  job_id: string; loai: string; trang_thai: 'cho' | 'dang_chay' | 'xong' | 'loi';
  tien_do: number; buoc: string; nhat_ky: string[]; ket_qua: any; loi: string | null;
}

export interface CaDaLuu { study_id: string; study_uid: string; series_uid: string; benh_nhan: Meta['benh_nhan']; so_lat: number; da_phan_tich: boolean; so_not: number | null }

export type ViewKey = 'axial' | 'coronal' | 'sagittal' | 'detail';
export type Tool = 'crosshair' | 'scroll' | 'zoom' | 'pan' | 'wl' | 'rotate' | 'measure';
export interface Measure { a: Vec3; b: Vec3 }
export interface Hover { view: ViewKey; world: Vec3; index: Vec3; hu: number; id: number }

export const MAU_PL: Record<PhanLoai, [number, number, number]> = {
  ac_tinh: [255, 77, 46], lanh_tinh: [56, 214, 120], chua_xac_dinh: [255, 196, 0],
};
export const TEN_PL: Record<PhanLoai, string> = { ac_tinh: 'Ác tính', lanh_tinh: 'Lành tính', chua_xac_dinh: 'Chưa xác định' };
export const rgb = (c: [number, number, number], a = 1) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;
export const xacSuat = (n: Not) => (n.p_hieu_chuan ?? n.p_tho);
