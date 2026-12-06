from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from . import config


class YeuCauTaiIDC(BaseModel):
    study_uid: str = Field(default=config.IDC_STUDY_MAC_DINH)
    series_uid: str | None = Field(default=config.IDC_SERIES_MAC_DINH)
    tu_dong_phan_tich: bool = True


class YeuCauPhanTich(BaseModel):
    study_id: str


class YeuCauTienTrien(BaseModel):
    study_ids: list[str] = Field(min_length=1)


class YeuCauBaoCao(BaseModel):
    study_id: str
    dinh_dang: Literal["dicom", "html", "json"] = "dicom"
    kem_ct: bool = True          # gói kèm các file CT gốc (nguyên byte)


class CongViecRa(BaseModel):
    job_id: str
    loai: str
    trang_thai: Literal["cho", "dang_chay", "xong", "loi"]
    tien_do: float
    buoc: str
    nhat_ky: list[str]
    ket_qua: dict | None = None
    loi: str | None = None
