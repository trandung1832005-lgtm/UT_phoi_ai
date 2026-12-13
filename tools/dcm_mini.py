"""Bộ đọc DICOM tối giản (Explicit/Implicit VR Little Endian, không nén) — chỉ để kiểm tra dữ liệu trong môi trường không có pydicom."""
import struct
LONG = {b'OB', b'OW', b'OF', b'SQ', b'UT', b'UN', b'OD', b'OL', b'UC', b'UR', b'OV'}
TAGS = {(0x0002,0x0010):'TransferSyntaxUID',(0x0008,0x0060):'Modality',(0x0020,0x000E):'SeriesInstanceUID',(0x0020,0x000D):'StudyInstanceUID',
 (0x0020,0x0032):'ImagePositionPatient',(0x0020,0x0037):'ImageOrientationPatient',(0x0028,0x0030):'PixelSpacing',(0x0018,0x0050):'SliceThickness',
 (0x0028,0x1053):'RescaleSlope',(0x0028,0x1052):'RescaleIntercept',(0x0028,0x0010):'Rows',(0x0028,0x0011):'Columns',(0x0020,0x0013):'InstanceNumber',
 (0x0028,0x0100):'BitsAllocated',(0x0028,0x0103):'PixelRepresentation',(0x0010,0x0020):'PatientID',(0x0008,0x0020):'StudyDate',(0x0010,0x0040):'PatientSex',
 (0x0010,0x1010):'PatientAge',(0x0018,0x1210):'ConvolutionKernel',(0x0008,0x0070):'Manufacturer',(0x0008,0x103E):'SeriesDescription',(0x7FE0,0x0010):'PixelData',
 (0x0008,0x0016):'SOPClassUID',(0x0028,0x0008):'NumberOfFrames'}
def doc(path, pixels=False):
    b = open(path,'rb').read()
    assert b[128:132] == b'DICM', 'không phải DICOM Part 10'
    i, out, ts = 132, {}, None
    while i < len(b):
        g, e = struct.unpack_from('<HH', b, i)
        explicit = g == 2 or ts != '1.2.840.10008.1.2'
        if g == 0xFFFE: i += 8; continue
        if explicit:
            vr = b[i+4:i+6]
            if vr in LONG: L = struct.unpack_from('<I', b, i+8)[0]; v0 = i+12
            else: L = struct.unpack_from('<H', b, i+6)[0]; v0 = i+8
        else:
            vr = None; L = struct.unpack_from('<I', b, i+4)[0]; v0 = i+8
        if L == 0xFFFFFFFF:      # chuỗi độ dài không xác định: bỏ qua bằng cách tìm delimiter
            j = b.find(b'\xfe\xff\xdd\xe0\x00\x00\x00\x00', v0); i = j + 8; continue
        k = (g, e)
        if k in TAGS:
            raw = b[v0:v0+L]
            n = TAGS[k]
            if n == 'PixelData': out[n] = (v0, L) if not pixels else raw
            elif n in ('Rows','Columns','BitsAllocated','PixelRepresentation'): out[n] = struct.unpack('<H', raw)[0]
            else:
                s = raw.decode('latin1').strip('\x00 ')
                out[n] = [float(x) for x in s.split('\\')] if n in ('ImagePositionPatient','ImageOrientationPatient','PixelSpacing') else s
            if n == 'TransferSyntaxUID': ts = out[n]
        i = v0 + L
    return out
