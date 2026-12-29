"""Evaluate one synthetic specimen under controlled distortions. Run as a module in test mode."""
import json
import time
from pathlib import Path
import cv2
import numpy as np
from fastapi.testclient import TestClient
from app.main import app

expected = dict(idNumber="001098012345", fullName="NGUYỄN VĂN MẪU", dateOfBirth="12/03/1998",
                expiryDate="12/03/2038", gender="Nam", nationality="Việt Nam",
                placeOfOrigin="Xã Kim Sơn, Huyện Gia Lâm, TP. Hà Nội",
                placeOfResidence="Số 45 Đường Giải Phóng, Phường Đồng Tâm Quận Hai Bà Trưng, TP. Hà Nội")

def main():
    src = cv2.imread(str(Path(__file__).parent / "fixtures/images/specimen_cccd_front.png"))
    h,w = src.shape[:2]
    images = {"base":src, "blur":cv2.GaussianBlur(src,(9,9),2.5),
              "tilt":cv2.warpAffine(src,cv2.getRotationMatrix2D((w/2,h/2),7,.82),(w,h),borderValue=(255,255,255)),
              "tilt_reverse":cv2.warpAffine(src,cv2.getRotationMatrix2D((w/2,h/2),-7,.82),(w,h),borderValue=(255,255,255)),
              "dark":(src*.35).astype(np.uint8)}
    with TestClient(app) as client:
        for case,img in images.items():
            buf = cv2.imencode('.png',img)[1].tobytes()
            start = time.perf_counter()
            r = client.post('/api/v1/ocr',data={'side':'FRONT'},files={'file':('sample.png',buf,'image/png')})
            ms = round(1000*(time.perf_counter()-start))
            r.raise_for_status()
            fields = r.json()['fields']
            mismatches = {k:fields[k]['value'] for k,v in expected.items() if fields[k]['value'] != v}
            print(json.dumps(dict(case=case,ms=ms,correct=len(expected)-len(mismatches),mismatches=mismatches),ensure_ascii=False))

if __name__ == '__main__':
    main()
