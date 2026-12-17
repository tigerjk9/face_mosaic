import os
import sys
import numpy as np
import cv2

# OpenCV 5.x 기본 패키지(opencv-python 5.x)에는 얼굴 찾기 기능이 빠져 있어서 먼저 확인합니다.
if not hasattr(cv2, 'CascadeClassifier') or not hasattr(cv2, 'data'):
    print('지금 설치된 OpenCV ' + cv2.__version__ + ' 에는 얼굴 찾기 기능(CascadeClassifier)이 없습니다.')
    print('아래 명령으로 OpenCV 4.x를 설치한 뒤 다시 실행하세요.')
    print('    pip install "opencv-python>=4.5,<5"')
    sys.exit(1)

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml') # 얼굴을 찾기 위한 알고리즘이 적용된 파일 불러오기
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')  # 눈을 찾기 위한 알고리즘이 적용된 파일 불러오기
if face_cascade.empty() or eye_cascade.empty():  # 알고리즘 파일을 못 불러왔으면 여기서 멈춥니다.
    print('얼굴/눈 찾기 파일(haarcascade xml)을 불러오지 못했습니다. OpenCV를 다시 설치해 보세요.')
    print('    pip install --force-reinstall "opencv-python>=4.5,<5"')
    sys.exit(1)

# 사진 경로: 실행할 때 사진 경로를 주면(python main23-1.py 내사진.jpg) 그 사진을, 없으면 이 파일 옆의 샘플사진.jpg를 씁니다.
if len(sys.argv) > 1:
    img_path = sys.argv[1]
else:
    img_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '샘플사진.jpg')
if not os.path.isfile(img_path):
    print('사진 파일을 찾을 수 없습니다:', img_path)
    sys.exit(1)

ff = np.fromfile(img_path, np.uint8) # opencv에서 한글경로 파일을 읽지 못해 numpy로 파일을 읽어옵니다.
# IMREAD_COLOR: 흑백·투명(PNG)·16비트 사진도 일반 컬러(BGR 8비트)로 맞춰 읽고, 휴대폰 사진의 회전 정보도 반영합니다.
img = cv2.imdecode(ff, cv2.IMREAD_COLOR) if ff.size > 0 else None # imdecode 하여 numpy 이미지 파일을 OpenCV 이미지로 불러옵니다.
if img is None:  # 빈 파일이거나 사진이 아닌 파일이면 여기서 멈춥니다.
    print('사진을 읽을 수 없습니다. 비어 있거나 사진(jpg, png 등)이 아닌 파일입니다:', img_path)
    sys.exit(1)
img = cv2.resize(img, dsize=(0, 0), fx=1.0, fy=1.0, interpolation=cv2.INTER_LINEAR) # 이미지 크기를 조절합니다. fx, fy의 비율로 조절가능하며 코드에서는 원래의 비율로 사용합니다.

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # 이미지에서 얼굴을 찾기 위해 회색조 처리합니다.

faces = face_cascade.detectMultiScale(gray, 1.2,5) # 여러 개의 얼굴을 찾습니다. 1.2는 스케일팩터(감도), 5는 minNeighbor(최소 이격 거리)을 나타냅니다.
eye_count = 0  # 찾은 눈의 개수를 셉니다.
for (x,y,w,h) in faces:  # 얼굴을 찾아 파란색으로 네모 표시를 합니다.
    cv2.rectangle(img, (x,y), (x+w, y+h), (255,0,0),2)

    roi_gray = gray[y:y+h, x:x+w]
    roi_color = img[y:y+h, x:x+w]
    eyes = eye_cascade.detectMultiScale(roi_gray)
    eye_count += len(eyes)
    for (ex, ey, ew, eh) in eyes:    # 눈을 찾아 녹색 네모 표시를 합니다.
        cv2.rectangle(roi_color, (ex,ey), (ex+ew, ey+eh),(0,255,0),2)

print('찾은 얼굴:', len(faces), '개 / 찾은 눈:', eye_count, '개')

# 결과 사진을 원본 사진 옆에 '사진이름_얼굴찾기.jpg'로 저장합니다. (imencode + tofile은 한글 경로에도 저장됩니다)
out_path = os.path.splitext(img_path)[0] + '_얼굴찾기.jpg'
try:
    cv2.imencode('.jpg', img)[1].tofile(out_path)
    print('결과 사진을 저장했습니다:', out_path)
except OSError:
    print('결과 사진을 저장하지 못했습니다(폴더에 쓰기 권한이 없을 수 있습니다):', out_path)

# 화면(모니터)이 없는 환경(서버, Colab 등)에서는 창을 띄우지 않고 파일로만 확인합니다.
if sys.platform.startswith('linux') and not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
    print('화면이 없는 환경이라 창은 띄우지 않았습니다. 저장된 결과 사진 파일을 열어 확인하세요.')
else:
    try:
        # 사진이 화면보다 크면 보여줄 때만 줄입니다. (저장된 파일은 원래 크기 그대로입니다)
        scale = min(1.0, 1280 / img.shape[1], 680 / img.shape[0])
        show = cv2.resize(img, (max(1, int(img.shape[1] * scale)), max(1, int(img.shape[0] * scale))), interpolation=cv2.INTER_AREA)
        cv2.imshow('face find', show)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    except Exception:  # 창을 띄울 수 없는 환경(Colab, headless OpenCV 등)
        print('이 환경에서는 창을 띄울 수 없어 결과를 파일로만 저장했습니다.')
