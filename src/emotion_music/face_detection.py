# face detection using haar cascade, same as original project
# opencv is imported inside functions so other files work without opencv also

from pathlib import Path

from .config import ORIGINAL_CASCADE_NAME, PROJECT_ROOT


class FaceDetectionUnavailable(RuntimeError):
    pass


def find_cascade_path(explicit_path=None):
    # first check in project folder and models folder
    # if not found there, use the xml file that comes with opencv
    candidates = []
    if explicit_path:
        candidates.append(Path(explicit_path))
    candidates.append(PROJECT_ROOT / ORIGINAL_CASCADE_NAME)
    candidates.append(PROJECT_ROOT / "models" / ORIGINAL_CASCADE_NAME)

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    try:
        import cv2
    except ImportError as exc:
        raise FaceDetectionUnavailable(
            "OpenCV is not installed. Install requirements.txt "
            "(pip install opencv-python) to detect faces.") from exc

    bundled = Path(cv2.data.haarcascades) / ORIGINAL_CASCADE_NAME
    if bundled.is_file():
        return bundled
    raise FaceDetectionUnavailable(
        f"Could not find {ORIGINAL_CASCADE_NAME}. It normally ships with "
        "OpenCV (cv2.data.haarcascades); you can also place the XML file in "
        "the project root, like the original project did.")


class HaarFaceDetector:
    def __init__(self, cascade_path=None):
        try:
            import cv2
        except ImportError as exc:
            raise FaceDetectionUnavailable(
                "OpenCV is not installed. Install requirements.txt "
                "(pip install opencv-python) to detect faces.") from exc

        self.cv2 = cv2
        path = find_cascade_path(cascade_path)
        self.classifier = cv2.CascadeClassifier(str(path))
        if self.classifier.empty():
            raise FaceDetectionUnavailable(f"Failed to load Haar cascade: {path}")

    def detect(self, gray_image):
        # returns list of face boxes like [(x, y, w, h), ...]
        faces = self.classifier.detectMultiScale(
            gray_image,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
            flags=self.cv2.CASCADE_SCALE_IMAGE,
        )
        if faces is None or len(faces) == 0:
            return []
        return [tuple(int(v) for v in box) for box in faces]


def load_grayscale_image(image_path):
    # read image in gray scale, model needs gray image only
    try:
        import cv2
    except ImportError as exc:
        raise FaceDetectionUnavailable(
            "OpenCV is not installed. Install requirements.txt "
            "(pip install opencv-python) to load images.") from exc

    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Could not read image file: {image_path}")
    return image
