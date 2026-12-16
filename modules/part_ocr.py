"""Part numbers: reading them from photos (EasyOCR / QR) and comparing them."""
import re

import cv2


def load_reader():
    """Create the EasyOCR reader. The first call downloads the models (internet needed)."""
    import easyocr  # slow import, so only done when it is needed

    # verbose=False also avoids a progress-bar crash on some Windows consoles.
    return easyocr.Reader(["en"], gpu=False, verbose=False)


def read_numbers(reader, img):
    """Return the texts that contain a digit, most confident first."""
    found = reader.readtext(img, allowlist="0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ-/")
    found = [(text, float(conf)) for _, text, conf in found if re.search(r"\d", text)]
    return sorted(found, key=lambda f: -f[1])


def normalise(number):
    """Ignore case, spaces and punctuation: ' mt-4821 ' -> 'MT4821'."""
    return re.sub(r"[^A-Z0-9]", "", number.upper())


def numbers_match(a, b):
    a, b = normalise(a), normalise(b)
    if not a or not b:
        raise ValueError("Both part numbers are needed.")
    return a == b


def read_qr(img):
    """Text of the QR code in the image, or '' if none was found."""
    text, _, _ = cv2.QRCodeDetector().detectAndDecode(img)
    return text.strip()
