"""Used by the app (Patient management): Mazen's enroll.py, with its window kept in front of the browser."""
import sys

import cv2

import enroll

WINDOW = "LifeLink - Face Enrollment"   # the window name enroll.py uses

if __name__ == "__main__":
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.moveWindow(WINDOW, 60, 60)
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 1)
    sys.exit(enroll.main())
