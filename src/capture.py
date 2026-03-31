"""
Luxray Vision — Camera Capture
Thin wrapper around cv2.VideoCapture with graceful error handling.
"""

import sys
import cv2
import numpy as np
from typing import Optional


class CameraCapture:
    """
    Opens a webcam and provides a clean interface to read frames.

    Parameters
    ----------
    camera_index : int
        Index passed to cv2.VideoCapture (0 = default webcam).
    width, height : int
        Requested capture resolution.  The driver may choose a different
        resolution if the requested one is not supported.
    """

    def __init__(
        self,
        camera_index: int = 0,
        width:  int = 1280,
        height: int = 720,
    ) -> None:
        # On Windows, CAP_DSHOW is required for virtual cameras (Iriun, OBS, etc.)
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY

        # If the requested index works, use it directly.
        # Otherwise scan indices 0-9 automatically and pick the first that
        # returns a real frame (skips indices that open but give no image).
        cap = cv2.VideoCapture(camera_index, backend)
        if cap.isOpened() and self._can_read(cap):
            self.cap = cap
            self.camera_index = camera_index
        else:
            cap.release()
            print(f"  Camera index {camera_index} not available — scanning…")
            self.cap = None
            for idx in range(10):
                if idx == camera_index:
                    continue
                probe = cv2.VideoCapture(idx, backend)
                if probe.isOpened() and self._can_read(probe):
                    print(f"  Found camera at index {idx}.")
                    self.cap = probe
                    self.camera_index = idx
                    break
                probe.release()

        if self.cap is None or not self.cap.isOpened():
            raise RuntimeError(
                "No working camera found (indices 0-9).\n"
                "Tips:\n"
                "  • Open Iriun Webcam on your phone and start the PC driver.\n"
                "  • Both devices must be on the same Wi-Fi (or use USB).\n"
                "  • Make sure no other app is blocking the camera."
            )

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        # Discard the first few frames — virtual cameras (Iriun, OBS) often
        # return black frames while the stream is still initialising.
        for _ in range(10):
            self.cap.read()

    # ------------------------------------------------------------------
    @staticmethod
    def _can_read(cap: cv2.VideoCapture) -> bool:
        """Return True only if the capture actually delivers a frame."""
        ret, _ = cap.read()
        return ret

    # ------------------------------------------------------------------
    def read_frame(self) -> Optional[np.ndarray]:
        """
        Read one frame from the camera.
        Returns the BGR frame, or *None* if the read failed.
        """
        ret, frame = self.cap.read()
        return frame if ret else None

    # ------------------------------------------------------------------
    def release(self) -> None:
        """Release the camera resource."""
        if self.cap.isOpened():
            self.cap.release()

    # ------------------------------------------------------------------
    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.release()
