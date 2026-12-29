"""Real Windows sharing-lock regression on temporary evidence, never user clips."""
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ai.evidence import EvidenceManager


def main():
    if os.name != "nt":
        raise RuntimeError("This validation requires Windows sharing semantics")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.argtypes = [wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,ctypes.c_void_p,wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE]
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    def lock(path):
        handle = kernel.CreateFileW(str(path),0x80000000,1|2,None,3,0x80,None)
        if handle == ctypes.c_void_p(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        return handle
    report = []
    with tempfile.TemporaryDirectory(prefix="ibvap-evidence-sharing-") as folder:
        for transient in (True,False):
            event_id = "transient" if transient else "persistent"
            root = Path(folder)/event_id
            manager = EvidenceManager(str(root),2,before_seconds=1,after_seconds=0)
            frame = np.zeros((60,80,3),np.uint8)
            manager.add_frame(frame)
            manager.capture({"event_id":event_id},frame)
            directory = root/event_id
            handle = lock(directory/"clip-status.json")
            release = None
            try:
                if transient:
                    def close_later():
                        time.sleep(.06)
                        kernel.CloseHandle(handle)
                    release = threading.Thread(target=close_later)
                    release.start()
                started = time.monotonic()
                manager.add_frame(frame)
                elapsed = time.monotonic()-started
            finally:
                if release:
                    release.join(2)
                else:
                    kernel.CloseHandle(handle)
                manager.close()
            if transient:
                cap = cv2.VideoCapture(str(directory/"incident.mp4"))
                decoded,_ = cap.read()
                cap.release()
                state = json.loads((directory/"clip-status.json").read_text())["state"]
                passed = state=="ready" and bool(decoded) and manager.error_count==0
            else:
                state = "failure retained in diagnostics"
                passed = manager.error_count==1 and manager.last_failure is not None and (directory/"snapshot.jpg").is_file() and not (directory/"incident.mp4").exists()
            report.append({"check":event_id+" Windows rename lock", "passed":passed,
                           "elapsed_seconds":round(elapsed,3),"state":state,"errors":manager.error_count})
    (ROOT/"outputs/evidence_lock_validation.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    return 0 if all(item["passed"] for item in report) else 1


if __name__ == "__main__":
    raise SystemExit(main())
