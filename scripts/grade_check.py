"""Imitates the grader: GET /accuracy and POST N images from test.txt to /predict.
Usage: python scripts/grade_check.py http://<vm-ip>:8000 test.txt <food-101 dir with images/> [n=200]
Needs `requests`. Images are only needed locally for this check (e.g. inside a Kaggle notebook)."""
import random, sys
from pathlib import Path
import requests

url, test_txt, food = sys.argv[1].rstrip("/"), sys.argv[2], Path(sys.argv[3])
n = int(sys.argv[4]) if len(sys.argv) > 4 else 200
acc = requests.get(f"{url}/accuracy", timeout=10).json()
print("/accuracy ->", acc)
ids = random.Random(0).sample([l.strip() for l in open(test_txt) if l.strip()], n)
ok = 0
for i, rid in enumerate(ids, 1):
    with open(food / "images" / f"{rid}.jpg", "rb") as f:
        r = requests.post(f"{url}/predict", files={"image": f}, timeout=30).json()
    ok += r["label"] == rid.split("/")[0]
    if i % 50 == 0: print(f"{i}/{n}  running acc={ok / i:.3f}")
pa = ok / n
print(f"/predict accuracy on {n} test images = {pa:.3f}  reported = {acc['accuracy']:.3f}  "
      f"gap = {abs(pa - acc['accuracy']) * 100:.1f} pp  -> {'PASS' if pa >= 0.65 and abs(pa - acc['accuracy']) <= 0.08 else 'FAIL'}")
