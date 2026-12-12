"""Make a small test batch (data/batch_XX.csv) from YOUR OWN train.txt to test the pipeline.
Usage: python scripts/make_test_batch.py train.txt data/batch_test01.csv [rows=1000] [seed=1]
(The grader's real batch comes from the reserved 10%; never use test.txt here.)"""
import csv, random, sys

src, dst = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1
ids = [l.strip() for l in open(src) if l.strip()]
rows = random.Random(seed).sample(ids, min(n, len(ids)))
with open(dst, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["image_id", "label"])
    for r in rows:
        w.writerow([r, r.split("/")[0]])
print(f"wrote {len(rows)} rows to {dst}")
