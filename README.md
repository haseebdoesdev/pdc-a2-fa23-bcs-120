# PDC Assignment 2 — Food-101 multi-GPU training + Jenkins retraining (FA23-BCS-120)

| Item | Value |
|---|---|
| Student | ABDUL HASEEB — FA23-BCS-120 |
| Model | ResNet-50 (ImageNet `IMAGENET1K_V2`) fine-tuned with PyTorch **DistributedDataParallel** on Kaggle **GPU T4 x2** |
| Kaggle kernel | `abdulhaseeb266/fa23-bcs-120-food101-train` |
| Kaggle datasets (private) | `abdulhaseeb266/fa23-bcs-120-batches`, `abdulhaseeb266/fa23-bcs-120-checkpoint` |
| Docker Hub | `<dockerhub-user>/fa23-bcs-120-food101` (`:latest` + `:build-N`) |
| App | `http://<vm-ip>:8000/accuracy`, `POST http://<vm-ip>:8000/predict` |
| Jenkins | `http://<vm-ip>:8080/` (Freestyle job, anonymous read) |

## Repository layout

```
config/FA23-BCS-120.json   my split config (seed 726590325)
split.py                   instructor's split script (unchanged, Appendix A)
data/                      data batches pushed by the grader (data/batch_01.csv: image_id,label)
kaggle/train.py            training script run on Kaggle (first run + retrain)
kaggle/kernel-metadata.json
app/                       FastAPI service (/accuracy, /predict)
Dockerfile
jenkins/build.sh           the Jenkins "Execute shell" build step
scripts/                   VM setup, Kaggle dataset creation, test-batch + grader-check helpers
```

## How it works

1. **Split** — `train.py` rebuilds the split with the exact `split.py` code and my seed, so it trains on
   `train.txt` (70,700) and measures top-1 accuracy on `test.txt` (20,200). The reserved 10 % is never touched.
   Images are read directly from the Kaggle dataset `dansbecker/food-101`; nothing is downloaded.
2. **First run** (checkpoint dataset has no `model.pt`): ResNet-50, all of `train.txt`, 15–20 epochs
   (chosen after epoch 1 to target ~1 h), SGD + nesterov, cosine LR, 1-epoch warm-up, label smoothing 0.1,
   AMP fp16, channels-last, one DDP process per GPU. Before that, one epoch on **1 GPU** is timed so
   `metrics.json → speedup_bench` holds the 1-GPU vs 2-GPU epoch time.
3. **Retrain** (checkpoint has `model.pt`): load it, 5 epochs on the batch rows (label taken from the
   `label` column) + 30,000 random `train.txt` images, LR 0.004, then evaluate on `test.txt`.
4. `metrics.json` (`accuracy`, `model_version`, `trained_on_batch`, `gpus`, `train_minutes`, `student_id`, …)
   is baked into the Docker image next to `model.pt`; `/accuracy` returns exactly the six required fields.
   `gpus` / `train_minutes` always describe the first full training run.

## Jenkins pipeline (`jenkins/build.sh`)

On every push (GitHub webhook → `http://<jenkins-ip>:8080/github-webhook/`):

1. `git diff --name-only HEAD~1 HEAD -- data/` → no new CSV ⇒ stop (success).
2. Upload the batch (+ `latest.json` with batch name and `build-$BUILD_NUMBER`) as a new version of
   `fa23-bcs-120-batches`; wait until `kaggle datasets status` is `ready` and the version number increased.
3. `kaggle kernels push -p kaggle/ --accelerator NvidiaTeslaT4` (GPU T4 x2).
4. Poll `kaggle kernels status` every 30 s, 40-min timeout, fail on error.
5. `kaggle kernels output` → `model.pt`, `metrics.json`.
6. **Gate**: new accuracy vs `curl $APP_URL/accuracy` (0 if the app is down).
   * better → upload `model.pt` + `metrics.json` as a new checkpoint version, `docker build`, push
     `:latest` and `:build-$BUILD_NUMBER`, `docker rm -f` + `docker run -d --restart always -p 8000:8000`,
     print **`model deployed`**;
   * otherwise print **`model rejected`** and exit 0 (nothing deployed).

## Setup (one time)

### 1. Kaggle
* Phone-verify the account (GPU + internet), create an API token (Settings → API → *Create New Token*).
* `bash scripts/create_kaggle_datasets.sh` — creates the two private datasets (done).

### 2. VM (AWS EC2, Ubuntu 24.04, t3.medium 4 GB, 30 GB disk)
* Security group inbound: TCP 22, 8080, 8000.
* `git clone https://github.com/<github-user>/pdc-a2-fa23-bcs-120 && sudo bash pdc-a2-fa23-bcs-120/scripts/setup_vm.sh`
  (Docker, Jenkins LTS, Java 21, Kaggle CLI, 2 GB swap).

### 3. Jenkins (`http://<vm-ip>:8080`)
* Install suggested plugins (includes Git, GitHub, Credentials Binding).
* **Credentials** (Manage Jenkins → Credentials → global):
  * `kaggle-token` — *Secret text* — the Kaggle `KGAT_…` token.
  * `dockerhub` — *Username with password* — Docker Hub user + access token (Read/Write/Delete).
* **New Item → Freestyle project** `pdc-a2-fa23-bcs-120`:
  * Source Code Management: Git, `https://github.com/<github-user>/pdc-a2-fa23-bcs-120.git`, branch `*/main`.
  * Build Triggers: ☑ *GitHub hook trigger for GITScm polling*.
  * Build Environment: ☑ *Use secret text(s) or file(s)* → Secret text `KAGGLE_API_TOKEN` = `kaggle-token`;
    Username and password (separated) `DOCKERHUB_USER` / `DOCKERHUB_TOKEN` = `dockerhub`.
  * Build Steps → Execute shell: `bash jenkins/build.sh`
* Security: Manage Jenkins → Security → Authorization → *Logged-in users can do anything* + ☑ *Allow anonymous read access*.
* GitHub repo → Settings → Webhooks → `http://<vm-ip>:8080/github-webhook/`, content type `application/json`, push events.

### 4. Part-I first training + first deployment
Either run the first training through Jenkins once (temporarily add env `BOOTSTRAP=1`, e.g. a *This project is
parameterized* string parameter, and click *Build*), or on the VM:

```bash
export KAGGLE_API_TOKEN=KGAT_... DOCKERHUB_USER=... DOCKERHUB_TOKEN=...
BOOTSTRAP=1 BUILD_NUMBER=0 bash jenkins/build.sh     # ≈ 70 min: trains, deploys :latest + :build-0
```

### 5. Test the loop
```bash
python scripts/make_test_batch.py train.txt data/batch_test01.csv 1000
git add data/batch_test01.csv && git commit -m "test batch" && git push   # Jenkins should start
```

## Endpoints

```bash
curl http://<vm-ip>:8000/accuracy
# {"accuracy": 0.86, "model_version": "build-0", "trained_on_batch": "none", "gpus": 2, "train_minutes": 52.3, "student_id": "FA23-BCS-120"}
curl -F image=@apple_pie.jpg http://<vm-ip>:8000/predict
# {"label": "apple_pie", "confidence": 0.93}
```
