# Churn MLOps — End-to-End Customer Churn Prediction & Automation

A complete, beginner-friendly **MLOps** project that predicts whether a customer is likely to leave (**churn**), serves predictions through a web app, monitors real-world data for **data drift**, and automatically retrains and deploys improved models.

---

## 1. What is this project?

In any subscription or e-commerce business, **customer churn** means a customer stops buying or cancels their service.

Instead of just training a machine learning model once in a notebook and forgetting about it, this project builds the **full production lifecycle** around the model:

1. **Train & Track** — Train a churn prediction model and log its metrics in **MLflow**.
2. **Quality Gate** — Automatically check if the new model is good enough before it reaches users.
3. **Serve** — Expose the approved model as a fast REST API (**Model API**).
4. **Use in an App** — A **Retention Web App** calls the API, shows churn risk in a UI, and saves customer records in a database (**SQLite** locally, **PostgreSQL** in Docker/Kubernetes).
5. **Monitor & Detect Drift** — Compare live customer data against training data using **Evidently** to catch when customer behavior changes.
6. **Retrain & Redeploy** — Collect real outcomes from the app, version new data with **DVC**, retrain automatically, and roll out the updated model via **GitOps (ArgoCD + Helm)**.

---

## 2. Visual Overview (How Everything Connects)

```mermaid
flowchart LR
    A["1. Training Data<br/>data/customers.csv<br/>(versioned with DVC)"] --> B["2. Train Model<br/>src/train.py<br/>(RandomForest)"]
    B --> C["3. MLflow Registry<br/>Metrics & Artifacts"]
    C --> D{"4. Quality Gate<br/>src/gate.py<br/>AUC >= 0.75?"}
    D -- Yes --> E["Promote to<br/>@production"]
    D -- No --> F["Reject<br/>(Keep old model)"]

    E --> G["5. Model API<br/>src/app.py<br/>POST /predict (:8000)"]
    H["6. Retention Web App<br/>app/main.py (:8080)<br/>UI + Postgres/SQLite"] <-->|HTTP| G
    H --> I["7. Drift Check<br/>app/drift_check.py<br/>(Evidently KS test)"]
    I -- "Drift detected" --> J["8. Automated Retrain<br/>GitHub Actions + K8s Job"]
    H -- "Export labeled<br/>outcomes" --> A
    J --> B
```

### Quick ASCII Flow

```text
data/customers.csv ──(DVC)──> Azure Blob Storage       (versioned training data)
       │
  src/train.py ──> MLflow Registry ──(src/gate.py)──> @production alias (AUC >= 0.75)
       │
  src/app.py   FastAPI  POST /predict  (:8000)        (Model API, image: churn-api)
       ▲
       │ HTTP
  app/         Retention App (:8080) + Postgres       (Web UI, image: churn-app)
       │   ├── Add customer -> predict -> save to DB
       │   ├── Drift page: compare live DB vs reference CSV (Evidently)
       │   └── Export labeled outcomes -> DVC push -> retrain -> redeploy
```

---

## 3. How It Works Step by Step (What Happens & Why)

### Step 1: Data & Versioning (`src/generate_data.py`, `data/`)
- **What:** Generates synthetic customer data (`data/customers.csv`, 5,000 rows) with 5 features:
  - `tenure_months` — how long the customer has been with the business
  - `monthly_spend` — average monthly spending
  - `num_orders` — number of orders placed
  - `support_tickets` — number of support tickets raised
  - `days_since_last_order` — days since their most recent order
  - Target label: `churned` (`1` = left, `0` = stayed)
- **Why:** In real MLOps, datasets change over time. **DVC** tracks dataset versions in Git (`.dvc` pointer files) while storing the actual CSV files in **Azure Blob Storage**.

### Step 2: Model Training (`src/train.py`)
- **What:** Loads `data/customers.csv` (plus `data/labeled.csv` if available), splits 80/20 stratified, trains a `RandomForestClassifier` (`n_estimators=200`, `max_depth=8`), and logs `accuracy`, `f1`, and `auc` to **MLflow** under experiment `"churn"`.
- **Why:** Every training run is reproducible and recorded so you can compare experiments and trace which data produced which model.

### Step 3: Quality Gate & Rollback (`src/gate.py`, `src/rollback.py`)
- **What:** `src/gate.py` inspects the latest registered version of `churn-model` in MLflow. If `auc >= 0.75`, it assigns the `@production` alias and tags it `validated=true`. Otherwise, it exits with an error and leaves the previous `@production` model untouched.
- **Why:** Prevents a bad or broken model from ever reaching production users. If a promoted model still misbehaves, `src/rollback.py` switches `@production` back to an older version.

### Step 4: Model Serving API (`src/app.py`)
- **What:** A lightweight **FastAPI** service on port `8000` that loads `models:/churn-model@production` at startup and exposes:
  - `POST /predict` — accepts the 5 customer features and returns `{"churn": 0|1, "score": float}`
  - `GET /health` — health check for Docker/Kubernetes
  - `GET /metrics` — Prometheus metrics (request count, latency, etc.)
- **Why:** Separating the ML model into its own API lets the web app and ML model scale, update, and restart independently.

### Step 5: Retention Web App (`app/`)
- **What:** A FastAPI + HTML web application on port `8080` backed by SQLite (local) or PostgreSQL (Compose/Kubernetes). Users can:
  - Enter a customer's details and get an instant churn prediction.
  - View saved customers and record their **actual outcome** later (`Churned` or `Stayed`).
  - **Simulate traffic** (`shift=0` for normal customers, `shift=40` to simulate customers who haven't ordered in 40+ days).
  - Run **Drift Detection** and inspect visual HTML reports.
- **Why:** Real feedback (`actual_churned`) collected in the app becomes the labeled dataset for future retraining.

### Step 6: Data Drift Detection (`app/drift_check.py`)
- **What:** Compares the most recent live customers in the database (default window: `200`, minimum: `30`) against the training reference CSV using **Evidently**'s Kolmogorov-Smirnov (KS) statistical test (`p < 0.01`). If at least 20% of columns (1 out of 5) drift, it flags `dataset_drift: true`.
- **Why:** If customer behavior shifts (for example, `days_since_last_order` jumps by +40 days), the model's accuracy will degrade. Drift detection catches this early before business metrics drop.

### Step 7: Automated Retraining Loop
- **`scripts/refresh_data.py` + `data-refresh.yml`:** Exports customers with known `actual_churned` outcomes from `/export/labeled.csv`, versions `data/labeled.csv` with DVC, and triggers retraining.
- **`k8s/drift-cron.yaml`:** Runs daily at 2 AM in Kubernetes, triggers `/drift/run`, checks `/api/drift/latest`, and dispatches `retrain.yml` if drift is detected.
- **`retrain.yml`:** Pulls latest DVC data, builds the training image, runs `k8s/train-job.yaml` (`train.py` + `gate.py`), restarts `churn-api` pods to load the new `@production` model, and rebuilds `churn-app` with the updated reference data. (Includes a 3-day cooldown so daily drift alerts don't trigger redundant retrains.)

---

## 4. File-by-File Guide (What Each File Does)

### Machine Learning & Model API (`src/`)
| File | What it does |
|---|---|
| `src/generate_data.py` | Generates synthetic customer data (`data/customers.csv`, 5,000 rows) with 5 features and a `churned` label. |
| `src/train.py` | Loads `customers.csv` (plus `labeled.csv` if present), trains a `RandomForestClassifier`, logs metrics (`accuracy`, `f1`, `auc`) and the model to MLflow, and saves feature names to `models/feature_names.pkl`. |
| `src/gate.py` | Quality gate: checks the latest `churn-model` version in MLflow; if `auc >= 0.75`, promotes it to the `@production` alias and tags `validated=true`. Exits with code 1 if it fails. |
| `src/rollback.py` | Safety rollback: switches the `@production` alias back to an earlier model version (or a specific version passed as an argument). |
| `src/check_model.py` | Utility script to print all registered versions of `churn-model`, their stages, and aliases in MLflow. |
| `src/app.py` | **Model API** (FastAPI on port `8000`): loads `models:/churn-model@production` at startup and exposes `POST /predict`, `GET /health`, and `GET /metrics` (Prometheus). |

### Retention Web App (`app/`)
| File | What it does |
|---|---|
| `app/main.py` | **Retention Web App** (FastAPI on port `8080`): serves the HTML UI, calls the Model API (`/predict`), saves customers to DB, simulates traffic (`/simulate`), triggers drift checks (`/drift/run`, `/api/drift/latest`), and exports labeled outcomes (`/export/labeled.csv`). |
| `app/db.py` | SQLAlchemy database setup (defaults to local SQLite `app.db`; uses `DATABASE_URL` for PostgreSQL in Compose/Kubernetes) with startup retry logic. |
| `app/models.py` | Database table definitions: `Customer` (features, predicted score/risk, `actual_churned` outcome) and `DriftRun` (drift summary and full HTML report). |
| `app/drift_check.py` | Runs Evidently `DataDriftPreset` (Kolmogorov-Smirnov test, `p < 0.01`, `drift_share=0.2`) comparing live DB customers against the training reference CSV. |
| `app/templates/base.html` | Shared HTML layout and navigation bar (`Add customer`, `Customers`, `Drift`). |
| `app/templates/index.html` | Home page: form to predict & save a single customer, plus the **Simulate traffic** form (`shift=0` normal, `shift=40` drift). |
| `app/templates/customers.html` | Lists the latest 100 customers and lets you mark each customer's actual outcome (`Churned` / `Stayed`) for future retraining. |
| `app/templates/drift.html` | Drift dashboard: button to run a drift check, per-column p-values, links to full Evidently HTML reports, and past run history. |
| `app/requirements.txt` | Python dependencies needed only by the Retention Web App. |
| `app/Dockerfile` | Builds the `churn-app` container image (copies `app/` and reference `data/` into `/srv/ref/`). |

### Helper Scripts (`scripts/`) & Root Files
| File | What it does |
|---|---|
| `scripts/start_mlflow.sh` | Starts the local MLflow tracking server on port `5001` with `--allowed-hosts` configured for Docker and localhost. |
| `scripts/run_api.sh` | Runs the `churn-api:v1` Docker container locally, verifies MLflow connectivity, and waits for `/health`. |
| `scripts/refresh_data.py` | Calls `/export/labeled.csv` on the Retention App and writes `data/labeled.csv` if at least `MIN_LABELED_ROWS` (default 50) exist. |
| `Dockerfile` | Builds the `churn-api` container image (`uvicorn src.app:app` on port `8000`). |
| `Dockerfile.train` | Builds the `churn-train` container image (`src/train.py && src/gate.py` with `data/` baked in). |
| `mlflow/Dockerfile` | Builds the custom `mlflow-server` image with `psycopg2-binary` and `azure-storage-blob` support. |
| `docker-compose.yml` | Runs the full local stack: MLflow (`5001`), Model API (`8000`), Postgres (`5432`), Retention App (`8080`), Prometheus (`9090`), Grafana (`3000`). |
| `monitoring/prometheus.yml` | Prometheus scrape config for local Docker Compose (`api:8000/metrics`). |
| `requirements.txt` | Full Python dependencies for training, MLflow, DVC, Evidently, and the Model API (`pandas<3` and `evidently<0.7` pinned). |
| `install.sh` | Ubuntu setup script to install Python 3.11, Docker, Azure CLI, `kubectl`, and Helm on a fresh VM. |

### Kubernetes & Helm (`k8s/`, `helm/churn/`)
| File | What it does |
|---|---|
| `helm/churn/Chart.yaml` | Helm chart metadata for `churn-api`. |
| `helm/churn/values.yaml` | Configurable values for `churn-api` (image repo/tag, replica count, `mlflowUri`, `modelUri`). CI updates `tag` here. |
| `helm/churn/templates/deployment.yaml` | Kubernetes Deployment template for `churn-api` with readiness probe and resource limits. |
| `helm/churn/templates/service.yaml` | Kubernetes `LoadBalancer` Service exposing `churn-api` on port `80` -> `8000`. |
| `k8s/mlflow.yaml` | Deploys MLflow server + ClusterIP Service in namespace `mlops`, backed by Azure Postgres and Azure Blob. |
| `k8s/train-job.yaml` | Kubernetes `Job` (`churn-train`) that runs `train.py && gate.py` (`backoffLimit: 0` so failed gates don't retry). |
| `k8s/app/app.yaml` | Deployment + `LoadBalancer` Service for `churn-app` (Retention Web App). CI updates the image tag here. |
| `k8s/argocd-app.yaml` | ArgoCD `Application` that auto-syncs `helm/churn` to the `mlops` namespace. |
| `k8s/argocd-churn-app.yaml` | ArgoCD `Application` that auto-syncs `k8s/app` to the `mlops` namespace. |
| `k8s/servicemonitor.yaml` | Prometheus `ServiceMonitor` so `kube-prom` scrapes `/metrics` from `churn-api` every 15s. |
| `k8s/drift-cron.yaml` | Kubernetes `CronJob` (daily 2 AM) that triggers `/drift/run` on `churn-app` and dispatches `retrain.yml` if drift is detected. |

### CI/CD & Automation (`.github/workflows/`, `azure-pipelines.yml`)
| File | What it does |
|---|---|
| `.github/workflows/train-deploy.yml` | On push to `main`: pulls DVC data, builds `churn-api` & `churn-train` in ACR, updates tag in `helm/churn/values.yaml`. |
| `.github/workflows/app-deploy.yml` | On push to `app/**` or after retrain: pulls DVC data, builds `churn-app` in ACR, updates tag in `k8s/app/app.yaml`. |
| `.github/workflows/data-refresh.yml` | Daily 23:30 IST: exports labeled outcomes from `churn-app`, versions `data/labeled.csv` with DVC, pushes to Blob + Git, triggers `retrain.yml`. |
| `.github/workflows/retrain.yml` | Weekly / on drift / on data refresh: runs `k8s/train-job.yaml` on AKS, rolling-restarts `churn-api` pods, triggers `app-deploy.yml`. |
| `azure-pipelines.yml` | Azure DevOps equivalent of `train-deploy.yml` (uses variable group `mlops-secrets` and service connection `sc-mlops`). |

---

## 5. How to Run Locally

### Option A: Quickest Local Run (Python, no Kubernetes)

1. **Create a virtual environment and install dependencies:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Generate sample training data:**
   ```bash
   python src/generate_data.py
   ```

3. **Start MLflow server (Terminal 1):**
   ```bash
   ./scripts/start_mlflow.sh
   # MLflow UI available at http://localhost:5001
   ```

4. **Train the model and pass the quality gate (Terminal 2):**
   ```bash
   MLFLOW_URI=http://localhost:5001 python src/train.py
   MLFLOW_URI=http://localhost:5001 python src/gate.py
   ```

5. **Start the Model API (Terminal 2):**
   ```bash
   MLFLOW_URI=http://localhost:5001 uvicorn src.app:app --port 8000
   # API docs at http://localhost:8000/docs
   ```

6. **Start the Retention Web App (Terminal 3):**
   ```bash
   pip install -r app/requirements.txt
   REFERENCE_CSV=data/customers.csv MODEL_API_URL=http://localhost:8000 \
     uvicorn app.main:app --port 8080
   # Web UI at http://localhost:8080
   ```
   > By default this uses a local SQLite file (`app.db`).

---

### Option B: Full Local Stack with Docker Compose

This runs **MLflow**, **Model API**, **PostgreSQL**, **Retention App**, **Prometheus**, and **Grafana** together:

1. **Start MLflow, train & promote a model first** (or start MLflow via compose and train against `http://localhost:5001`):
   ```bash
   docker compose up -d mlflow
   MLFLOW_URI=http://localhost:5001 python src/train.py
   MLFLOW_URI=http://localhost:5001 python src/gate.py
   ```

2. **Build the Model API image and launch the full stack:**
   ```bash
   docker build -t churn-api:v1 .
   docker compose up -d
   ```

3. **Open the services:**
   - Retention Web App: `http://localhost:8080`
   - Model API Docs: `http://localhost:8000/docs`
   - MLflow UI: `http://localhost:5001`
   - Prometheus: `http://localhost:9090`
   - Grafana: `http://localhost:3000`

   *(If running the Model API on your host via `./scripts/run_api.sh` instead of Compose, start the app with `MODEL_API_URL=http://host.docker.internal:8000 docker compose up -d postgres app`.)*

---

### Try the Data Drift Demo

Once the Retention App is running on `http://localhost:8080`:
1. On the home page, use **Simulate traffic** with `How many = 200` and `Shift = 0`, then click **Simulate**.
2. Go to the **Drift** page and click **Run drift check** → you should see **No dataset drift**.
3. Go back to the home page, **Simulate traffic** with `How many = 200` and `Shift = 40`.
4. Go to the **Drift** page and click **Run drift check** → you should see **DRIFT DETECTED** on `days_since_last_order`, along with an interactive Evidently report.

---

## 6. How to Deploy to Production (Step-by-Step Deployment Flow)

Follow this exact order so every service has what it depends on before starting:

```mermaid
flowchart TD
    S1["1. Cloud Infra<br/>Create ACR, AKS, Blob Storage & Azure Postgres"] --> S2["2. Repo & Data<br/>Replace placeholders & push data via DVC"]
    S2 --> S3["3. Cluster Add-ons<br/>Create 'mlops' ns, install ArgoCD & Prometheus"]
    S3 --> S4["4. K8s Secrets<br/>mlflow-secrets, app-secrets, gh-dispatch"]
    S4 --> S5["5. Initial Docker Images<br/>Build & push mlflow, train, api, app to ACR"]
    S5 --> S6["6. Deploy MLflow & Train<br/>k8s/mlflow.yaml -> k8s/train-job.yaml (@production)"]
    S6 --> S7["7. Deploy Apps & Monitoring<br/>ArgoCD (churn-api + churn-app), ServiceMonitor, Drift Cron"]
    S7 --> S8["8. Enable CI/CD<br/>Add GitHub Actions secrets for hands-free updates"]
```

### What You Need to Change Before Deploying (File-by-File)

Before running the deployment steps, update these placeholders and environment-specific names to match your Azure & GitHub setup:

| File | What to change | Example value |
|---|---|---|
| `helm/churn/values.yaml` | Replace `<ACR>` in `image.repo` | `mymlopsacr.azurecr.io/churn-api` |
| `k8s/app/app.yaml` | Replace `<ACR>` in `image` | `mymlopsacr.azurecr.io/churn-app:v1` |
| `k8s/train-job.yaml` | Replace `<ACR>` in `image` | `mymlopsacr.azurecr.io/churn-train:v1` |
| `k8s/mlflow.yaml` | Replace `<ACR>` in `image` and `<SA>` in `--artifacts-destination` | `mymlopsacr`, `mymlopsstorage` |
| `k8s/argocd-app.yaml` | Replace `<you>` in `repoURL` | `https://github.com/your-org/churn-mlops` |
| `k8s/argocd-churn-app.yaml` | Replace `<you>` in `repoURL` | `https://github.com/your-org/churn-mlops` |
| `k8s/drift-cron.yaml` | Replace `<you>` in `GH_REPO` | `your-org/churn-mlops` |
| `.github/workflows/retrain.yml` | Update `-g rg-mlops -n mlops-aks` if your Resource Group or AKS cluster has a different name | `-g my-rg -n my-aks` |
| `k8s/servicemonitor.yaml` | Update `labels: { release: kube-prom }` if your Prometheus Helm release has a different name | `release: prometheus` |
| `azure-pipelines.yml` *(only if using Azure DevOps)* | Update `group: mlops-secrets` and `azureSubscription: sc-mlops` to match your Azure DevOps Library & Service Connection | `my-secrets`, `my-sc` |

### Step 1: Provision Cloud Infrastructure
Create the Azure resources your cluster will use:
1. **Azure Container Registry (ACR)** — stores Docker images (`mlflow-server`, `churn-train`, `churn-api`, `churn-app`).
2. **Azure Kubernetes Service (AKS)** — runs all workloads (attach ACR to AKS so it can pull images).
3. **Azure Blob Storage** — stores DVC datasets and MLflow model artifacts.
4. **Azure PostgreSQL** — two databases (one for MLflow tracking, one for the Retention App).

### Step 2: Update Placeholders & Push Data
1. Replace placeholders in the repo and commit to `main`:
   - `<ACR>` in `helm/churn/values.yaml`, `k8s/app/app.yaml`, `k8s/mlflow.yaml`, `k8s/train-job.yaml`
   - `<SA>` (Storage Account name) in `k8s/mlflow.yaml`
   - `<you>` (GitHub username/org) in `k8s/argocd-app.yaml`, `k8s/argocd-churn-app.yaml`, `k8s/drift-cron.yaml`
2. Push your initial training data to Azure Blob with DVC:
   ```bash
   dvc remote modify --local azremote connection_string "<YOUR_BLOB_CONN_STR>"
   dvc add data/customers.csv
   dvc push
   git add data/customers.csv.dvc && git commit -m "track initial data" && git push
   ```

### Step 3: Install Cluster Prerequisites
Connect `kubectl` to your AKS cluster, create the `mlops` namespace, and install **ArgoCD** (into `argocd`) and **kube-prometheus-stack** (with release name `kube-prom`):
```bash
kubectl create namespace mlops
```

### Step 4: Create Kubernetes Secrets (never commit secrets to Git)
Create these secrets inside the `mlops` namespace:
- `mlflow-secrets` — keys: `PG_URI` (Postgres connection string for MLflow), `AZURE_STORAGE_CONNECTION_STRING`
- `app-secrets` — keys: `DATABASE_URL` (Postgres connection string for Retention App), `EXPORT_TOKEN` (optional token for `/export/labeled.csv`)
- `gh-dispatch` *(optional, for drift-triggered retraining)* — key: `GH_TOKEN` (GitHub PAT with `actions:write`)

### Step 5: Build & Push Initial Images to ACR
Build all 4 images in ACR before deploying pods:
```bash
az acr build --registry <ACR> --image mlflow-server:v1 mlflow/
az acr build --registry <ACR> --image churn-train:v1 -f Dockerfile.train .
az acr build --registry <ACR> --image churn-api:v1 .
az acr build --registry <ACR> --image churn-app:v1 -f app/Dockerfile .
```

### Step 6: Deploy MLflow & Run Initial Training
**Important:** `churn-api` loads `models:/churn-model@production` on startup, so MLflow and the first training job must run **before** `churn-api` starts:
```bash
# 1. Start MLflow server and wait until it is ready
kubectl apply -f k8s/mlflow.yaml
kubectl rollout status deployment/mlflow -n mlops

# 2. Run training + quality gate job (trains model & promotes to @production)
kubectl apply -f k8s/train-job.yaml
kubectl wait --for=condition=complete job/churn-train -n mlops --timeout=10m
```

### Step 7: Deploy Apps via ArgoCD & Enable Monitoring
Once `@production` exists in MLflow, deploy the API, Web App, Prometheus scraping, and nightly drift check:
```bash
# 1. Register ArgoCD GitOps apps (deploys churn-api via Helm and churn-app via k8s/app)
kubectl apply -f k8s/argocd-app.yaml
kubectl apply -f k8s/argocd-churn-app.yaml

# 2. Enable Prometheus metrics scraping & nightly drift check CronJob
kubectl apply -f k8s/servicemonitor.yaml
kubectl apply -f k8s/drift-cron.yaml
```
Check the external IP of `churn-app` (`kubectl get svc churn-app -n mlops`) and open it in your browser.

### Step 8: Configure CI/CD Automation
Add these secrets to your GitHub repository (`Settings -> Secrets and variables -> Actions`):
- `AZURE_CREDENTIALS` — Service principal JSON for `azure/login`
- `AZURE_STORAGE_CONNECTION_STRING` — DVC remote connection string
- `ACR_NAME` — Your Azure Container Registry name
- `APP_URL` — Public URL/IP of `churn-app` Service (from Step 7)
- `EXPORT_TOKEN` — Same token as in `app-secrets`

From this point on, code pushes, daily data exports, drift checks, and model retraining run automatically:

| Pipeline | Trigger | What It Does |
|---|---|---|
| `.github/workflows/train-deploy.yml` | Push to `main` | Pulls DVC data, builds `churn-api` & `churn-train` in ACR, bumps image tag in `helm/churn/values.yaml` (ArgoCD auto-syncs) |
| `.github/workflows/app-deploy.yml` | Push to `app/**` or after retrain | Pulls DVC reference data, builds `churn-app` in ACR, bumps image tag in `k8s/app/app.yaml` |
| `.github/workflows/data-refresh.yml` | Daily 23:30 IST (18:00 UTC) | Exports labeled outcomes from the app, updates `data/labeled.csv.dvc`, pushes to Blob + Git, triggers `retrain.yml` |
| `.github/workflows/retrain.yml` | Weekly, drift alert, data refresh, or manual | Pulls DVC data, runs `k8s/train-job.yaml` (train + gate), rolling-restarts `churn-api` pods, triggers `app-deploy.yml` |
| `k8s/drift-cron.yaml` | Daily 2 AM (in cluster) | Calls `/drift/run` on `churn-app` and dispatches `retrain.yml` if drift is detected (3-day cooldown) |
| `azure-pipelines.yml` | Push to `main` (Azure DevOps) | Alternative to `train-deploy.yml` for Azure DevOps users |

---

## 7. Important Notes

- **Dependency pins:** `evidently<0.7` and `pandas<3` are pinned in `requirements.txt` because `evidently 0.6` fails to import with `pandas 3`.
- **Secrets:** Never commit `.dvc/config.local` or Kubernetes secret manifests to Git.
- **Demo Notice:** The Retention Web App has no user authentication; do not expose it publicly with real customer data.
