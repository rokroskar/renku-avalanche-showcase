# Avalanche danger level forecasting — a Renku showcase

Predict the **dry-snow avalanche danger level** of the Swiss avalanche bulletin from automated
weather station (IMIS) measurements and SNOWPACK snow-cover simulations. The project shows a
complete machine-learning workflow on [Renku](https://renkulab.io): published data → training
job → interactive exploration → a public app with a prediction API.

**Renku project:** https://renkulab.io/p/rok.roskar/avalanche-danger-showcase

## Data

Pérez-Guillén, C., Techel, F., Hendrick, M., Volpi, M., van Herwijnen, A., Olevski, T., Obozinski, G.,
Pérez-Cruz, F., Schweizer, J. (2022). *Weather, snowpack and danger ratings data for automated avalanche
danger level predictions.* EnviDat. [doi:10.16904/envidat.330](https://doi.org/10.16904/envidat.330)

The data come from WSL Institute for Snow and Avalanche Research SLF and the Swiss Data Science
Center. They support the paper [Data-driven automated predictions of the avalanche danger level
for dry-snow conditions in Switzerland](https://doi.org/10.5194/nhess-22-2031-2022) (NHESS, 2022). In Renku
the dataset is a **DOI data connector**, mounted read-only into sessions, jobs and the app. Nobody
downloads it by hand.

| File | Content |
|---|---|
| `data_rf1_forecast.csv` | Weather and snowpack features per station and day, labelled with the published bulletin danger level |
| `data_rf2_tidy.csv` | A quality-controlled subset of those labels |

## What's in the repository

```
src/avalanche/data.py    find the mounted data, detect the columns, load and clean
src/avalanche/model.py   train, evaluate and save the models
src/train.py             command-line entry point, used by the training job
app/app.py               Gradio dashboard + FastAPI REST API + MCP server
notebooks/               01 data tour · 02 snow, weather and danger · 03 model playground · 04 danger map
Procfile                 processes of the built image: `web` (the app) and `train` (the job)
requirements.txt         dependencies, installed when Renku builds the image
```

## The danger map

The training job also downloads the Swiss warning regions (EAWS micro-regions, `CH-<sector_id>`,
[regions.avalanches.org](https://regions.avalanches.org), CC BY 4.0) and the IMIS station locations
([SLF measurement API](https://measurement-api.slf.ch)), and stores them with the run in `geo/`.
For a chosen day, each region gets the highest level predicted at any of its stations, which mirrors
how the bulletin rates a region's most exposed terrain. Regions without a station take the level of the
nearest rated region (within 40 km) and are drawn paler. You can switch between the model, the
published bulletin and their difference. This is a research demo, not an avalanche forecast.

## The model

Two classifiers are trained and compared: a **random forest**, the model family of the original
study, and **histogram gradient boosting**. Danger levels 4 and 5 are merged because level 5 is very
rare. Whole winters (2018-19 and 2019-20) are held out for testing, as in the paper. Results are
reported both against the bulletin labels and against the quality-controlled subset. The paper's
random forest reached about 76 % accuracy on the quality-controlled labels.

## Running it

### Training job
The *Train model* launcher runs `python src/train.py` in the image built from this repository.
You can configure it with environment variables on the launcher:

| Variable | Default | Meaning |
|---|---|---|
| `OUTPUT_DIR` | `$RENKU_WORKING_DIR/outputs` | Where the run is written: `runs/<run id>/` plus a copy in `latest/` |
| `TEST_SEASONS` | `2018-19,2019-20` | Winters held out for testing |
| `MODELS` | `random_forest,gradient_boosting` | Which models to train |
| `N_TREES` | `150` | Trees in the random forest |
| `MAX_ROWS` | (all) | Subsample for quick runs |
| `DATA_DIR` | (auto-detect) | Where the dataset is mounted |
| `UPLOAD_WAIT` | `60` | Seconds to wait at the end so rclone can finish uploading, when `OUTPUT_DIR` is on a data connector |

Each run writes `model.joblib`, `metrics.json`, `feature_importance.csv`, `test_predictions.csv.gz` and
`figures/*.png`. Relative paths are resolved against the Renku working directory, which is where data
connectors are mounted.

In this project, one Polybox folder is attached twice:

| Connector | Mount | Used by |
|---|---|---|
| *model artifacts* (writable, password-protected) | `output/` | the job, with `OUTPUT_DIR=output/avalanche-showcase` |
| *model artifacts public* (read-only public link) | `mode-artifacts-public/` | the app, with `MODEL_DIR=mode-artifacts-public/avalanche-showcase/latest` |

Apps only mount public connectors that need no credentials, so the app reads the job's output
through the read-only public link to the same folder.

### Deep model on a GPU (long-running job)
`src/train_gpu.py` trains a Transformer over each station's recent weather and snowpack history
(`src/avalanche/deep.py`), on the *Train deep model (GPU job)* launcher, whose image is built from `gpu/`.
Training is sized by time: `--time-budget-h` stretches the learning-rate schedule to fill the budget.
Checkpoints are written every `--checkpoint-minutes` and a restarted job resumes from them.

The launcher's arguments are the training flags, so you can change them when you start a job:

```
--time-budget-h 6 --ensemble 3 --d-model 512 --layers 8 --window 28 --dropout 0.2 --lr 5e-4 --output-dir output/avalanche-showcase
```

| Flag | Default | Meaning |
|---|---|---|
| `--time-budget-h` | `0` (use `--epochs`) | Hours of training in total, shared by the ensemble members |
| `--epochs` / `--max-epochs` | `30` / none | Epochs without a time budget / optional cap with one |
| `--d-model`, `--layers`, `--heads` | `256`, `4`, `8` | Transformer size |
| `--window` | `14` | Days of history per prediction |
| `--batch-size`, `--lr`, `--dropout` | `2048`, `1e-3`, `0.1` | Optimisation |
| `--ensemble` | `1` | Independently seeded members, averaged at test time |
| `--checkpoint-minutes` | `10` | Checkpoint interval |
| `--output-dir` | `outputs` | Where `gpu-runs/<run id>/` is written |

`python src/train_gpu.py --help` lists all flags. Each one can also be set by the upper-case environment
variable of the same name; flags take precedence.

Checkpoints stay in the job's work directory (`checkpoints/<submission id>/`). Results (`metrics.json` with
per-epoch history, `model.pt`) are written to `gpu-runs/<run id>/` in the work directory first, then copied
to `<output dir>/gpu-runs/<run id>/`. When that is a cloud-storage connector, the job then waits for the
upload: 60 s plus the data size at `UPLOAD_MBPS` (5 MB/s by default).

### App
The app serves:

* `/`: a **danger map** of Switzerland (SLF warning regions coloured by predicted or published danger
  level, IMIS stations with their measurements), model results, a day-by-day explorer of the held-out
  winters, and a what-if predictor
* `/api/predict`, `/api/model`, `/api/health`: REST API (OpenAPI docs at `/docs`)
* `/gradio_api/...`: Gradio API, usable with `gradio_client`
* `/gradio_api/mcp/`: MCP server with two tools, `predict_danger_level` (named inputs such as
  `new_snow_3d_cm` and `wind_speed_ms`) and `get_model_info`. Add it to an MCP client, e.g.
  `claude mcp add --transport http avalanche https://avalanche-danger-showcase-m2syd9hw.renkulab.app/gradio_api/mcp/`

The app loads the model from `MODEL_DIR` when it starts, then checks every 5 minutes for a newer run
(`RELOAD_INTERVAL`). You can also trigger the check with the button on the results tab or with `POST /api/reload`. If no trained model is found, it trains a compact gradient-boosting model
at startup, so it always works.

```bash
curl -s -X POST "$APP_URL/api/predict" -H 'Content-Type: application/json' \
     -d '{"instances": [{"<feature>": 12.3}]}'
```

### Locally
```bash
pip install -r requirements.txt
python src/train.py --synthetic          # offline test with generated data
DATA_DIR=/path/to/csvs python src/train.py
python app/app.py                        # http://localhost:8000
```

## Licence and citation
Code: MIT. Data: see the [EnviDat record](https://doi.org/10.16904/envidat.330) for terms of use. If you use the data, please cite the
dataset and the paper above.
