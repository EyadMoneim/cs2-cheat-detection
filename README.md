# CS2 Cheat Detection

## Project Objective

**CS2 Cheat Detection** is a university Machine Learning project aimed at building and comparing supervised classification models to detect cheating behavior in *Counter-Strike 2* gameplay. Using time-series context windows of gameplay features, the project will investigate behavioral signals—with particular focus on aiming behavior (Aimbot) and movement behavior (Movement Hack)—and compare classification algorithms covered in our Machine Learning course.

## Binary Classification Task

The problem is formulated as a binary classification task based on general player cheat status (rather than individual cheat types):

- `cheater` (`1`): Gameplay samples associated with cheating behavior.
- `not_cheater` (`0`): Gameplay samples associated with legitimate play.

## Project Structure

- `data/` — Dataset storage separated into `raw/` (original unmodified data), `interim/` (intermediate transformations), and `processed/` (final modeling-ready datasets).
- `notebooks/` — Exploratory data analysis and experimental Jupyter notebooks.
- `src/` — Modular Python source code organized into `data/`, `features/`, `models/`, and `evaluation/`.
- `models/` — Saved trained model artifacts and serialized checkpoints.
- `configs/` — Configuration files for data pipelines, features, and experiments.
- `reports/` — Generated outputs, including visualizations (`figures/`) and evaluation summaries (`metrics/`).
- `tests/` — Automated unit and integration tests for project modules.
- `docs/` — Project documentation, notes, and academic deliverables.
- `requirements.txt` — Python package dependencies (currently empty).
- `.gitignore` — Version control exclusions for environments, caches, datasets, and generated artifacts.

## Project Status

> **Note:** Only the initial project directory architecture has been set up. Dataset processing, feature engineering, model implementation, and experiments have not started yet.
