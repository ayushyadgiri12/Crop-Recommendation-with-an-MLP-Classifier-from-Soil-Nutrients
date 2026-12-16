# Crop Recommendation with an MLP Classifier — Case Study 174

## Files
- `training_and_evaluation.ipynb` — preprocessing, training, evaluation, and saving the model.
- `app.py` — Streamlit app with nutrient/weather inputs and top-three crop suggestions.
- `crop_mlp_pipeline.joblib` — trained scaler + MLP pipeline.
- `soil_crop_dataset.csv` — 1,012-row synthetic dataset (seed 174).
- `test_samples_10.csv` — ten held-out samples with expected labels and app predictions.
- `evaluation_metrics.txt` — saved evaluation scores.
- `requirements.txt` — dependencies.

## Run
Install Python 3.10+, then:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Re-train
Open the notebook in Jupyter from this directory and run all cells.

## Evaluation from this generated run
- Test accuracy: 0.7980
- Top-three accuracy: 0.9951
- Split: 80/20 stratified, random_state=174.

## Important
The data are synthetic and intended for learning. The displayed scores are classifier probabilities, not guaranteed crop success. Recommendations are advisory and must be checked with real soil tests and local agricultural expertise.
