# ❤️ Heart Disease Prediction

A machine learning project that predicts whether a patient is at high or low risk of heart disease from 11 clinical features, with a **Streamlit web app** so anyone can try the model.

> **Disclaimer:** This is a learning project, not a medical tool. It must not be used for real diagnosis.

**🔗 Live demo:** https://heart-disease-prediction-hxq2nsfghedkhedkhqwfgk.streamlit.app/

## Results

Five models were trained on an 80/20 train-test split (918 patient records, 184 in the test set). Features were scaled with `StandardScaler`, fitted on the training data only.

| Model | Accuracy | F1 Score |
|---|---|---|
| **Logistic Regression (selected)** | **86.96%** | **0.8846** |
| KNN | 86.41% | 0.8815 |
| Support Vector Machine | 84.78% | 0.8667 |
| Naive Bayes | 84.78% | 0.8614 |
| Decision Tree | 81.52% | 0.8317 |

Logistic Regression scored highest and is also the easiest to explain, so it is the model used in the app.

## What I did

1. **Explored the data** with histograms, count plots, box/violin plots and a correlation heatmap.
2. **Cleaned the data:** `Cholesterol` and `RestingBP` contained impossible zero values, which I replaced with the mean of the valid values.
3. **Encoded** categorical columns with one-hot encoding (`pd.get_dummies`, `drop_first=True`).
4. **Scaled** the features and compared five classifiers.
5. **Saved** the model, scaler and column order with `joblib`, and built a Streamlit app around them.

## Dataset

`heart.csv`: 918 records, 11 features plus the target `HeartDisease`.
Source: https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction

| Feature | Meaning |
|---|---|
| Age | Age in years |
| Sex | M / F |
| ChestPainType | ATA, NAP, ASY, TA |
| RestingBP | Resting blood pressure (mm Hg) |
| Cholesterol | Serum cholesterol (mg/dl) |
| FastingBS | 1 if fasting blood sugar > 120 mg/dl, else 0 |
| RestingECG | Normal, ST, LVH |
| MaxHR | Maximum heart rate achieved |
| ExerciseAngina | Y / N |
| Oldpeak | ST depression induced by exercise |
| ST_Slope | Up, Flat, Down |

## Run it on your computer

```bash
git clone https://github.com/Vishwass8995/heart-disease-prediction.git
cd heart-disease-prediction
pip install -r requirements.txt
streamlit run app.py
```

## Project files

```
├── app.py                          # Streamlit app
├── HeartDisease.ipynb              # EDA, cleaning, training, comparison
├── Logistic_Regression_heart.pkl   # trained model
├── scaler.pkl                      # fitted StandardScaler
├── columns.pkl                     # feature order the model expects
└── requirements.txt
```

## Limitations and next steps

- Only a single train-test split was used. Next step: k-fold cross-validation.
- Only accuracy and F1 are reported. Next step: add recall, precision, a confusion matrix and ROC-AUC. In a health setting, missing a sick patient (recall) matters most.
- The model was trained on a small dataset (918 rows), so results may not generalise.
- Hyperparameters were left at their defaults; they have not been tuned yet.

## Tech stack

Python · Pandas · NumPy · Scikit-learn · Matplotlib · Seaborn · Streamlit · Joblib

**Author:** Vishwas Sharma · [LinkedIn](https://www.linkedin.com/in/vishwas-sharma-432aa12a8/)
