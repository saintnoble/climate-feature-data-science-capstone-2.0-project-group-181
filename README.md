# climate-feature-data-science-capstone-2.0-project-group-181

# Climate Risk and Health Prediction

## Project objective
Use demographic and weather data to predict whether a recorded death
falls into a climate-sensitive category.


## Project plan
1. Load and inspect the training and test datasets.
2. Prepare features from age, date, temperature, and rainfall.
3. Train and compare models by holding out entire locations.
4. Evaluate the models using F1 and ROC-AUC.
5. Export predictions for the test records.

 
# Climate Risk and Health Prediction

Classify recorded deaths by climate sensitivity using demographic, calendar, and weather information.

# Data and model

The training set contains 3,146 labeled records (65.1% positive). The test set contains 1,030 records.
The final regularized logistic regression model uses age and age bands, gender, zone, temperature, precipitation, and seasonality. Model comparison included a demographic logistic baseline and CatBoost. The model excludes record IDs and exact locations

# Validation results

The 43 training and 12 test coordinate pairs are disjoint. Validation used nested grouped cross-validation, holding out complete coordinate pairs in each fold. All five outer folds selected logistic regression with weather features.

Metric	                            Model	       Baseline

F1 (pooled)	                       0.8141	       0.7884

ROC-AUC (mean across folds)        0.8118	       0.5000

The Drive project brief was empty, so the analysis followed the published Zindi rules and used the weather measurements present in the supplied CSVs. The outcome is a category among recorded deaths.

# Test predictions

The CSV contains one row per test record in input order. TargetRAUC gives the predicted probability of the climate-sensitive category. TargetF1 is 1 when that probability is at least 0.5 and 0 otherwise.

Companion file: Climate Risk and Health Prediction - Predictions.csv

# Challenge reference

https://zindi.world/competitions/climate-risk-health-prediction-challenge
