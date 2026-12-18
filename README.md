# Airline Passenger Satisfaction: Analysis and Prediction

Analysis of a survey of about 130,000 airline passengers, plus a machine learning model that predicts whether a passenger is satisfied. The project also estimates which service improvements would move the most passengers into the satisfied group.

**Best model:** tuned Histogram Gradient Boosting, with **96.6% accuracy** and **0.996 ROC-AUC** on a held-out test set of 25,976 passengers.

## Questions

1. Which parts of the travel experience separate satisfied passengers from dissatisfied ones?
2. Can satisfaction be predicted from trip details and service ratings?
3. If an airline could improve one service, which one would help the most?

## Data

[Airline Passenger Satisfaction (Kaggle)](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction) contains 103,904 training rows and 25,976 test rows. For each passenger it records demographics, trip type, travel class, flight distance, 14 service ratings (0–5, where 0 means "not applicable"), departure and arrival delays, and overall satisfaction.

## Approach

- **Cleaning:** missing arrival delays (0.3%) are filled with the departure delay (correlation 0.97).
- **Exploratory analysis:** satisfaction by segment, rating gaps, satisfaction at each rating level, and the effect of delays.
- **Feature engineering:** average service rating, number of "not applicable" ratings, minutes of delay recovered in the air, and log flight distance.
- **Modeling:** Logistic Regression, Random Forest and Histogram Gradient Boosting inside scikit-learn `Pipeline`s, compared with 5-fold stratified cross-validation.
- **Tuning:** `RandomizedSearchCV` over the gradient boosting hyperparameters.
- **Interpretation:** permutation importance, plus a what-if simulation that raises one service rating by a point and counts how many predictions flip.

## Results

| Model | CV ROC-AUC | Test accuracy | Test F1 | Test ROC-AUC |
|---|---|---|---|---|
| Logistic Regression (baseline) | 0.955 | 88.8% | 0.872 | 0.955 |
| Random Forest | 0.994 | 96.2% | 0.956 | 0.994 |
| **Tuned Gradient Boosting** | **0.995** | **96.6%** | **0.960** | **0.996** |

![ROC curves and confusion matrix](images/roc_confusion.png)

## Key findings

- **Trip purpose matters most.** Business travellers in Business class are satisfied 72% of the time. Personal travellers are satisfied only 9–12% of the time, whatever class they fly.

  ![Satisfaction by segment](images/segments.png)

- **"Okay" is not enough.** For most services, ratings of 1–3 lead to roughly the same low satisfaction. The big jump only comes at 4–5.

  ![Satisfaction by rating level](images/rating_heatmap.png)

- **The digital journey has the most leverage.** In-flight wifi and online boarding are the most important services for the model. In the what-if simulation, a one-point improvement in wifi flips about 18% of the passengers predicted as dissatisfied, and online boarding flips 7.6%.

  ![What-if simulation](images/what_if.png)

- **Delays hurt less than expected.** Satisfaction drops from 47% for on-time passengers to about 36% once the delay passes 15 minutes, and stays roughly flat after that.

## Limitations

- This is survey data, so the what-if results show correlation, not causation.
- Wifi ratings of 0 and 5 are both almost always "satisfied". This looks like a quirk of the dataset and may inflate the importance of wifi.
- The data has no routes, dates or prices.

## How to run

```bash
git clone <this-repo>
cd airline-satisfaction
pip install -r requirements.txt
```

Download `train.csv` and `test.csv` from the [Kaggle dataset page](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction), put them in a `data/` folder, then open `airline_satisfaction.ipynb` and run all cells (about 3 minutes on a laptop).

## Project structure

```
├── airline_satisfaction.ipynb   # full analysis and modeling
├── images/                      # charts used in this README
├── data/                        # train.csv and test.csv from Kaggle (not committed)
├── requirements.txt
└── README.md
```

## Tech stack

Python, pandas, NumPy, scikit-learn, matplotlib, seaborn, Jupyter
