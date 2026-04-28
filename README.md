# Titanic - Machine Learning from Disaster

A complete machine learning project predicting passenger survival on the RMS Titanic, submitted to the famous Kaggle competition. This project demonstrates end-to-end ML skills: data cleaning, feature engineering, model comparison, hyperparameter tuning, and ensemble methods.

## 🎯 Final Results

| Submission | Model | CV Score | Public Score |
|------------|-------|----------|--------------|
| v1 | Gradient Boosting (default) | 83.50% | 0.76076 |
| v2 | Gradient Boosting (tuned) | 83.95% | 0.75598 |
| v3 | **Voting Ensemble (Best)** | 83.05% | **0.76794** |

**Best Model**: Soft Voting Ensemble combining Gradient Boosting, Random Forest, and Logistic Regression.

## 🔍 Key Insights from EDA

1. **Sex is the strongest predictor**: 74% females survived vs only 19% males (a 55-point gap)
2. **Pclass matters significantly**: 1st class (63%) > 2nd class (47%) > 3rd class (24%)
3. **Title encodes hidden information**: "Master" (young boys, 57%) vs "Mr" (16%) vs "Rev" (clergy, 0%)
4. **Cabin presence indicates social class**: HasCabin=1 → 67% survived, HasCabin=0 → 30%
5. **Family size has a sweet spot**: Medium families (2-4 people) survive most (55-72%); alone or large families (5+) perform worst

## 💡 Key Lessons Learned

### 1. CV score ≠ Public score

The most important lesson. CV ranking: GB tuned > Ensemble. Public ranking: Ensemble > GB tuned. Cross-validation is a **proxy** for generalization, not a guarantee.

### 2. Hyperparameter tuning can overfit

GridSearchCV improved CV score (83.50% → 83.95%) but **hurt public score** (-0.005). Aggressive tuning with small grids can overfit to CV folds.

### 3. Ensemble methods are robust

The voting ensemble had **lower CV score** but **better public score** than the tuned single model. This validates that ensembles trade peak CV performance for better generalization.

### 4. Feature engineering > algorithm choice

The biggest gains came from creating features (Title, FamilySize, IsAlone, HasCabin), not from choosing between algorithms.

## 🛠️ Tech Stack

- **Python 3.12**
- **scikit-learn** — ML algorithms (LogisticRegression, RandomForest, GradientBoosting, VotingClassifier)
- **pandas, numpy** — data manipulation
- **matplotlib, seaborn** — visualization
- **Jupyter Notebook** — interactive development

## 📁 Project Structure

titanic-classifier/
├── titanic_classifier.ipynb    # Main notebook with full pipeline
├── train.csv                   # Training data (891 passengers)
├── test.csv                    # Test data (418 passengers)
├── gender_submission.csv       # Sample submission format
├── submission.csv              # v1: Gradient Boosting baseline
├── submission_v2.csv           # v2: Gradient Boosting tuned
├── submission_v3.csv           # v3: Voting Ensemble (BEST)
├── README.md                   # This file
├── requirements.txt            # Dependencies
└── venv/                       # Virtual environment (gitignored)

## 🚀 How to Run

1. **Clone this repository:**
```bash
git clone https://github.com/wafiqrazy035-art/titanic-classifier.git
cd titanic-classifier
```

2. **Create virtual environment:**
```bash
python -m venv venv
.\venv\Scripts\Activate.ps1  # Windows
source venv/bin/activate     # Mac/Linux
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **Download dataset from Kaggle:**
- Join the [Titanic competition](https://www.kaggle.com/competitions/titanic)
- Download `train.csv`, `test.csv`, `gender_submission.csv`
- Place in project root

5. **Run the notebook:**
```bash
jupyter notebook titanic_classifier.ipynb
```

## 📊 Pipeline Overview

The notebook follows a clean 9-section structure:

1. **Import & Load** — Set up libraries and load Kaggle data
2. **EDA** — Explore patterns by Sex, Pclass, Age, Title
3. **Preprocessing** — Combine train+test, group rare titles, impute missing values
4. **Feature Engineering** — Create FamilySize, IsAlone, AgeGroup, HasCabin
5. **Baseline Models** — Cross-validate 4 algorithms with default params
6. **Feature Scaling** — Standardize features for scale-sensitive models
7. **Hyperparameter Tuning** — GridSearchCV for Gradient Boosting
8. **Voting Ensemble** — Combine GB + RF + LR with soft voting
9. **Conclusions** — Insights, lessons, future improvements

## 🎓 Skills Demonstrated

- ✅ End-to-end ML pipeline (load → clean → engineer → train → evaluate → deploy)
- ✅ Real-world data cleaning (handling 20% missing Age, 77% missing Cabin)
- ✅ Domain-aware imputation (Age via median per Title, not global median)
- ✅ Feature engineering (Title, FamilySize, IsAlone, AgeGroup, HasCabin)
- ✅ Cross-validation for robust evaluation
- ✅ Hyperparameter tuning (and recognizing when it overfits)
- ✅ Ensemble methods (soft voting classifier)
- ✅ Kaggle submission workflow
- ✅ Reproducible code with version control

## 🔮 Future Improvements

- [ ] Advanced feature engineering: Surname clustering, Ticket grouping, Name length
- [ ] Try XGBoost / LightGBM (often outperforms scikit-learn ensembles)
- [ ] Stacking ensemble (meta-learner on top of base models)
- [ ] More sophisticated imputation (MICE, KNN imputer)
- [ ] Probabilistic threshold tuning (instead of default 0.5)
- [ ] Deploy as web app using Streamlit

## 📈 What Makes This Project Different

Unlike many beginner Kaggle Titanic submissions, this project:

1. **Documents the journey, not just the result** — Including failed experiments (tuning that hurt the score) is more honest and educational than only showing the best version
2. **Explains the WHY behind every decision** — Why median per Title for Age imputation? Why HasCabin instead of dropping Cabin? The notebook explains
3. **Shows realistic ML practitioner workflow** — Iterate, evaluate, learn, iterate again. Three submissions show progression and learning

## 👤 Author

**Wafiq Razy** — Made as a learning project to build foundational ML skills as part of my path to becoming an ML engineer.

GitHub: [@wafiqrazy035-art](https://github.com/wafiqrazy035-art)

## 📜 License

MIT License — Feel free to use this code for learning.

---

⭐ If you find this helpful, please star the repo!
