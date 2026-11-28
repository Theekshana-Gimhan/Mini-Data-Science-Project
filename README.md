# Nykaa Marketing Campaign Performance Analysis 💄📈

## Project Overview
This project focuses on analyzing simulated marketing campaign data for Nykaa to predict and optimize campaign success. As part of **MAD LABS'** transition into a SaaS-focused IT company, this study aims to build a robust predictive model for **Return on Investment (ROI)** and **Conversion Rates**.

By understanding which channels, target audiences, and campaign types yield the highest returns, we can provide data-driven insights to optimize marketing spend.

## Research Question
*“Which marketing factors (Channel, Audience, Duration, etc.) most significantly impact the ROI of a digital campaign, and can we accurately predict campaign performance using Machine Learning?”*

---

## Project Roadmap

### Phase 1: Setup & Data Inspection ✅
- [x] Create project workspace and Git repository.
- [x] Download and load the Nykaa Marketing Dataset.
- [x] Perform initial data inspection (Shape, Info, Missing Values).

### Phase 2: Data Preprocessing & Cleaning ✅
- [x] Convert the `Date` column to datetime objects.
- [x] Feature Engineering: Calculate `Num_Channels` from the comma-separated strings.
- [x] Encode categorical variables using One-Hot Encoding.
- [x] Inspect ROI outliers with a box plot and scale numerical features for machine learning.

### Phase 3: Exploratory Data Analysis (EDA) ✅
- [x] Generate correlation heatmaps to identify key relationships.
- [x] Visualize average ROI by `Campaign_Type` and the distribution of `Target_Audience`.
- [x] Perform **Principal Component Analysis (PCA)** and plot explained variance on a scree plot.

### Phase 4: Machine Learning Modeling ✅
Develop and compare three regression models:
1. **Linear Regression:** Establishing a baseline performance.
2. **Random Forest Regressor:** Capturing non-linear relationships and feature importance.
3. **Neural Networks (MLP):** Using deep learning to optimize predictions.

### Phase 5: Evaluation & Validation ✅
- [x] Evaluate models using metrics: Mean Absolute Error (MAE), Mean Squared Error (MSE), and R² Score.
- [x] Compare performance across all three models to identify the best predictor (Random Forest).

### Phase 6: Reporting ✅
- [x] Compile findings into a final case study report (`DS final report.pdf`, source in `report.tex`).

### Future Work
- Extract seasonal features (month, day of week) from `Date`.
- Treat ROI outliers (capping or removal) and measure the effect on model accuracy.
- Use PCA-reduced features (95% variance) as model input and compare against the full feature set.
- Reflect on the business impact for **MAD LABS** and SaaS products like Simpala HR.

---

## Tech Stack
- **Language:** Python 3.x
- **Libraries:** Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, TensorFlow
- **Version Control:** Git & GitHub

---

## Data Source

`nykaa_campaign_data.csv` comes from the [Multi-Brand Marketing Campaign Performance Dataset](https://www.kaggle.com/datasets/sshriya08/multi-brand-marketing-campaign-performance-dataset) by Shriyaa Srivastav on Kaggle, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The data is synthetically generated for education and portfolio use. It does not represent Nykaa's actual campaign or financial data.

`cleaned_campaign_data.csv` is derived from it by the preprocessing in `campaign_analysis.py`.

## License

The code and report in this repository are under the MIT License (see `LICENSE`). The datasets are not covered by it and remain under CC BY 4.0, as described above.
