# CMS Medicare Spark ML Pipeline

Distributed machine learning regression pipeline using PySpark to predict Medicare Part D prescriber drug costs. Includes scikit-learn baselines, PySpark ML modeling, partition scaling analysis, and Tableau visualizations.

## Project Overview
- **Goal:** Build a regression model to predict the Total Drug Cost (`TotDrugCst`) per provider based on claim volumes, beneficiary demographics, and prescriber specialties.
- **Scale Challenge:** The raw dataset combines 2022 and 2023 CMS Medicare Part D records (over 2.7 million rows and 80+ features). PySpark was utilized to handle the distributed data processing, feature engineering, and model training efficiently.

## Dataset
- **Source Data:** `Medicare Part D Prescribers - by Provider` (Years 2022 & 2023).
- **Size:** 2,712,974 rows prior to data cleaning.
- **Target Variable:** `TotDrugCst` (Total Drug Cost).
- **Feature Engineering:** 
  - Derived new metrics like `CostPerClaim`.
  - Handled target leakage by systematically dropping highly correlated cost breakdown columns (e.g., `BrndTotDrugCst`, `GnrcTotDrugCst`, `GE65TotDrugCst`).
  - Encoded categorical variables (`PrscrbrType`, `PrscrbrStateAbrvtn`) using PySpark's `StringIndexer`.

## Repository Structure
- `Kranti.ipynb` — The core end-to-end Jupyter Notebook containing PySpark cluster setup, data ingestion, EDA, feature scaling, scikit-learn baseline training, distributed Spark ML modeling, and strong/weak scaling analysis.
- `summary_df.csv` — Summary statistics (mean, std, min, max) of the merged CMS datasets.
- `baseline_results.csv` — Evaluation metrics (RMSE and R²) for Scikit-learn baseline models trained on a 50,000-row sample.
- `distributed_results.csv` — Evaluation metrics for distributed Spark ML models trained on the complete cleaned dataset.
- `scalability_cost_analysis.csv` — Performance logs capturing training time, score time, RMSE, and estimated USD compute costs under different Spark partition configurations.

## Methodology
### 1) Data Processing & EDA (PySpark)
- Merged the 2022 and 2023 datasets and exported them to **Parquet** format for optimized storage and fast memory caching (`MEMORY_AND_DISK`).
- Excluded uninformative string identifiers (NPI, Names, Addresses).
- Handled nulls and consolidated final continuous/encoded features via PySpark's `VectorAssembler`.

### 2) Baseline Modeling (Scikit-Learn)
- Extracted a **50,000-row sample** using PySpark's `.sample()` to train local baseline models.
- Evaluated models using **RMSE** and **R²** metrics:
  - Linear Regression
  - Random Forest Regressor
  - Support Vector Regression (SVR)
  - K-Nearest Neighbors (KNN)

### 3) Distributed Modeling (Spark ML)
- The full distributed DataFrame was split 80/20 for training and testing.
- Trained native PySpark ML regression models:
  - Spark Linear Regression
  - Spark Random Forest Regressor
  - Spark Gradient-Boosted Trees (GBT) Regressor

### 4) Scalability & Compute Cost Analysis
- Implemented **Strong Scaling** (fixed data size, varying shuffle partitions from 100 to 200) and **Weak Scaling** (varying data fraction from 0.5 to 1.0, varying partitions).
- Logged fit times, scoring times, and compute cost estimations (assuming an hourly USD rate of $1.00) to evaluate Spark cluster utilization efficiency.

## Key Results
### Baseline vs. Distributed Performance
*Note: Baselines were trained on a 50k sample, while Spark models utilized the full distributed dataset.*

**Top Baseline Model (Scikit-Learn):**
- **Random Forest:** Achieved the best local performance with an **R² of ~0.977** and an RMSE of ~96,753. (SVR struggled significantly with a negative R²).

**Top Distributed Model (Spark ML):**
- **Spark GBT Regressor:** Emerged as the best distributed model, achieving an **R² of ~0.936** and an RMSE of ~182,843.
- Spark Random Forest followed closely (R² = ~0.858), significantly outperforming Spark Linear Regression (R² = ~0.676).

### Scalability Findings
- **Strong Scaling Impact:** Increasing partitions from 100 to 200 actually *increased* total training time (from ~5.7s to ~7.0s) for Spark LR on this data volume. This demonstrates the overhead cost of over-partitioning smaller jobs.
- **Cost Efficiency:** Estimated compute costs scaled linearly with processing time, proving that proper partition tuning is vital for cost-effective big data analytics.

## Tableau Dashboards
Explore the interactive visual analysis of the CMS Prescriber Data via Tableau:
- **Dashboard 1:** [View Dashboard](https://public.tableau.com/views/KranthiDashboard1/Dashboard1?:language=en-US&publish=yes&:sid=&:redirect=auth&:display_count=n&:origin=viz_share_link)
- **Dashboard 2:** [View Dashboard](https://public.tableau.com/views/KranthiDashboard2/Dashboard1?:language=en-US&publish=yes&:sid=&:redirect=auth&:display_count=n&:origin=viz_share_link)
- **Dashboard 3:** [View Dashboard](https://public.tableau.com/views/KranthiDashboard3/Dashboard1?:language=en-US&publish=yes&:sid=&:redirect=auth&:display_count=n&:origin=viz_share_link)
- **Dashboard 4:** [View Dashboard](https://public.tableau.com/views/KranthiDashboard4/Dashboard1?:language=en-US&publish=yes&:sid=&:redirect=auth&:display_count=n&:origin=viz_share_link)

## Technologies Used
- **PySpark** — Distributed data processing and ML modeling
- **Scikit-learn** — Baseline machine learning models
- **Pandas & NumPy** — Data manipulation and numerical operations
- **Matplotlib & Seaborn** — Data visualization
- **Tableau** — Interactive dashboard creation

## Key Insights
- **Baseline RF outperformed** on the sampled data due to its ability to capture non-linear relationships with minimal tuning.
- **Spark GBT showed superior performance** on the full distributed dataset, demonstrating the value of distributed gradient boosting for large-scale regression tasks.
- **Partition tuning is critical** for Spark performance — over-partitioning small datasets increases overhead without performance gains.
- **Cost analysis** revealed that training time directly impacts compute costs, emphasizing the importance of efficient resource allocation in cloud-based ML pipelines.

## Future Work
- Implement hyperparameter tuning using Spark ML's `ParamGridBuilder` and `CrossValidator`.
- Explore deep learning approaches using PySpark's integration with TensorFlow/PyTorch.
- Expand feature engineering to include temporal patterns and prescriber network analysis.
- Deploy the model as a real-time prediction API using Flask or FastAPI.


## License
This project is licensed under the MIT License.

---

*Generated for academic and portfolio purposes. Data sourced from CMS Medicare Part D public datasets.*