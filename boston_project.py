# -*- coding: utf-8 -*-
"""
Spyder Editor

Boston Project - Complete Pipeline
"""
import sys
import sklearn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns #Seaborn for aesthetic plotting

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

# 1. Record library versions for your report/notebook
print(f"Python version: {sys.version}")
print(f"NumPy version: {np.__version__}")
print(f"Pandas version: {pd.__version__}")
print(f"Scikit-Learn version: {sklearn.__version__}")

# Set random seed for reproducibility
RANDOM_SEED = 42

# 2. Load data from the clean archive mirror (bypassing OpenML bug)
# Load data from the clean archive mirror
df = pd.read_csv(
    "https://raw.githubusercontent.com/selva86/datasets/master/BostonHousing.csv"
)

# Print columns to see exact names if needed, and map them to uppercase
print("\n ---Original columns:--- \n", df.columns.tolist())

# Rename to match brief requirement ('RM', 'PTRATIO', 'MEDV')
df = df.rename(columns={
    'rm': 'RM', 
    'ptratio': 'PTRATIO', 
    'medv': 'MEDV'
})

#---Print a Sample of the Dataset ---
print("\n--- First 5 Rows of the Dataset ---")
print(df.head())  # Pass a number like df.head(10) to see more rows

#--------------------------------
#---- Correlation Bar Chart ----
#--------------------------------

# A. Calculate correlation of all features with MEDV and sort them
corr_with_medv = df.corr()['MEDV'].drop('MEDV').sort_values()

# B. Color negative correlations red and positive correlations blue
colors = ['crimson' if val < 0 else 'steelblue' for val in corr_with_medv]

# C. Plot horizontal bar chart
plt.figure(figsize=(8, 6))
corr_with_medv.plot(kind='barh', color=colors)
plt.axvline(0, color='black', linewidth=0.8)  # Center line at 0
plt.title('Feature Correlation with MEDV (Sorted)')
plt.xlabel('Correlation Coefficient (-1 to +1)')
plt.grid(axis='x', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# Print the exact numbers
print("\n--- Correlation Values ---")
print(corr_with_medv)

#--------------------------------
#---Correlation Matrix Heatmap---
#--------------------------------
plt.figure(figsize=(10, 8))
sns.heatmap(
    df.corr(),
    annot=True,
    fmt=".2f",
    cmap="RdBu",
    vmin=-1, vmax=1,
    linewidths=0.5
)
plt.title('Correlation Matrix Heatmap')
plt.tight_layout()
plt.show()

#-------------------------------------------
#-------------Feature Importance------------
#-------------------------------------------
from sklearn.ensemble import RandomForestRegressor
import pandas as pd
import matplotlib.pyplot as plt

# A. Fit Random Forest model
X = df.drop('MEDV', axis=1)
y = df['MEDV']
model = RandomForestRegressor(random_state=42)
model.fit(X, y)

# B. Calculate importance percentages (sorted largest to smallest)
importance = pd.Series(model.feature_importances_ * 100, index=X.columns).sort_values(ascending=False)

# C. Group features under 3% into "Other" so labels don't overlap
top_features = importance[importance >= 3]
other_sum = importance[importance < 3].sum()
pie_data = pd.concat([top_features, pd.Series({'Other (<3% each)': other_sum})])

# D. Plot Pie Chart
plt.figure(figsize=(8, 8))
pie_data.plot(
    kind='pie',
    autopct='%1.1f%%',      # Show percentages inside slices
    startangle=140,         # Rotate for better label placement
    cmap='Set3',            # Soft, distinct colors
    ylabel=''               # Hide default y-axis label
)
plt.title('How Much Each Feature Defines MEDV (%)')
plt.tight_layout()
plt.show()


# -----Keep only the required columns-----
df = df[['RM', 'PTRATIO', 'MEDV']]

print("\n--- Data summary after keeping selected features only---")
print("Data loaded successfully! \n Shape:", df.shape) #shape is the rows and columns
print(df.isnull().sum()) #count and print sum of NaN in the 3 columns
df = df.dropna() #drops null values (NaN) if any, to avoid algebra errors during model fitting

#Preview data again after NaN cleaning
print("\n Sample Preview")
print(df.head()) # Prints the sample preview
print("\n ---Column Names, Non-null counts and Data Types---")
print(df.info()) # Prints column names, non-null counts, and data types 
print("\n --- Describe Data---")
print(df.describe()) #describe data
print("\n")

# Create 3 side-by-side box plots so each column has its own scale
#This helps see outliers and spread
fig, axes =plt.subplots(1, 3, figsize=(12,4))
columns = ['RM', 'PTRATIO', 'MEDV']

for ax, col in zip(axes, columns):
    sns.boxplot(y=df[col], ax=ax, color='skyblue')
    ax.set_title(f'Boxplot of {col}')
    
plt.tight_layout()
plt.show()

#Create Histogram + Kernel Density Estimation Graphs (KDE)
#Reveals patterns inside box plots
fig, axes = plt.subplots(1,3, figsize=(12,4))
columns= ['RM', 'PTRATIO', 'MEDV']

for ax, col in zip(axes, columns):
    sns.histplot(df[col], kde=True, ax=ax, color='skyblue')
    ax.set_title(f'Distribution of {col}')
    
plt.tight_layout()
plt.show()

#Create Scatter Plot to inspect how RM and PTRatio correlate with MEDV
# Set clean presentation styling
sns.set_style("whitegrid")
sns.set_context("notebook", font_scale=1.15)

# Create Scatter Plot with shared Y-axis and specific X-axis labels
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

# Plot 1: Rooms vs. Home Price
sns.regplot(
    x='RM', y='MEDV', data=df, ax=axes[0],
    scatter_kws={'alpha': 0.5, 'color': 'teal'},
    line_kws={'color': 'darkred', 'lw': 2.5}
)
axes[0].set_title('RM vs. MEDV')
axes[0].set_xlabel('Average Number of Rooms (RM)')
axes[0].set_ylabel('Median Value (MEDV, $1,000s)')

# Plot 2: Pupil-Teacher Ratio vs. Home Price
sns.regplot(
    x='PTRATIO', y='MEDV', data=df, ax=axes[1],
    scatter_kws={'alpha': 0.5, 'color': 'teal'},
    line_kws={'color': 'darkred', 'lw': 2.5}
)
axes[1].set_title('PTRATIO vs. MEDV')
axes[1].set_xlabel('Pupil-Teacher Ratio (PTRATIO)')
axes[1].set_ylabel('')  # Hidden because Y-axis is shared with left plot

# Main title, save, and display
fig.suptitle('Relationship Between Input Predictors and Home Value', fontsize=15, y=1.02)
plt.tight_layout()
plt.savefig('data_exploration.png', dpi=300, bbox_inches='tight')
plt.show()




# 3. Inspect and Split the Data (80/20 Train/Test split)
X = df[['RM', 'PTRATIO']]
y = df['MEDV']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_SEED
)

print(f"\nTraining set shape: {X_train.shape}, Target mean: {y_train.mean():.2f}")
print(f"Test set shape: {X_test.shape}, Target mean: {y_test.mean():.2f}")


# 4. Implement Methods (Reference vs. Linear Regression vs. Random Forest)
# Reference Method: Training Median Predictor
median_train_val = y_train.median()
y_pred_ref = np.full_like(y_test, fill_value=median_train_val, dtype=float)

# Comparison Method 1: Ordinary Least Squares Linear Regression
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
y_pred_lr = lr_model.predict(X_test)

# Comparison Method 2: Random Forest Regressor
from sklearn.ensemble import RandomForestRegressor

rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)


#--- Print Model Parameter and Impacts ---
print("\n--- Model Parameters & Price Impacts ($ and %) ---")
median_usd = median_train_val * 1000
print(f"Reference Median Guess: ${median_usd:,.0f} (0.0% change - flat baseline)")

# A. Linear Regression: Exact dollar & percentage change relative to median home price
for feature, coef in zip(X_train.columns, lr_model.coef_):
    dollar_change = coef * 1000
    pct_change = (coef / median_train_val) * 100
    print(f"Linear Regression ({feature}): ${dollar_change:+,.0f} ({pct_change:+.1f}% of median price) per +1 unit")

# B. Random Forest: Average dollar & percentage change when adding +1 unit to each feature
for feature, imp in zip(X_train.columns, rf_model.feature_importances_):
    X_shifted = X_test.copy()
    X_shifted[feature] = X_shifted[feature] + 1
    avg_dollar_shift = (rf_model.predict(X_shifted) - y_pred_rf).mean() * 1000
    avg_pct_shift = (avg_dollar_shift / median_usd) * 100
    print(f"Random Forest ({feature}): avg {avg_dollar_shift:+,.0f} ({avg_pct_shift:+.1f}% of median price) per +1 unit | {imp * 100:.1f}% importance")


# 5. Evaluate Metrics (Keep variables for plots + print in USD & %)
from sklearn.metrics import mean_absolute_percentage_error

mae_ref = mean_absolute_error(y_test, y_pred_ref)
rmse_ref = np.sqrt(mean_squared_error(y_test, y_pred_ref))

mae_lr = mean_absolute_error(y_test, y_pred_lr)
rmse_lr = np.sqrt(mean_squared_error(y_test, y_pred_lr))

mae_rf = mean_absolute_error(y_test, y_pred_rf)
rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))

models = {
    "Reference Median ": y_pred_ref,
    "Linear Regression": y_pred_lr,
    "Random Forest    ": y_pred_rf
}

print("\n--- Evaluation Results (USD & Percentage Error) ---")
for name, preds in models.items():
    mae_usd = mean_absolute_error(y_test, preds) * 1000
    rmse_usd = np.sqrt(mean_squared_error(y_test, preds)) * 1000
    mape_pct = mean_absolute_percentage_error(y_test, preds) * 100
    print(f"{name} -> Avg Error: ${mae_usd:,.0f} ({mape_pct:.1f}% off) | RMSE: ${rmse_usd:,.0f}")

# 6. Plot Actual vs. Predicted Values (All 3 Models)
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred_lr, alpha=0.6, color='b', label='Linear Regression')
plt.scatter(y_test, y_pred_rf, alpha=0.6, color='green', label='Random Forest')
plt.scatter(y_test, y_pred_ref, alpha=0.6, color='orange', marker='x', label='Reference Median')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Ideal Fit')
plt.xlabel("Actual MEDV ($1,000s)")
plt.ylabel("Predicted MEDV ($1,000s)")
plt.title("Actual vs. Predicted Home Values (All 3 Models)")
plt.legend()
plt.grid(True)
plt.savefig("actual_vs_predicted.png", dpi=300, bbox_inches='tight')
plt.show()

# 7. Inspect Two Largest Absolute Errors (Comparing All 3 Models)
results_df = pd.DataFrame({
    'Actual ($)': y_test * 1000,
    'Ref_Pred ($)': y_pred_ref * 1000,
    'Ref_Err ($)': np.abs(y_test - y_pred_ref) * 1000,
    'Ref_Err (%)': (np.abs(y_test - y_pred_ref) / y_test) * 100,
    'LR_Pred ($)': y_pred_lr * 1000,
    'LR_Err ($)': np.abs(y_test - y_pred_lr) * 1000,
    'LR_Err (%)': (np.abs(y_test - y_pred_lr) / y_test) * 100,
    'RF_Pred ($)': y_pred_rf * 1000,
    'RF_Err ($)': np.abs(y_test - y_pred_rf) * 1000,
    'RF_Err (%)': (np.abs(y_test - y_pred_rf) / y_test) * 100
})

print("\n--- Two Largest Absolute Errors (Reference Median) ---")
print(results_df.sort_values(by='Ref_Err ($)', ascending=False).head(2).round(1))

print("\n--- Two Largest Absolute Errors (Linear Regression) ---")
print(results_df.sort_values(by='LR_Err ($)', ascending=False).head(2).round(1))

print("\n--- Two Largest Absolute Errors (Random Forest) ---")
print(results_df.sort_values(by='RF_Err ($)', ascending=False).head(2).round(1))

#--------------------------------------------
#-------------Confusion Matrix---------------
#--------------------------------------------
from sklearn.metrics import confusion_matrix

# A. Define 3-tier cutoffs using training percentiles (Low / Medium / High)
q33, q67 = np.percentile(y_train, [33.3, 66.7])

def to_3_classes(values):
    # 0 = Low, 1 = Medium, 2 = High
    return np.digitize(values, bins=[q33, q67])

y_test_class = to_3_classes(y_test)

predictions = {
    'Reference (Median)': to_3_classes(y_pred_ref),
    'Linear Regression': to_3_classes(y_pred_lr),
    'Random Forest': to_3_classes(y_pred_rf)
}

labels = [
    f'Low\n(≤ ${q33:.1f}k)',
    f'Medium\n(${q33:.1f}k–${q67:.1f}k)',
    f'High\n(> ${q67:.1f}k)'
]
total_samples = len(y_test_class)

# B. Plot 3 side-by-side 3x3 heatmaps
fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))

for ax, (name, y_pred_class) in zip(axes, predictions.items()):
    cm = confusion_matrix(y_test_class, y_pred_class, labels=[0, 1, 2])
    
    # Format each cell as "Count\n(Percentage%)"
    annot = np.array([[f"{c}\n({c / total_samples * 100:.1f}%)" for c in row] for row in cm])
    
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        cbar=False,
        vmin=0, vmax=total_samples,
        xticklabels=labels,
        yticklabels=labels,
        annot_kws={"size": 10, "weight": "bold"},
        linewidths=1,
        linecolor='lightgray',
        ax=ax
    )
    
    ax.set_title(name, fontsize=12, fontweight='bold', pad=10)
    ax.set_xlabel('Predicted Price Tier', fontsize=10.5, fontweight='bold')
    ax.set_ylabel('True Price Tier', fontsize=10.5, fontweight='bold')
    ax.tick_params(axis='y', rotation=0)

plt.suptitle('3-Class Confusion Matrices Across All 3 Methods (Split at Training Tertiles)', fontsize=13.5, fontweight='bold', y=1.02)

# C. Add explanatory footnote on the figure itself
fig.text(
    0.5, -0.04,
    "Note: Continuous prices were grouped into 3 tiers for visualization as this needs a class but our data is continuous. Refer to the Actual vs. Predicted scatter plot for exact dollar error.",
    ha='center', fontsize=10, style='italic', color='#333333',
    bbox=dict(boxstyle='round,pad=0.4', facecolor='#f4f4f4', edgecolor='lightgray')
)

plt.tight_layout()
plt.show()





#------------------EXTRAS--------------------
from scipy import stats
from sklearn.metrics import (
    mean_absolute_error, root_mean_squared_error,
    mean_absolute_percentage_error, r2_score,
    accuracy_score, precision_score, f1_score, confusion_matrix
)

sns.set_style("whitegrid")
sns.set_context("notebook", font_scale=1.15)

# ==============================================================================
# Visualization 1: Distribution of Individual Prediction Errors (Residuals)
# Goal: Compare how tightly town-level errors cluster around $0.
# ==============================================================================
plt.figure(figsize=(10, 6))

residuals_ref = (y_test - y_pred_ref) * 1000
residuals_lr = (y_test - y_pred_lr) * 1000
residuals_rf = (y_test - y_pred_rf) * 1000

sns.histplot(residuals_ref, kde=True, bins=25, color='orange', alpha=0.35, label='Reference Median')
sns.histplot(residuals_lr, kde=True, bins=25, color='darkblue', alpha=0.45, label='Linear Regression')
sns.histplot(residuals_rf, kde=True, bins=25, color='green', alpha=0.45, label='Random Forest')

plt.axvline(x=0, color='black', linestyle='--', linewidth=2, label='Zero Error Line ($0)')
plt.title('Distribution of Town-Level Prediction Errors (In USD)', fontsize=15, fontweight='bold')
plt.xlabel('Error: Actual - Predicted ($ USD)', fontsize=13)
plt.ylabel('Count (Number of Towns)', fontsize=13)
plt.legend()
plt.tight_layout()
plt.savefig('error_distribution.png', dpi=300, bbox_inches='tight')
plt.show()


# ==============================================================================
# Visualization 2: 95% Confidence Intervals of Mean Absolute Error (Bell Curves)
# Goal: Show whether differences in average error are statistically significant.
# ==============================================================================
plt.figure(figsize=(10, 5.5))

abs_errors_usd = {
    'Reference Median': (np.abs(y_test - y_pred_ref) * 1000, 'orange'),
    'Linear Regression': (np.abs(y_test - y_pred_lr) * 1000, 'darkblue'),
    'Random Forest': (np.abs(y_test - y_pred_rf) * 1000, 'green')
}

for name, (errs, color) in abs_errors_usd.items():
    n = len(errs)
    mean_err = np.mean(errs)
    sem = stats.sem(errs)
    ci_low, ci_high = stats.t.interval(0.95, df=n-1, loc=mean_err, scale=sem)
    
    x = np.linspace(mean_err - 4*sem, mean_err + 4*sem, 300)
    y = stats.t.pdf(x, df=n-1, loc=mean_err, scale=sem)
    
    plt.plot(x, y, color=color, linewidth=2.2, label=f'{name}: ${mean_err:,.0f} (95% CI: [${ci_low:,.0f}, ${ci_high:,.0f}])')
    x_ci = np.linspace(ci_low, ci_high, 200)
    plt.fill_between(x_ci, stats.t.pdf(x_ci, df=n-1, loc=mean_err, scale=sem), color=color, alpha=0.25)

plt.title('95% Confidence Intervals of Mean Absolute Error (In USD)', fontsize=15, fontweight='bold')
plt.xlabel('Mean Absolute Error ($ USD) — Lower & Non-Overlapping = Significantly Better', fontsize=12)
plt.ylabel('Probability Density', fontsize=12)
plt.legend(loc='upper right', fontsize=10)
plt.tight_layout()
plt.savefig('mae_confidence_intervals.png', dpi=300, bbox_inches='tight')
plt.show()


# ==============================================================================
# Visualization 3: 2x2 Complete Metric Comparison (Regression + Classification)
# Goal: Compare USD errors, MAPE %, R², and 3-Tier Classification side-by-side.
# ==============================================================================
models = {
    'Reference Median': y_pred_ref,
    'Linear Regression': y_pred_lr,
    'Random Forest': y_pred_rf
}

q33, q67 = np.percentile(y_train, [33.3, 66.7])
y_test_cls = np.digitize(y_test, bins=[q33, q67])

usd_rows, mape_rows, r2_rows, cls_rows = [], [], [], []

for name, y_pred in models.items():
    mae_usd = mean_absolute_error(y_test, y_pred) * 1000
    rmse_usd = root_mean_squared_error(y_test, y_pred) * 1000
    mape = mean_absolute_percentage_error(y_test, y_pred) * 100
    r2 = r2_score(y_test, y_pred)
    
    usd_rows.extend([
        {'Metric': 'MAE (Avg Error)', 'Model': name, 'Value': mae_usd},
        {'Metric': 'RMSE (Large-Miss Penalty)', 'Model': name, 'Value': rmse_usd}
    ])
    mape_rows.append({'Model': name, 'MAPE (%)': mape})
    r2_rows.append({'Model': name, 'R² Score': r2})
    
    y_pred_cls = np.digitize(y_pred, bins=[q33, q67])
    cls_rows.extend([
        {'Metric': 'Accuracy', 'Model': name, 'Score': accuracy_score(y_test_cls, y_pred_cls)},
        {'Metric': 'Macro Precision', 'Model': name, 'Score': precision_score(y_test_cls, y_pred_cls, average='macro', zero_division=0)},
        {'Metric': 'Macro F1', 'Model': name, 'Score': f1_score(y_test_cls, y_pred_cls, average='macro', zero_division=0)}
    ])

fig, axes = plt.subplots(2, 2, figsize=(15, 11))

# Top-Left: USD Errors
ax1 = sns.barplot(data=pd.DataFrame(usd_rows), x='Metric', y='Value', hue='Model', palette='muted', edgecolor='gray', ax=axes[0, 0])
for c in ax1.containers:
    ax1.bar_label(c, fmt='$%.0f', fontsize=9.5, padding=3)
axes[0, 0].set_title('Error in Real Dollars ($ USD) — Lower is Better', fontweight='bold')
axes[0, 0].set_ylabel('Error ($ USD)')
axes[0, 0].set_xlabel('')
axes[0, 0].margins(y=0.15)

# Top-Right: MAPE %
ax2 = sns.barplot(data=pd.DataFrame(mape_rows), x='Model', y='MAPE (%)', hue='Model', palette='muted', edgecolor='gray', legend=False, ax=axes[0, 1])
for c in ax2.containers:
    ax2.bar_label(c, fmt='%.1f%%', fontsize=10, padding=3)
axes[0, 1].set_title('Average Percentage Error (% Off) — Lower is Better', fontweight='bold')
axes[0, 1].set_ylabel('Average Error (%)')
axes[0, 1].set_xlabel('')
axes[0, 1].margins(y=0.15)

# Bottom-Left: R² Score
ax3 = sns.barplot(data=pd.DataFrame(r2_rows), x='Model', y='R² Score', hue='Model', palette='muted', edgecolor='gray', legend=False, ax=axes[1, 0])
for c in ax3.containers:
    ax3.bar_label(c, fmt='%.3f', fontsize=10, padding=3)
axes[1, 0].axhline(0, color='black', linewidth=0.8)
axes[1, 0].set_title('Variance Explained (R² Score) — Higher is Better', fontweight='bold')
axes[1, 0].set_ylabel('R² Score')
axes[1, 0].set_xlabel('')
axes[1, 0].margins(y=0.18)

# Bottom-Right: 3-Tier Classification Metrics
ax4 = sns.barplot(data=pd.DataFrame(cls_rows), x='Metric', y='Score', hue='Model', palette='muted', edgecolor='gray', legend=False, ax=axes[1, 1])
for c in ax4.containers:
    ax4.bar_label(c, fmt='%.3f', fontsize=9.5, padding=3)
axes[1, 1].set_title('3-Tier Classification (Low/Med/High) — Higher is Better', fontweight='bold')
axes[1, 1].set_ylabel('Score (0.0 to 1.0)')
axes[1, 1].set_xlabel('')
axes[1, 1].set_ylim(0, 1.12)

plt.suptitle('Complete Model Performance Comparison: Regression & 3-Tier Classification', fontsize=16, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('metric_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

