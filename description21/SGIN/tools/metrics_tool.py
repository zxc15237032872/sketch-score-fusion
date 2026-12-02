import numpy as np
from scipy import stats
from sklearn.metrics import mean_squared_error, cohen_kappa_score, confusion_matrix

def calculate_metrics_attribute(y_pred, y_true):
    """
    Task 1: Attribute Score Evaluation (1-5 scale)
    Strategy: Strict Integer Evaluation
    """
    y_pred = np.array(y_pred).reshape(-1)
    y_true = np.array(y_true).reshape(-1)

    y_pred = np.round(y_pred).astype(int)
    y_true = np.round(y_true).astype(int)

    y_pred = np.clip(y_pred, 1, 5)
    y_true = np.clip(y_true, 1, 5)

    if len(np.unique(y_pred)) < 2 or len(np.unique(y_true)) < 2:
        srocc = 0.0
    else:
        srocc, _ = stats.spearmanr(y_true, y_pred)
        if np.isnan(srocc): srocc = 0.0

    kendall, _ = stats.kendalltau(y_true, y_pred, variant='b')
    if np.isnan(kendall): kendall = 0.0

    qwk = cohen_kappa_score(y_true, y_pred, labels=[1, 2, 3, 4, 5], weights='quadratic')
    if np.isnan(qwk): qwk = 0.0

    if len(np.unique(y_pred)) < 2:
        plcc = 0.0
    else:
        plcc, _ = stats.pearsonr(y_true, y_pred)
        if np.isnan(plcc): plcc = 0.0

    acc = np.mean(y_pred == y_true)
    acc_tolerance = np.mean(np.abs(y_pred - y_true) <= 1)

    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_true - y_pred))

    labels = [1, 2, 3, 4, 5]
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    row_sums = cm.sum(axis=1)
    class_acc = np.divide(
        cm.diagonal(),
        row_sums,
        out=np.zeros_like(cm.diagonal(), dtype=float),
        where=row_sums != 0
    )

    class_acc_dict = {f'Acc_Score_{i + 1}': acc for i, acc in enumerate(class_acc)}

    return {
        "SROCC": srocc,
        "Kendall": kendall,
        "QWK": qwk,
        "PLCC": plcc,
        "ACC": acc,
        "ACC_Tol1": acc_tolerance,
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "Class_Acc": class_acc_dict,
        "Confusion_Matrix": cm
    }

def calculate_metrics_total_score(y_pred, y_true):
    """
    Task 2: Total Score Evaluation (60-100 scale)
    Strategy: Continuous Regression
    """
    y_pred = np.array(y_pred, dtype=float).reshape(-1)
    y_true = np.array(y_true, dtype=float).reshape(-1)

    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_true - y_pred))

    if len(y_pred) < 2 or np.std(y_pred) < 1e-6:
        srocc, plcc = 0.0, 0.0
    else:
        srocc, _ = stats.spearmanr(y_true, y_pred)
        plcc, _ = stats.pearsonr(y_true, y_pred)
        if np.isnan(srocc): srocc = 0.0
        if np.isnan(plcc): plcc = 0.0

    return {
        "Total_MSE": mse,
        "Total_RMSE": rmse,
        "Total_MAE": mae,
        "Total_SROCC": srocc,
        "Total_PLCC": plcc
    }