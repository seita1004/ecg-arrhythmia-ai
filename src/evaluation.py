import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import GridSearchCV

def evaluate_model(y_pred:np.ndarray,y_true:np.ndarray) -> dict[str,float]:

    """
    モデルの評価指標を計算して辞書に格納する関数

    Args:
        y_pred: モデルの予測ラベル
        y_true: 正解ラベル

    Returns:
        dict[str,float]: 評価指標を格納した辞書
    """

    accuracy = accuracy_score(y_true,y_pred)
    precision = precision_score(y_true,y_pred)
    recall = recall_score(y_true,y_pred)
    f1 = f1_score(y_true,y_pred)

    evaluation_results = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }

    return evaluation_results

def evaluate_cv(grid:GridSearchCV) -> dict[str,float]:
    """
    bestパラメータを用いたクロスバリデーションの評価指標を計算して辞書に格納する関数
    
    Args:
        grid: GridSearchCVオブジェクト

    Returns:
        dict[str,float]: 評価指標を格納した辞書
    """

    results = grid.cv_results_
    best_index = grid.best_index_

    evaluation_cv = {
        "best_cv_mean_train_score"  : results["mean_train_score"][best_index],
        "best_cv_std_train_score"   : results["std_train_score"][best_index],
        "best_cv_mean_val_score"   : results["mean_test_score"][best_index],
        "best_cv_std_val_score"    : results["std_test_score"][best_index],
    }

    return evaluation_cv

def plot_confusion_matrix(y_pred:np.ndarray,y_true:np.ndarray) -> None:

    """
    混合行列をプロットする関数

    Args:
        y_pred: モデルの予測ラベル
        y_true: 正解ラベル

    Returns:
        None
    """

    cm = confusion_matrix(y_true,y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,display_labels=["N","V"])
    disp.plot(cmap="Blues")
    plt.show()


# ルートディレクトリと結果保存用ディレクトリのパスを設定
ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"
path = RESULTS_DIR / "experiment_results.csv"

def save_experiment_results(
        experiment_name:str,
        model_name:str,
        filter_name:str,
        normalize_name:str,
        add_feature_name:list[str],
        params:dict,
        evaluation_results:dict[str,float],
        best_cv_results:dict[str,float]
) -> None:
    
    """
    実験結果をファイルに保存する関数

    Args:
        experiment_name: 対応する実験の名前
        model_name: モデルの名前
        filter_name: フィルタの名前
        normalize_name: 正規化の名前
        add_feature_name: 追加した特徴量の名前
        params: モデルのパラメータ
        evaluation_results: 評価指標を格納した辞書
        best_cv_results: クロスバリデーションの評価指標を格納した辞書

    Returns:
        None
    """

    experiment_results_dir = {
        "experiment_name": experiment_name,
        "model": model_name,
        "filter": filter_name,
        "normalize": normalize_name,
        "add_feature": add_feature_name,
        "params": params,
        **evaluation_results,
        **best_cv_results
    }

    experiment_results_df = pd.DataFrame([experiment_results_dir])

    # 既存のCSVファイルに追記する
    # mode = "a"は追記モード、index=Falseはインデックスを保存しない
    experiment_results_df.to_csv(
        path,
        mode="a",
        index=False,
        header=not path.exists()
    )

def load_experiment_results() -> pd.DataFrame:
    """
    保存された実験結果を読み込む関数

    Returns:
        pd.DataFrame: 読み込んだ実験結果のDataFrame
    """

    experiment_results_df = pd.read_csv(path)

    return experiment_results_df


def plot_experiment_results(results_df:pd.DataFrame) -> None:
    """
    実験結果をプロットする関数

    Args:
        results_df: 実験結果を格納したDataFrame

    Returns:
        None
    """
    
    experiment_names = results_df["experiment_name"]
    f1_scores = results_df["f1"]
    recall_scores = results_df["recall"]
    accuracy_scores = results_df["accuracy"]
    precision_scores = results_df["precision"]
    mean_val_score = results_df["best_cv_mean_val_score"]
    std_val_score = results_df["best_cv_std_val_score"]

    #汎化性能の比較
    plt.figure(figsize=(8, 4))
    plt.plot(experiment_names, f1_scores, marker='o', label='F1 Score')
    plt.plot(experiment_names, recall_scores, marker='s', label='Recall')
    plt.plot(experiment_names, accuracy_scores, marker='^', label='Accuracy')
    plt.plot(experiment_names, precision_scores, marker='x', label='Precision')
    plt.title('Validation Scores for Different Experiments')
    plt.xlabel('Experiment')
    plt.ylabel('Score')
    plt.grid(axis="y",linestyle='-',alpha=0.3)
    plt.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    plt.show()

    #クロスバリデーションの比較
    plt.figure(figsize=(8, 4))
    plt.errorbar(
        experiment_names,
        mean_val_score, 
        yerr=std_val_score,
        fmt="o-",
        capsize=5,
        label='Mean ± Std',
    )
    plt.title("Cross-Validation Scores for Different Experiments")
    plt.xlabel("Experiment")
    plt.ylabel("Score")
    plt.grid(axis="y",linestyle='-',alpha=0.3)
    plt.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    plt.show()



    



