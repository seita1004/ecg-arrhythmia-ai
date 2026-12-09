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

def plt_confusion_matrix(y_pred:np.ndarray,y_true:np.ndarray) -> None:

    """
    混合行列をプロットする関数

    Args:
        y_pred: モデルの予測ラベル
        y_true: 正解ラベル

    Returns:
        None
    """

    cm = confusion_matrix(y_true,y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(display_labels=["N","V"])
    plt.show()

def save_experiment_results(
        filter_name:str,
        model_name:str,
        add_feature_name:list[str],
        params:dict,
        evaluation_results:dict[str,float]
) -> None:
    
    """
    実験結果をファイルに保存する関数

    Args:
        model_name: モデルの名前
        add_feature_name: 追加した特徴量の名前
        params: モデルのパラメータ
        evaluation_results: 評価指標を格納した辞書

    Returns:
        None
    """

    experiment_results_dir = {
        "filter": filter_name,
        "model": model_name,
        "add_feature": add_feature_name,
        "params": params,
        **evaluation_results
    }

    experiment_results_df = pd.DataFrame([experiment_results_dir])

    # ルートディレクトリと結果保存用ディレクトリのパスを設定
    ROOT_DIR = Path(__file__).resolve().parent.parent
    RESULTS_DIR = ROOT_DIR / "results"

    # 既存のCSVファイルに追記する
    # mode = "a"は追記モード、index=Falseはインデックスを保存しない
    experiment_results_df.to_csv(RESULTS_DIR / "experiment_results.csv",mode="a",index=False)



