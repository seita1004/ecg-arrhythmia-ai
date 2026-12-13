import numpy as np
import joblib
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.model_selection import GridSearchCV

def split_data(
        X:np.ndarray,
        y:np.ndarray,
        groups:np.ndarray,
        test_size:float  =0.2,
        random_state:int = 42
) -> tuple[np.ndarray,...]:

    """
    データを train, validation, test に分割する関数

    Args:
        X: 特徴量の配列
        y: ラベルの配列
        groups: 各サンプルが属するグループの配列（同じグループのサンプルは同じ分割に入る）
        test_size: 各分割で分けるグループの割合
        random_state: 乱数シード

    Returns:
        tuple[np.ndarray,...]: 学習用、検証用、テスト用に分割された特徴量、ラベル、グループIDのタプル
    """

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=random_state
    )
    
    trainval_idx,test_idx = next(
        splitter.split(X, y, groups=groups)
    )

    X_trainval = X[trainval_idx]
    y_trainval = y[trainval_idx]

    X_test = X[test_idx]
    y_test = y[test_idx]

    # X_trainval の各行に対応する記録IDを、同じ順番で取り出す。
    # 2回目の分割で、同じ記録の拍が train と val にまたがらないようにする。
    groups_trainval = groups[trainval_idx]  

    train_idx,val_idx = next(
        splitter.split(X_trainval, y_trainval, 
        groups=groups_trainval)
    )

    X_train = X_trainval[train_idx]
    y_train = y_trainval[train_idx]

    X_val = X_trainval[val_idx]
    y_val = y_trainval[val_idx]

    groups_train = groups_trainval[train_idx]
    groups_val = groups_trainval[val_idx]

    groups_test = groups[test_idx]

    # train, val, test のグループIDが重複していないことを確認する
    assert not set(groups_train) & set(groups_val)
    assert not set(groups_train) & set(groups_test)
    assert not set(groups_val) & set(groups_test)

    return (
        X_train, y_train, groups_train, 
        X_val, y_val, groups_val, 
        X_test, y_test, groups_test
    )


def tune_model(
        model,
        grid_params,
        X_train:np.ndarray,
        y_train:np.ndarray,
        groups_train:np.ndarray,
        n_splits:int = 5,
        scoring:str = "f1"
) -> GridSearchCV:

    """
    モデルのパイパーパラメータをグリッドリサーチでチューニングする関数

    Args:
        model: チューニングするモデル
        grid_params: グリッドリサーチで探索するパラメータの辞書
        X_train: 学習用の特徴量
        y_train: 学習用のラベル
        groups_train: 学習用のグループID
        n_splits: K分割交差検証の分割数
        scoring: 評価指標

    Returns:
        GridSearchCV: グリッドリサーチの結果
    """

    grid = GridSearchCV(
        model,
        grid_params,
        cv = StratifiedGroupKFold(n_splits=n_splits),
        n_jobs=-1,
        scoring = scoring,
        verbose=2,
        return_train_score=True
    )

    grid.fit(X_train,y_train,groups=groups_train)

    return grid

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT_DIR / "models"

def save_model(model,model_name:str,directory:str="") -> None:
    """
    学習済みモデルを保存する関数

    Args:
        model: 保存する学習済みモデル
        model_name: 保存するモデルの名前
        directory: 保存先のディレクトリ

    Returns:
        None
    """
    
    save_dir = MODEL_DIR / directory  if directory else MODEL_DIR

    save_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, save_dir/f"{model_name}.joblib")

def load_model(model_name:str,directory:str="") -> object:
    """
    学習済みモデルを読み込む関数

    Args:
        model_name: 読み込むモデルの名前
        directory: 読み込むモデルが保存されているディレクトリ

    Returns:
        学習済みモデル
    """

    load_dir = MODEL_DIR / directory if directory else MODEL_DIR

    return joblib.load(load_dir/f"{model_name}.joblib")