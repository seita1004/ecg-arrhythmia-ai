import numpy as np

def extract_min_feature(X:np.ndarray,
                        start:int=0,
                        end:int=None
                    ) -> np.ndarray:

    """
    指定した波形の範囲内から最小値を抽出し、特徴量として追加する関数

    Args:
        X: 元の波形データ（2次元配列）
        start: 抽出する範囲の開始インデックス
        end: 抽出する範囲の終了インデックス（Noneの場合は最後まで）

    Returns:
        np.ndarray: 最小値を特徴量として追加した新しい配列
    """
    
    min_feature = X[:,start:end].min(axis=1)
    min_feature = min_feature.reshape(-1,1)

    return min_feature

def extract_max_feature(X:np.ndarray,
                        start:int=0,
                        end:int=None
                    ) -> np.ndarray:

    """
    指定した波形の範囲内から最大値を抽出し、特徴量として追加する関数
    
    Args:
        X: 元の波形データ（2次元配列）
        start: 抽出する範囲の開始インデックス
        end: 抽出する範囲の終了インデックス（Noneの場合は最後まで）
        
    Returns:
        np.ndarray: 最大値を特徴量として追加した新しい配列
    """
    
    max_feature = X[:,start:end].max(axis=1)
    max_feature = max_feature.reshape(-1,1)

    return max_feature