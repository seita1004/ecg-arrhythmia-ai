import numpy as np
import pandas as pd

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

def extract_rr_interval_feature(record_info: list[dict]) -> pd.DataFrame:
    """
    各レコードからRR間隔を抽出し、心拍ごとにRR間隔を格納したDataFrameを返す関数

    Args:
        record_info: 各レコードの情報を格納した辞書のリスト

    Returns:
        pd.DataFrame: 各心拍のRR間隔を格納したDataFrame
    """

    BEAT_SYMBOLS = [
        "N", "L", "R", "A", "a",
        "J", "S", "V", "E", "e",
        "j", "F", "f", "/", "Q"
    ]

    rr_list = []

    for record in record_info:
        record_id = record["record_id"]
        samples = record["samples"]
        symbols = record["symbols"]

        #isin関数を使って、BEAT_SYMBOLSに含まれるシンボルのインデックスを取得
        mask = np.isin(symbols, BEAT_SYMBOLS)

        beat_samples = samples[mask]
        beat_symbols = np.array(symbols)[mask]

        # RR間隔を計算する(fsを使ってサンプル数から秒数に変換)
        rr = np.diff(beat_samples) / record["fs"]

        # RR間隔の前後の値を取得するために、rr配列の前後にNaNを追加
        rr_prev = np.concatenate(([np.nan], rr))
        rr_next = np.concatenate((rr, [np.nan]))

        #各心拍ごとに辞書を作成し、リストに追加
        for beat_sample, beat_symbol,prev,next in zip(beat_samples, beat_symbols, rr_prev, rr_next):
            rr_list.append({
                "record_id": record_id,
                "center": beat_sample,
                "symbol": beat_symbol,
                "rr_prev": prev,
                "rr_next": next
            })

    rr_df = pd.DataFrame(rr_list)

    return rr_df