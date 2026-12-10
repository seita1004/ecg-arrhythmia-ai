import numpy as np
import wfdb
from pathlib import Path
from scipy.signal import butter, sosfiltfilt

def load_data(data_dir:str | Path) -> list[dict]:

    """
    MIT-BIHの心電図データを読み込み、各レコードの情報を格納した辞書のリストを返す関数
    
    Args:
        data_dir: MIT-BIHのデータが格納されているディレクトリのパス

    Returns:
        list[dict]: 各レコードの情報を格納した辞書のリスト
    """

    data_dir = Path(data_dir)

    #どのレコードIDが存在するのかを調べる
    record_ids = sorted(
        path.stem for path in data_dir.glob("*.hea")
    )

    if not record_ids:
        raise ValueError(f"{data_dir}からレコードIDを取得できませんでした。データが存在するか確認してください。")

    record_info = []

    for record_id in record_ids:
        path = str(data_dir / record_id)
        record = wfdb.rdrecord(path)
        ann = wfdb.rdann(path, "atr")

        patient_id = "201" if record_id == "202" else record_id  # 202は201と同じ患者のデータなので、患者IDを201に統一する
        symbols = ann.symbol
        samples = ann.sample
        fs = record.fs

        # MLII誘導が存在しない場合はスキップする
        if "MLII" not in record.sig_name:
            continue

        # MLII誘導のインデックスを取得する
        channel_index = record.sig_name.index("MLII")

        signal = record.p_signal[:,channel_index]
        channel = record.sig_name[channel_index]

        record_info.append(
            {
                "record_id": record_id,
                "patient_id": patient_id,
                "symbols": symbols,
                "samples": samples,
                "signal": signal,
                "fs": fs,
                "channel": channel
            }
        )

    return record_info



def bandpass_filter(
        record_info:list[dict],
        N:int=4,
        Wn:list=[0.5,40],
        fs:int=360
) -> list[dict]:

    """
    各レコードの心電図信号にバンドパスフィルタを適用する関数

    Args:
        record_info: 各レコードの情報を格納した辞書のリスト
        N: フィルタの次数
        Wn: 正規化されたカットオフ周波数のリスト（[low, high]）
        fs: サンプリング周波数（Hz）

    Returns:
        
    """
    
    sos = butter(
        N=N,
        Wn=Wn,
        btype="bandpass",
        fs=fs,
        output="sos"
    )

    fltered_record_info = []
    
    for record in record_info:
        new_record = record.copy()

        signal = new_record["signal"]
        filtered_signal = sosfiltfilt(sos,signal)
        new_record["signal"] = filtered_signal

        fltered_record_info.append(new_record)

    return fltered_record_info


def extract_beat(
        record_info: list[dict],
        before_sec:float = 0.3,
        after_sec:float = 0.5
) -> list[dict]:

    """
    各レコードの心拍情報を切り出し、心拍ごとの情報を格納した辞書のリストを返す関数
    
    Args:
        record_info: 各レコードの情報を格納した辞書のリスト
        before_sec: 心拍の中心から前に切り出す時間（秒）
        after_sec: 心拍の中心から後に切り出す時間（秒）
        
    Returns:
        list[dict]: 切り出した各心拍の情報を格納した辞書のリスト
    """

    beat_data = []
    
    for record in record_info:
        record_id = record["record_id"]
        patient_id = record["patient_id"]
        fs = record["fs"]
        signal = record["signal"]
        samples = record["samples"]
        symbols = record["symbols"]
        channel = record["channel"]

        before = int(fs*before_sec)  #心拍の前の波形を切り出す
        after = int(fs*after_sec)    #心拍の後の波形を切り出す
    
        for center,symbol in zip(samples,symbols):
            if center - before < 0 or center + after > len(signal):
                continue
            beat = signal[center-before : center+after]
    
            #NかVかの二値分類を考える
            if symbol == "N":
                label = 0
            elif symbol == "V":
                 label = 1
            else:
                continue
    
            beat_data.append({
                "record_id": record_id,
                "patient_id": patient_id,
                "fs": fs,
                "center": center,
                "symbol": symbol,
                "channel": channel,
                "beat":beat,
                "label":label
            })
    
    return beat_data


