import numpy as np

def extract_min_feature(X:np.ndarray,
                        start:int = 170,
                        end:int = 210
                    ) -> np.ndarray:
    
    #170〜210サンプル目の最小値を特徴量とする
    min_feature = X[:,start:end].min(axis=1)
    min_feature = min_feature.reshape(-1,1)

    return min_feature