import matplotlib.pyplot as plt
import pandas as pd

def normalize(val_list):
    # TODO: Let it work perfectly
    #       Normal ones don't fit high precision requirement
    import numpy as np
    min_val = min(val_list)
    max_val = max(val_list)
    if min_val == max_val:
        raise ValueError("No meaning normalizing same values!")
    base = np.clip(val_list, min_val, max_val) / (max_val - min_val + 1e-16)
    return base
    
idx = pd.read_csv("data/processed/sentiment_daily_index.csv")
idx = idx["idx"].values.tolist()

stock = pd.read_csv("data/processed/000016-Out.csv")
idxrdet = stock["IdxDRet"].values.tolist()
cp = stock["Close Price"].values.tolist()
cpct = stock["Change Percent"].values.tolist()


# print(len(idx), len(idxrdet), len(cp), len(cpct))
# print(type(idx), type(idxrdet), type(cp), type(cpct))

X_axis = [i for i in range(len(idx))]

def main():
    plt.figure(figsize=(8, 6))
    plt.plot(X_axis, idx)
    plt.plot(X_axis, idxrdet)
    plt.plot(X_axis, cp)
    plt.plot(X_axis, cpct)
    plt.show()

if __name__ == "__main__":
    main()