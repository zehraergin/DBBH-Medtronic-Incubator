"""Role 1: Data loader (Lola)."""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import wfdb
from collections import Counter
from dataclasses import dataclass

DATA_DIR = 'mitdb'

# ---------- Label map and split ----------
LABEL_MAP = {
    'N':'N','L':'N','R':'N','e':'N','j':'N',   # normal
    'A':'S','a':'S','J':'S','S':'S',           # supraventricular ectopic
    'V':'V','E':'V',                           # ventricular ectopic
    'F':'F',                                   # fusion
    '/':'Q','f':'Q','Q':'Q',                   # paced / unclassifiable
}

DS1 = ['101','106','108','109','112','114','115','116','118','119','122','124',
       '201','203','205','207','208','209','215','220','223','230']   # train
DS2 = ['100','103','105','111','113','117','121','123','200','202','210','212',
       '213','214','219','221','222','228','231','232','233','234']   # test

# ---------- Loader ----------
@dataclass
class Record:
    name: str
    signal: np.ndarray        # 1-D, mV, one lead
    fs: int
    lead: str
    beat_samples: np.ndarray  # absolute sample index of each beat
    beat_labels: np.ndarray   # N/S/V/F/Q
    beat_symbols: np.ndarray  # original MIT-BIH symbol

def load_record(name, data_dir=DATA_DIR, lead='MLII'):
    rec = wfdb.rdrecord(f'{data_dir}/{name}')
    ann = wfdb.rdann(f'{data_dir}/{name}', 'atr')
    if lead not in rec.sig_name:
        raise ValueError(f'Record {name} has leads {rec.sig_name}, no {lead}')
    sig = rec.p_signal[:, rec.sig_name.index(lead)]
    keep = [(s, sym) for s, sym in zip(ann.sample, ann.symbol) if sym in LABEL_MAP]
    samples = np.array([k[0] for k in keep])
    symbols = np.array([k[1] for k in keep])
    labels = np.array([LABEL_MAP[s] for s in symbols])
    return Record(name, sig, rec.fs, lead, samples, labels, symbols)

def load_split(which='train'):
    return [load_record(n) for n in (DS1 if which == 'train' else DS2)]
