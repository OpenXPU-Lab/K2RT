"""Train an integer hidden-layer digit classifier on the official Optdigits split."""
import argparse
import csv
import hashlib
import json
import random
import struct
from io import StringIO
from pathlib import Path
from zipfile import ZipFile

ARCHIVE = "0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0"
WIDTH = 64
CLASSES = 10

def load_rows(archive, name, count):
    rows = [list(map(int, r)) for r in csv.reader(StringIO(archive.read(name).decode("ascii")))]
    if len(rows) != count or any(len(r)!=65 or not 0<=r[-1]<CLASSES or
                                 any(v<0 or v>16 for v in r[:-1]) for r in rows):
        raise ValueError("unexpected split or pixel range")
    return rows

def features(x, weights):
    out = []
    for w in weights:
        value = sum(a*b for a,b in zip(x,w))
        magnitude = (abs(value)+8)//16
        out.append(max(-128,min(127,-magnitude if value<0 else magnitude)))
    return out

def ridge(rows, weights):
    # Normal equations for ten class-indicator targets. Regularization makes the
    # symmetric matrix positive definite. Use partial pivoting for the solve.
    n = WIDTH
    matrix = [[0.0]*(n+CLASSES) for _ in range(n)]
    for row in rows:
        z = features(row[:-1],weights)
        for i, zi in enumerate(z):
            target = matrix[i]
            for j in range(i+1):
                target[j] += zi*z[j]
            target[n+row[-1]] += zi
    for i in range(n):
        for j in range(i):
            matrix[j][i]=matrix[i][j]
        matrix[i][i]+=1000
    for col in range(n):
        p=max(range(col,n),key=lambda i:abs(matrix[i][col]))
        matrix[col],matrix[p]=matrix[p],matrix[col]
        pivot=matrix[col][col]
        matrix[col]=[v/pivot for v in matrix[col]]
        for i in range(n):
            if i!=col:
                ratio=matrix[i][col]
                for j in range(col,n+CLASSES):
                    matrix[i][j]-=ratio*matrix[col][j]
    greatest=max(abs(r[n+c]) for r in matrix for c in range(CLASSES))
    return [[round(r[n+c]*126/greatest) for r in matrix] for c in range(CLASSES)]

def signed(values):
    return struct.pack(f"{len(values)}b",*values)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    if hashlib.sha256(args.archive.read_bytes()).hexdigest()!=ARCHIVE:
        raise ValueError("unexpected dataset archive")
    with ZipFile(args.archive) as archive:
        train=load_rows(archive,"optdigits.tra",3823)
        test=load_rows(archive,"optdigits.tes",1797)
    rng=random.Random(12011)
    w1=[[rng.choice((-38,38)) for _ in range(WIDTH)] for _ in range(WIDTH)]
    w2=ridge(train,w1)+[[0]*WIDTH for _ in range(32-CLASSES)]
    blobs={"w1.bin":b"".join(map(signed,w1)), "shifts.bin":bytes([4])*WIDTH,
           "w2.bin":b"".join(map(signed,w2))}
    args.output.mkdir(parents=True,exist_ok=True)
    correct=0
    labels=[]
    for i,row in enumerate(test):
        h=features(row[:-1],w1)
        y=[sum(a*b for a,b in zip(h,w)) for w in w2]
        pred=max(range(CLASSES),key=y.__getitem__)
        correct+=int(pred==row[-1])
        if i<8:
            dest=args.output/f"test-{i:04d}"; dest.mkdir(exist_ok=True)
            for name,data in dict(blobs,**{"x.bin":signed(row[:-1]),"tmp.expected":signed(h),
                                            "y.expected":struct.pack("<32i",*y)}).items():
                (dest/name).write_bytes(data)
            labels.append([i,row[-1],pred])
    result={"dataset_sha256":ARCHIVE,"train_rows":len(train),"test_rows":len(test),
            "correct":correct,"accuracy":correct/len(test),"device_subset_index_label_pred":labels,
            "weights":{k:hashlib.sha256(v).hexdigest() for k,v in blobs.items()}}
    (args.output/"training.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result))
if __name__=="__main__":
    main()

