"""Independently score the frozen classifier on the original UCI test split."""
import csv
import io
import json
import struct
import sys
from pathlib import Path
from zipfile import ZipFile
from replay import oracle, sha, require, read


def score(archive, fixtures):
    meta = read(fixtures/'training.json')
    require(sha(archive.read_bytes()) == meta['dataset_sha256'] ==
            '0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0','dataset identity')
    names = ('w1.bin','shifts.bin','w2.bin')
    model = [(fixtures/'test-0000'/n).read_bytes() for n in names]
    require({n:sha(w) for n,w in zip(names,model)} == meta['weights'] and
            model[-1][640:]==bytes(22*64), 'weight digest or padding')
    with ZipFile(archive) as z:
        require(len(z.read('optdigits.tra').splitlines())==meta['train_rows']==3823, 'train split')
        test = list(csv.reader(io.StringIO(z.read('optdigits.tes').decode('ascii'))))
    require(len(test)==meta['test_rows']==1797, 'test split')
    matrix = [[0]*10 for _ in range(10)]
    subset = []
    for i,row in enumerate(test):
        x = bytes(map(int,row[:-1]))
        label = int(row[-1])
        require(0 <= label < 10 and max(x)<=16, 'test range')
        tmp,y = oracle(x,*model)
        pred = max(range(10), key=struct.unpack('<32i',y).__getitem__)
        matrix[label][pred] += 1
        if i<8:
            frozen = fixtures/f'test-{i:04}'
            for name, data in zip(('x.bin',*names,'tmp.expected','y.expected'),(x,*model,tmp,y)):
                require((frozen/name).read_bytes()==data, f'subset drift {i} {name}')
            subset.append([i,label,pred])
    correct = sum(matrix[i][i] for i in range(10))
    require(subset==meta['device_subset_index_label_pred'] and correct==meta['correct']
            and correct/len(test)==meta['accuracy'], 'classifier result drift')
    return {'source':'CPU scalar integer oracle', 'correct':correct, 'total':len(test),
            'device_subset_index_label_pred':subset, 'confusion_matrix':matrix,
            'weights':meta['weights'], 'dataset_sha256':meta['dataset_sha256']}


if __name__=='__main__':
    print(json.dumps(score(*map(Path,sys.argv[1:])), indent=2))
