"""Package the fixed UCI test split with an independent scalar oracle."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZipFile

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root/"tests"/"conformance"))
from replay import oracle, require


def pack(archive, dest):
    fixtures = root/"examples"/"digits"/"fixture"
    meta = json.loads((fixtures/"training.json").read_bytes())
    require(sha256(archive.read_bytes()).hexdigest() == meta["dataset_sha256"] ==
            "0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0", "UCI archive")
    weights = []
    for name in ("w1.bin", "shifts.bin", "w2.bin"):
        data = (fixtures/"test-0000"/name).read_bytes()
        require(sha256(data).hexdigest()==meta["weights"][name], name)
        weights.append(data)
    with ZipFile(archive) as z:
        rows = z.read("optdigits.tes").splitlines()
    require(len(rows)==1797, "test split")
    payload = bytearray(b"".join(weights))
    for i, line in enumerate(rows):
        row = bytes(map(int, line.split(b",")))
        require(len(row)==65 and max(row[:64])<=16 and row[64]<10, "input")
        tmp, y = oracle(row[:64], *weights)
        if i<8:
            case = fixtures/f"test-{i:04d}"
            for name, data in (("x.bin",row[:64]),("tmp.expected",tmp),("y.expected",y)):
                require((case/name).read_bytes()==data, "frozen subset")
        payload.extend(row + tmp + y)
    with dest.open("xb") as out:
        out.write(payload)
    print(sha256(payload).hexdigest(), dest)


if __name__=="__main__":
    pack(*map(Path,sys.argv[1:]))
