"""Mutation checks using the raw small matrix case, without an SDK or a device."""
import csv
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

from verify import inspect


def main(source):
    for change in ("output", "interval", "duplicate", "bytes", "counter"):
        with TemporaryDirectory() as temp:
            case=Path(temp)
            for name in ("topology.csv","plan.csv","calls.csv","owners.csv","y0.bin"):
                shutil.copyfile(source/name,case/name)
            inspect(case,"single",32,256,128,"split_n",1,[1,1])
            counts=[1,1]
            if change=="counter":
                counts[1]+=1
            elif change=="output":
                p=case/"y0.bin"
                data=bytearray(p.read_bytes())
                data[-1]^=1
                p.write_bytes(data)
            else:
                file="plan.csv" if change=="duplicate" else "owners.csv"
                with (case/file).open(newline="") as stream:
                    table=list(csv.DictReader(stream))
                if change=="duplicate":
                    table[1]["n0"]="0"
                elif change=="bytes":
                    table[-1]["h2d"]=str(int(table[-1]["h2d"])+1)
                elif change=="interval":
                    table[-1]["fc1"]=table[-1]["fc0"]
                with (case/file).open("w",newline="") as stream:
                    writer=csv.DictWriter(stream,fieldnames=list(table[0]))
                    writer.writeheader()
                    writer.writerows(table)
            try:
                inspect(case,"single",32,256,128,"split_n",1,counts)
            except ValueError:
                continue
            raise RuntimeError("accepted altered "+change)
    print("5/5 altered matrix results rejected")


if __name__=="__main__":
    main(Path(sys.argv[1]))
