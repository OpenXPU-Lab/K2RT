"""Extract logical KL1 code from the linked XtDK ELF32 format used by K2RT."""
import argparse
import struct
from pathlib import Path

def require(condition,reason):
    if not condition: raise ValueError(reason)

def image(blob):
    require(len(blob)>=52 and blob[:7]==b"\x7fELF\x01\x01\x01","little-endian ELF32 required")
    require(struct.unpack_from("<HHII",blob,16)==(2,254,1,0),"unexpected KL1 executable format or entry")
    programs,sections=struct.unpack_from("<II",blob,28)
    header,psize,np,ssize,count,names_idx=struct.unpack_from("<6H",blob,40)
    require(header==52 and (not np or (psize==32 and programs>=52 and programs+psize*np<=len(blob))),"ELF header")
    require(sections>=52 and ssize==40 and 0<names_idx<count and sections+count*ssize<=len(blob),"section table")
    rows=[struct.unpack_from("<10I",blob,sections+i*ssize) for i in range(count)]
    def contents(row):
        start,size=row[4:6]
        require(start+size<=len(blob),"section extends beyond file")
        return blob[start:start+size]
    require(rows[names_idx][1]==3,"bad names table")
    names=contents(rows[names_idx])
    code=[]
    for row in rows:
        end=names.find(b"\0",row[0])
        require(end>=row[0],"invalid section name")
        if names[row[0]:end]==b"KERNEL":
            require(row[1:4]==(1,6,0) and row[5]>0 and row[5]%4==0 and row[8]>=4,"invalid KERNEL section")
            code.append(contents(row))
    require(len(code)==1,"exactly one KERNEL section required")
    return bytes(code[0])

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("elf",type=Path);parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.write_bytes(image(args.elf.read_bytes()))

