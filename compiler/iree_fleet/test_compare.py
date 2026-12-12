"""Use only the mock pins here. The public comparator always uses the real pins."""
from pathlib import Path
import sys
from unittest.mock import patch
from check import MOCK_OUTPUT,MOCK_HEADER,MOCK_WEIGHT,reject
from verify import _review,require
import compare

native,hal=map(Path,sys.argv[1:])
def mock_verify(folder,n):
    return _review(folder,n,MOCK_HEADER,MOCK_WEIGHT,MOCK_OUTPUT[n])
for n in (1,8,544):
    a,b=native/str(n),hal/str(n)
    reject(lambda:compare.pair(a,b,n))
    with patch.object(compare,"verify",mock_verify):
        result=compare.pair(a,b,n)
        require(result["matching_rows"]==32*n and result["output_sha256"]==MOCK_OUTPUT[n],"wrong pair")
        reject(lambda:compare.pair(b,a,n))
        reject(lambda:compare.pair(b,b,n))
        print("mock pair OK",n,"real pins and reversed or repeated HAL arms rejected")
