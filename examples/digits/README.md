# Integer digit recognition

E. Alpaydin and C. Kaynak’s *Optical Recognition of Handwritten Digits* supplies 64 integer pixel counts and disjoint writer groups for training and testing. The source data and the eight repackaged test examples are licensed under CC BY 4.0. This project trained the weights and converted the examples to little-endian binary. [UCI dataset and attribution](https://doi.org/10.24432/C50P49) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

Download the original archive from the [official dataset page](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits). Run `python train.py /path/to/optdigits.zip /path/to/output`. The script verifies the archive SHA-256 before reading it.

The first signed projection uses a seeded random feature map, a four-bit right shift with ties away from zero, and signed saturation. A ridge classifier fitted on the 3,823 training rows supplies ten rows of signed output weights, physically padded to 32 rows. The application takes the first ten scores and selects their argmax on the host. The 1,797 test rows remain outside fitting. The frozen first eight are a predetermined hardware subset, including examples where the classifier predicts the wrong digit. Compare the scores even for those cases. Fixture files contain pixel rows, weights, shifts, reference intermediates and reference outputs.

