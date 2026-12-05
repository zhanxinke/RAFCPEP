# Benchmark data

`train.fasta` and `test.fasta` are byte-identical copies of the main benchmark split included in [DeepCPP](https://github.com/GGCL7/DeepCPP/tree/main/Data). The split contains 980 CPP and 980 non-CPP sequences in training, and 246 CPP and 246 non-CPP sequences in testing. A FASTA identifier beginning with `pos` indicates CPP; one beginning with `neg` indicates non-CPP. Records contain standard amino acids.

| File | SHA-256 |
|---|---|
| `train.fasta` | `2ac1cab49403edf4858697b44eb40d68c0439887df51819635fdc30e88006199` |
| `test.fasta` | `394b653b64139a79529b62cf4743db0d3557154af553d1198f9754642fa319a0` |

`example.fasta` contains two unlabeled input sequences used to demonstrate inference. The local DeepCPP repository did not specify an explicit license for the benchmark data. Please check the source terms before publicly redistributing these files.
