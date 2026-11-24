# Input data (not distributed with this repository)

Download the following inputs from their original sources and place them in this directory. Keep the filenames below (rename the downloaded file if necessary). Do not commit the data or extracted records.

| Source | Required file | Where to obtain it |
|---|---|---|
| Aggarwala & Voight (2016), Nature Genetics | `ng-Copy1.3511-tab8.csv` | [Original publication and supplementary material](https://doi.org/10.1038/ng.3511), population-specific 7-mer substitution table (population-specific autosomal substitution table; verify the original supplement against the expected columns). The expected input is the semicolon-separated seven-column version containing source, target, African, Asian, European, reverse-complement source and target; the local filename is not necessarily the publisher's filename. |
| Carlson et al. (2018), Nature Communications | `41467_2018_5936_MOESM3_ESM.xlsx` | [Original publication](https://doi.org/10.1038/s41467-018-05936-5), Supplementary Data 1, 7-mer sheet. |
| Jónsson et al. (2017), Nature | `41586_2017_BFnature24018_MOESM2_ESM.zip` | [Original publication](https://doi.org/10.1038/nature24018), Supplementary Table 4, archive of proband VCFs. Keep the archive intact. |
| UCSC GRCh38/hg38 | `hg38.2bit` | [UCSC download](https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.2bit). |

For example, from the repository root:

```bash
wget -c https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.2bit -O data/hg38.2bit
```

The preprocessing script creates `data/jonsson_dnm_cycle_outputs/` locally. The directed count table contains all 49,152 directed edges, including zeros, and 98,579 retained events. Raw and derived records remain local. Observe the original data providers' terms of use.

## Inputs for the original analyses

The original scripts also expect `Human_DNA.km1.txt` through `Human_DNA.km7.txt` (genomic word frequencies), and can build `mutation_pairs.npz` from the AV table. The source archive contains these local files, but their exact genome-counting workflow is not documented in the current repository. Do not assume any arbitrary k-mer frequency file reproduces the original results.

The existing AV file has SHA-256 `cfba94c0f44581f6072f78ba078c7050095111471b2c134b5b42a7a25c5c66f9` (byte-level check, including CSV formatting). The exact publisher download and conversion to this local filename still need confirmation.
