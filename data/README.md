# Data

The [two-batch example](section1/intersection/expr1.h5ad) is ready to run. It contains 19,083 PBMCs from HD-4 and P8, with 31,746 genes and 72 shared antibody-derived tags (ADTs). No additional download is needed for the example.

> **Large data files.** The bundled H5AD is about 82 MiB. The prepared inputs for all four sections occupy about 1.50 GiB in total, including the example. The sizes below refer to the prepared files on disk. Original study downloads may be much larger. Check file sizes at the source and allow extra space for extraction, intermediate files and trained models.

## Source datasets

The [experiment scripts](../experiments/README.md) read local files and never download data. The links below point to the original studies. Reproducing the full experiments requires preparing the cell subsets, feature order, protein masks and reference assignments listed below.

| Section | Prepared size | Study data and purpose |
| --- | ---: | --- |
| 1. PBMC integration | 918 MiB | [COMBAT](https://doi.org/10.5281/zenodo.6120249) ([EGA record](https://ega-archive.org/studies/EGAS00001005493)) for `E1__HV` and `s1p1`–`s1p3`, [Keenan, GSE210065](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE210065) for `E2__HD-4` and `s2p2`, and [Hao, GSE164378](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE164378) for `E3__P8` and `s3p1`–`s3p3`. Both panels and the five-antibody masking experiment use these sources. |
| 2. Reference transfer | 174 MiB | [COMBAT](https://doi.org/10.5281/zenodo.6120249) ([EGA record](https://ega-archive.org/studies/EGAS00001005493)) provides the reference (H00053 and H00058) and two queries (H00054 and N00023). [Keenan, GSE210065](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE210065) provides the external query (s2p2). Measured query proteins and external annotations are reserved for evaluation. |
| 3. Breast cancer | 233 MiB | [Wu tumor atlas, GSE176078](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE176078) provides RNA for 26 tumors. [GSE199219](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE199219) provides the [CID3838 antibody counts, GSM5966799](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM5966799) for 2,223 matching cells. |
| 4. Spatial transfer | 213 MiB | [GSE250490](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE250490) provides the colonic CITE-seq reference. In [SPATCH](https://spatch.pku-genomics.org/#/download), select COAD and Xenium Prime 5K. The transcriptome supplies query RNA. The adjacent-section 16-plex CODEX proteome is used only for regional evaluation. |

## Prepared file layout

Use paths relative to this directory. Braces indicate alternatives.

| Input | Required contents |
| --- | --- |
| `section1/{intersection,full_panel}/expr{1,2,3}.h5ad` | Combined counts for 2, 3 and 7 batches. The full panel includes the protein measurement mask. |
| `section2/reference.h5ad` | Full RNA and 72 antibody counts for 18,399 reference cells. |
| `section2/healthy/taxonomy/tables/` | The r=2 protein tree with `cell_taxonomy_assignments.csv` and `taxonomy_edges.csv`. |
| `section2/healthy/reference_plus_H00054_query_rna.h5ad`, `section2/patient/reference_plus_N00023_query_rna.h5ad`, `section2/s2p2/reference_plus_s2p2_query_rna.h5ad` | Each contains reference and query RNA on the same 3,000 genes. Match the reference using cell IDs. |
| `section3/rna.h5ad`, `section3/cid3838.h5ad` | RNA for 64,490 cells and raw antibody counts for 2,223 matching cells. Set the ADT batch to CID3838. |
| `section4/input/rna_refrep_plus_r1clean_query.h5ad`, `section4/input/protein_refrep_rawclr_r1clean_query_masked.h5ad` | 12,529 unique reference cells and 146,971 spatial queries. The joint fit uses 12 copies of each reference cell, giving 297,319 rows. Preserve the cell IDs, `is_reference` flag and `original_clr` and `normalized_mask` layers. |
