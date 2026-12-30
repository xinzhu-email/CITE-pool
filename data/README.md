# Data

The [two-batch example](section1/intersection/expr1.h5ad) is ready to run. It contains 19,083 PBMCs from HD-4 and P8, with 31,746 genes and 72 shared antibody-derived tags (ADTs). No additional download is needed for the example.

> **Large data files.** The bundled H5AD is about 82 MiB. Original study downloads may be much larger. Check file sizes at the source and allow extra space for extraction, intermediate files and trained models.

## Source datasets

The [experiment scripts](../experiments/README.md) read local files and never download data. The links below point to the original studies. Prepare the cell subsets, counts and feature names described below. CITEpool learns the protein configurations, RNA classifiers and transfer models during each run.

| Section | Study data and purpose |
| --- | --- |
| 1. PBMC integration | [COMBAT](https://doi.org/10.5281/zenodo.6120249) ([EGA record](https://ega-archive.org/studies/EGAS00001005493)) for `E1__HV` and `s1p1`–`s1p3`, [Keenan, GSE210065](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE210065) for `E2__HD-4` and `s2p2`, and [Hao, GSE164378](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE164378) for `E3__P8` and `s3p1`–`s3p3`. Both panels and the five-antibody masking experiment use these sources. |
| 2. Reference transfer | [COMBAT](https://doi.org/10.5281/zenodo.6120249) ([EGA record](https://ega-archive.org/studies/EGAS00001005493)) provides the reference (H00053 and H00058) and two queries (H00054 and N00023). [Keenan, GSE210065](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE210065) provides the external query (s2p2). Measured query proteins and external annotations are reserved for evaluation. |
| 3. Breast cancer | [Wu tumor atlas, GSE176078](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE176078) provides RNA for 26 tumors. [GSE199219](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE199219) provides the [CID3838 antibody counts, GSM5966799](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM5966799) for 2,223 matching cells. |
| 4. Spatial transfer | [GSE250490](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE250490) provides the colonic CITE-seq reference. In [SPATCH](https://spatch.pku-genomics.org/#/download), select COAD and Xenium Prime 5K. The transcriptome supplies query RNA. The adjacent-section 16-plex CODEX proteome is used only for regional evaluation. |

## Prepared file layout

Use paths relative to this directory. Each RNA file needs unique cell IDs and gene names, raw counts in `X` and batch names in `obs["batch"]`. In combined files set `var["feature_types"]` to `Gene Expression` or `Antibody Capture`. Match antibody and RNA measurements by cell ID.

| Input | Required contents |
| --- | --- |
| `section1/{intersection,full_panel}/expr{1,2,3}.h5ad` | Combined counts for 2, 3 and 7 batches, with `obs["subtype"]` for evaluation. For the full panel, supply `obsm["protein_measurement_mask"]` in antibody column order. |
| `section2/reference.h5ad` | Full RNA and all 191 measured antibody counts from H00058 and H00053. The decoder panel uses the 72 antibody names in the bundled Section 1 example. |
| `section2/H00054.h5ad`, `section2/N00023.h5ad`, `section2/s2p2.h5ad` | RNA counts for each query donor, with the donor ID as its batch name. Use gene names compatible with the reference. The script intersects measured genes and selects up to 3,000 variable genes on reference cells. |
| `section3/rna.h5ad`, `section3/cid3838.h5ad` | RNA from 26 tumors with donor IDs as batches. The antibody file holds raw counts for the matching CID3838 cells. |
| `section4/reference.h5ad`, `section4/query.h5ad` | Colonic reference RNA with HC, UCV and UCNB batches and a single Xenium query batch. Use the same 5,001 genes and distinct cell IDs across files. |
| `section4/antibodies.h5ad` | Ten measured reference antibody columns in `X`. Apply log1p to all 274 antibodies, subtract each cell's mean and select the ten columns named in [section4.py](../experiments/section4.py). |
