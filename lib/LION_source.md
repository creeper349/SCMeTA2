# Lipid Ontology (LION)

`LION.obo` is the original **Supplemental File 1 LION.obo** from Molenaar MR, Jeucken A, Wassenaar TA, van de Lest CHA, Brouwers JF, Helms JB. [LION/web: a web-based ontology enrichment tool for lipidomic data analysis](https://doi.org/10.1093/gigascience/giz061), *GigaScience* 8(6), giz061 (2019).

- [PMC article and supplementary data](https://pmc.ncbi.nlm.nih.gov/articles/PMC6541037/) · [Supplement archive](https://pmc-oa-opendata.s3.amazonaws.com/PMC6541037.1/giz061_supplemental_files.zip) · [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/)
- The original file is unmodified. Its OBO 1.2 header records 9 April 2019. It contains 60,017 terms, of which 24 are obsolete. Lipid-to-class associations are encoded directly by `is_a` relationships.
- This is the published 2019 snapshot. Coverage may differ from later changes to LION/web. Unsupported species require user-provided mappings or an additional ontology.
- To restore the original file, run `python scripts/download_lion.py` from the project directory. An existing file is kept.
