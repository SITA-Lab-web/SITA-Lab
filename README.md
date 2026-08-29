# SITA Lab

<p align="center">
  <img src="assets/logo.jpg" alt="SITA Lab logo" width="220">
</p>

This repository collects paper lists and related public resources for research directions in SITA Lab. Original papers are not stored in this repository; each entry links to the publisher page, DOI page, dataset, code repository, or other public resource.

## Research Directions

| Direction | Description | Entry |
| --- | --- | --- |
| Data-driven | Data-driven evolutionary computation, expensive optimization, distributed optimization, feature selection, and related applications. | [Papers](data-driven/papers.md) |

## Shared Resources

| Resource | Entry |
| --- | --- |
| Datasets | [Datasets](Datasets/README.md) |
| Black-box CDO Competition (benchmark + platform) | [CDO_Competition](Datasets/CDO_Competition/README.md) |

## Repository Structure

```text
.
|-- README.md
|-- assets/
|   `-- logo.jpg
|-- Datasets/
|   |-- README.md
|   |-- CDO_Competition/
|   |   |-- README.md
|   |   |-- Benchmarks/
|   |   |-- framework/
|   |   |-- proposal_2024.pdf
|   |   |-- proposal_2025.pdf
|   |   |-- TEVC2024-MASOIE/
|   |   |-- user_implement/
|   |   `-- util/
|   `-- WAIRD/
|       |-- WAIR-D_DOWNTILT_5_insert_code/
|       `-- WAIRD_DOWNTILT_5/
`-- data-driven/
    |-- BLS_LLSO_Code/
    |-- CA-LLSO_Code/
    |-- CCSA_DES_TEVC2025_Code/
    |-- DEAOE_Code/
    |-- eToSADE_Code/
    |-- HRCEA_Code/
    |-- MASOIE_TEVC2024_Code/
    `-- papers.md
```

## Maintenance Notes

- Keep each research direction in its own folder.
- Do not upload publisher PDFs unless redistribution is explicitly allowed.
- Prefer DOI, IEEE, Springer, ACM, ScienceDirect, official dataset, or official code links.
- Add dataset/code links only when they are public or approved for sharing.
