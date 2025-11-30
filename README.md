## URANS PINNSFORMER

* An attempt at extending the PINNSFormer architecture developed as published in [1] for unsteady and turbulent flow over a cylinder using the URANS PDE.
if __name__ == "__main__":
    args = config_args.parse_args()
    run_training(args)* Dataset: OpenFOAM data for a circular cylinder wake flow (Re=3900) [2]

## References

[1] Zhao, L. Z., Ding, X., & Prakash, B. A. (2023). PINNsFormer: A Transformer-Based Framework For Physics-Informed Neural Networks. *arXiv preprint arXiv:2307.11833*.

[2] Wallian, L., Jacquet, P., & Resseguier, V. (2025). OpenFOAM data for a circular cylinder wake flow (Re=3900) (Version V1) [Data set]. Recherche Data Gouv. https://doi.org/10.57745/6LG9AS

### BibTeX

```bibtex
@article{zhao2023pinnsformer,
  title={PINNsFormer: A Transformer-Based Framework For Physics-Informed Neural Networks},
  author={Zhao, Leo Zhiyuan and Ding, Xueying and Prakash, B Aditya},
  journal={arXiv preprint arXiv:2307.11833},
  year={2023}
}

@data{6LG9AS_2025,
  author = {WALLIAN, Laurence and JACQUET, Pierre and RESSEGUIER, Valentin},
  publisher = {Recherche Data Gouv},
  title = {{OpenFOAM data for a circular cylinder wake flow (Re=3900)}},
  year = {2025},
  version = {V1},
  doi = {10.57745/6LG9AS},
  url = {https://doi.org/10.57745/6LG9AS}
}
```