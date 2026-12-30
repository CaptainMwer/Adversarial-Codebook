# Distribution and attribution

- The authors’ original source code is distributed under the [MIT license](LICENSE). The [terms for the trained codebooks](banks/LICENSE) apply separately to all five NPZ files.
- The [split manifest](splits.csv) contains image identifiers and split indicators for reproducing the evaluation. It contains no participant images, masks, video or survey responses.
- The [VAR implementation](VAR/) adapts [FoundationVision VAR](https://github.com/FoundationVision/VAR) for local loading, CPU execution and final-scale residual injection. The original [MIT license](VAR/LICENSE) is included.
- Obtain the VAR-d16, VAE, CLIP and detector weights and any additional detector repositories from their providers under their respective terms. The optional training example uses the astronaut photograph from a local scikit-image installation.

Use the code only for authorized evaluations. Keep private images, third-party weights and training outputs outside public version control.
