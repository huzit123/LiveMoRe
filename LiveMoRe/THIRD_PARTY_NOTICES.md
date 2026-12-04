# Third-party source attributions

- **Live2K / LPENet:** the training framework, dataset utilities, reference retrieval, SWCA, and reconstruction components are adapted from the Live2K implementation: <https://github.com/CVL-UESTC/Live2K>.
- **Burstormer:** transformer encoder blocks in `models/archs/burstormer_eda.py` are adapted from *Burst Image Restoration and Enhancement* (arXiv:2304.01194). The supplied MIT notice is retained in `models/archs/BURSTORMER_LICENSE.txt`.
- **OMDNet:** NAFBlock, normalization, RMSNorm, and DTAM definitions in `models/archs/omoblur_official.py` retain their source attribution to `yudingchuan/OMDNet`, revision `4d0656b36b488c6acffe7fd0057bffa811d9d199`.
- **HVI-CIDNet:** `models/archs/hvi_transform.py` adapts RGB-to-HVI conditioning and retains the upstream MIT notice for Fediory Feng.
- **SwinIR / Swin Transformer:** window-based feature refinement in `models/archs/swin_transformer_arch.py` is inherited from the Live2K source.
- **NAFNet:** dynamic modulation builds on NAF-style residual blocks.
- **OpenAI CLIP:** the inherited optional loss utilities include the CLIP implementation under `models/losses/clip/`; CLIP is not used by the provided training configs. Source: <https://github.com/openai/CLIP>.

These acknowledgements describe source provenance. The third-party components retain their respective upstream license terms.
