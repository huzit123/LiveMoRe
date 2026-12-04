# Paper-to-code correspondence

The network follows the processing order in the paper: MTAF → RTA → HDPM → feature refinement → RGB reconstruction. All branches operate on the same internal H/4 × W/4 grid before reconstruction.

| Paper component | Public class / attribute | Implementation | Previous HB name |
| --- | --- | --- | --- |
| Full network | `LiveMoRe` | `models/archs/livemore_arch.py` | `LPENet` |
| Reference feature extraction | `reference_encoder` | `ContentExtractor` in `base_arch.py` | `content_extractor` |
| Multi-scale Temporal Alignment and Fusion (§4.1) | `MTAF` / `mtaf` | `mtaf.py` | `TemporalMAEBFusion` / `fusion` |
| Coarse-to-fine motion alignment | `CoarseToFineAlignment` | `mtaf.py` | `PairMAEBAlignment` |
| Reference Texture Aggregation (§4.2) | `RTA` / `rta` | `rta.py` | Separate retrieval, alignment, attention, and fusion modules |
| Top-K reference retrieval | `TopKReferenceRetrieval` / `rta.retrieval` | `reference_retrieval.py` | `RefPatchReorderer_TopK` / `reorder` |
| Local refinement (LR) | `LocalReferenceRefinement` / `rta.local_refinement` | `rta.py` | `RefCandidateAlignment` / `ref_align` |
| Similar-Window Cross-Attention | `SimilarWindowCrossAttention` / `rta.swca` | `rta.py` | `cross_atten` |
| Target/temporal/texture fusion | `TextureFusion` / `rta.texture_fusion` | `rta.py` | `RefAppearanceMotionFusion` / `restore_fusion` |
| HVI Dual-branch Photometric Modulation (§4.3) | `HDPM` / `hdpm` | `hdpm.py` | `HVIDualEnhanceNet` / `enhancer` |
| HVI conditioning, fixed κ = 0.2 | `RGBHVI` / `hdpm.hvi` | `hvi_transform.py` | Same transform |
| Dynamic feature modulation | `DynamicNAFBlock` | `photometric_blocks.py` | Previously in `guided_enhance_arch.py` |
| Feature refinement | `FeatureRefinement` / `refinement` | `livemore_arch.py` | `body` + `conv_after_body` |
| RGB reconstruction | `ReconstructionHead` / `reconstruction` | `livemore_arch.py` | `upconv1`, `upconv2`, `conv_hr`, `conv_last` |
| Input dataset | `LivePhotoDataset` | `data/paired_image_dataset.py` | `SRDataset` |
| Auxiliary temporal loss configuration (§4.4) | `train.temporal_aux_weights` | Training YAML and `models/train_model.py` | `hybrid_aux_weights` |

Intensity modulation uses the target intensity; reference modulation acts on the color branch. HVI is a conditioning representation: both branches retain the complete fused feature tensor, and the network predicts RGB outputs.

The reconstruction head upsamples the internal feature grid by 4×, producing an image at reference resolution. This is distinct from the LQ-to-output ratio, which depends on the input video resolution.

## Existing HB checkpoints

`LiveMoRe.load_state_dict(..., strict=True)` accepts existing HB parameter names and maps them to the new hierarchy. Keys and shapes are still checked strictly; different experimental architectures are not silently accepted. The original tensor values are retained.

To save a checkpoint with the new names:

```bash
python scripts/convert_hb_checkpoint.py \
  --input /path/to/hb_checkpoint.pth \
  --output pretrained/livemore_livespectrum.pth
```

This converts network weights only. It does not migrate optimizer state. Use `path.pretrain_network_g` for weight initialization; `path.resume_state` is intended for training states saved by this release.

The release removes the unused temporary TSA module constructed and deleted during HB initialization. New training runs therefore use a different initial random draw sequence. Loading the same trained checkpoint preserves the network computation; the release does not promise identical initialization from a shared random seed.
