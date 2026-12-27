<p align="center">
  <img src="docs/images/s2_vs_naip.jpg" alt="The same place in Ames, Iowa, from Sentinel-2 at 10 m and from NAIP aerial imagery at 0.6 m" width="100%">
</p>
<p align="center"><sub>The gap this project works on: the same streets from Sentinel-2 at 10 m and from aerial imagery at 0.6 m. Pairs like this are what Stage A trains on. Neither side is model output.</sub></p>

<p align="center">
  <img alt="model" src="https://img.shields.io/badge/model-diffusion%20SR-222222?style=flat-square">
  <img alt="input" src="https://img.shields.io/badge/input-Sentinel--2%20L2A-222222?style=flat-square">
  <img alt="scale" src="https://img.shields.io/badge/scale-4x%20to%202.5%20m-222222?style=flat-square">
  <img alt="status" src="https://img.shields.io/badge/status-R&D-222222?style=flat-square">
</p>

<p align="center">
  <b>Sharper Sentinel-2 from several revisits at once: a diffusion model that keeps detail which persists over time and drops what does not.</b><br>
  Showcase: design, training progress and honest status. The code lives in a private working repository.
</p>

---

## Why this exists

Sentinel-2 is free and global, but 10 m pixels are too coarse for many Thai fields, roofs and roads. Super resolution models can sharpen it, and the generative ones produce very convincing detail. The problem is that some of that detail is invented.

The best known open models also come from somewhere else. One widely used multi image model uses a 2018 era GAN trained only on US imagery, and does not transfer well outside the US. A newer diffusion based method handles all 12 bands, but looks at only one image at a time.

Teerathap-SR combines the two ideas. Sentinel-2 passes over the same place every few days. Detail that is real shows up in look after look; detail that is noise or hallucination does not. Conditioning a diffusion model on several revisits should reinforce the first and average out the second. The longer term goal is to adapt it to Thai landscapes.

![Two single Sentinel-2 looks and the median of twelve looks over the same place](docs/images/revisits.jpg)

<sub>The idea in raw data: two single looks at Ames, Iowa, and the median of twelve looks from one summer. Roofs and roads stay the same, fields and light change. No model was used here.</sub>

The picture also shows the limit. A median makes the scene steadier but not sharper. The extra looks carry slightly different sampling of the same ground, and the job of the model is to use that instead of averaging it away.

## How it works

<img src="docs/images/hero.png" alt="Teerathap-SR: multi temporal diffusion super resolution for Sentinel-2" width="100%">

![Temporal encoder, diffusion UNet for RGB, band fusion for all 12 bands, and a distilled student for serving. Diagram by the author.](docs/images/architecture.png)

| Sentinel-2 bands | Native pixel | Handled by | Target |
|---|---|---|---|
| B2, B3, B4 | 10 m | Stage A, diffusion | 2.5 m |
| B8 | 10 m | Stage B, fusion | 2.5 m |
| B5, B6, B7, B8A, B11, B12 | 20 m | Stage B, fusion | 2.5 m |
| B1, B9 | 60 m | Stage B, fusion | 2.5 m |

**Stage A: multi temporal RGB.** A shared CNN encodes each of T looks, and attention pooling combines them. Revisit order does not matter. A diffusion UNet (v-prediction, EDM noise schedule) is conditioned on that feature and a bicubic upsample, and produces RGB at 4× (10 m to 2.5 m).

**Stage B: all 12 bands.** A guided, RRDB style fusion network upsamples the 20 m and 60 m bands using the super resolved RGB as a spatial prior. A spectral consistency loss, following Wald's protocol, requires that downsampling the output gives back the input reflectance, so the colours of the land do not drift.

**Serving.** The multi step sampler is distilled into a one to four step student, so the API can run on demand without a GPU kept running all the time.

## Results so far

![Held-out PSNR at 3k, 6k and 40k steps, with the discarded EMA bug run. Diagram by the author.](docs/images/training.png)

Stage A trained on SEN2NAIP pairs (real Sentinel-2 against NAIP aerial imagery) on a single A100. Every checkpoint is scored on the same 270 held-out tiles that were never used in training.

| Checkpoint | Held-out tiles | PSNR | SSIM |
|---|---|---|---|
| step 3,000 | 270 | 27.76 dB | 0.697 |
| step 6,000 | 270 | 29.96 dB | 0.729 |
| step 40,000 | 270 | 30.44 dB | 0.722 |
| step 40,000 | 863 (larger, harder set) | 28.04 dB | 0.650 |

Going from step 3,000 to 6,000 gained 2.2 dB. The next 34,000 steps gained about 0.5 dB, roughly 52 times less per step. That is the normal shape of diffusion training, and it says the next A100 hours are better spent on Stage B and the baseline comparison than on more Stage A steps.

Two details in the table deserve a second look. SSIM went down slightly between 6,000 and 40,000 steps (0.729 to 0.722) while PSNR went up, so the last stretch did not improve everything. And the same checkpoint scores 2.4 dB lower on the 863 tile set, which means a PSNR number only says something next to the tiles it was measured on.

**A bug worth showing.** One resumed run scored 18.28 dB even though its loss curve looked healthy. The cause was the EMA weights being initialised before the checkpoint loaded, so every EMA checkpoint after a resume was silently wrong. It was fixed, covered with regression tests, and the run was repeated. The table above uses only the fixed runs.

EMA keeps a slow moving average of the weights, and that average is what gets evaluated. Starting it from random weights after a resume means the average is mostly noise for a long time, while the live weights, and the loss, look fine. The lesson: score the weights you will ship, not the ones you train.

**Not a state of the art claim.** The comparison against the DiffFuSR baseline on the shared OpenSR-test benchmark has not been run yet. Until it is, these numbers show that the pipeline is correct and learning, nothing more.

## Engineering choices

- One A100, used carefully: bf16, gradient checkpointing, gradient accumulation, EMA, checkpoints to cloud storage so a pre-emption costs at most N steps.
- A deterministic, hash based train/validation split that stays stable as the dataset grows. It survived a 3× growth from 2,851 to 8,851 tiles with the original 270 validation tiles unchanged.
- Training data choices that keep a commercial path open: NAIP is public domain; research only data is kept separate.
- Evaluation planned on PSNR, SSIM, LPIPS and spectral angle, plus hallucination metrics on a Thai test set.

## Why PSNR is not enough

PSNR rewards a safe, blurry answer. A diffusion model that draws a crisp but wrong roof edge can lose to a plain bicubic upsample, and one that invents a convincing road can look better to a person than it should. So the plan asks four separate questions:

| Question | Metric |
|---|---|
| Is it close to the reference, pixel by pixel? | PSNR, SSIM |
| Does it look like real imagery? | LPIPS |
| Did the land keep its true colours? | spectral angle, and downsampling back to 10 m |
| Did it invent something? | hallucination metrics on the test set |

## Limitations and next steps

- Stage B (band fusion) and distillation are designed but not yet trained.
- The DiffFuSR baseline on OpenSR-test still has to be run before any comparison is claimed.
- Fine-tuning for Thailand needs high resolution Thai reference imagery, for example THEOS-2 through GISTDA, which requires a data sharing agreement.
- 40,000 steps is well short of the planned 200,000 for Stage A.

## Credits

Designed and built by Teerathap Yaisungnoen. Builds on ideas from satlas-super-resolution and DiffFuSR, and uses the SEN2NAIP dataset.

## License

Text and figures in this repository: CC BY 4.0.
