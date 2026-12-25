# Hierarchical Representation-Conditioned Latent Diffusion for Label-Free ImageNet Generation

**Plan, then paint: an image generator that decides what to draw by itself, then draws it from only 256 numbers.**

Image generators are usually told what to make, through a class label or a text prompt. This one gets neither. It first *imagines* a scene, then what belongs in each part of it, and only then paints the picture. It learned from 1.28 million ImageNet photos without reading a single label.

![Each row is one imagined plan, painted eight times](assets/one_plan_many_pictures.png)

**Each row is one plan the model invented, painted eight times.** Nobody asked for a building, a bus or a branch. The plan fixes what the picture is about, and the painter varies the details. These are the first six plans from a fixed random seed, not a selection, with autoguidance on.

> **Status: in progress (December 2026).** The method works and every score here is measured. The pictures come from a short 40,000-step run. A larger 300,000-step run is next, and its final 50,000-image scores will be added here.

## What is different here

**1. It plans before it paints.** [RCG](https://arxiv.org/abs/2312.03701) showed that a generator can replace human labels with one self-made summary of an image. This project takes that a step further. The model imagines the whole scene first, then writes a separate note for each of the four quarters that fits that scene. Each note is placed on its own corner of the canvas, so the model knows *what* to draw and *where*.

**2. The canvas is tiny on purpose.** A 64x64 image has 12,288 values. Here it is squeezed into **256, which is 48x fewer**. The usual fix for a hard problem is a bigger latent. This project keeps the latent small and makes everything around it smarter.

**3. The compressed space is built to be generated, not just decoded.** A very small latent can be accurate and still be nearly impossible to generate. So the autoencoder is trained to keep it smooth, to give each position a recognisable meaning, and to forgive small mistakes by the generator.

**4. It learns from its younger self.** An early snapshot of the same model shows which way is "worse", and sampling moves the other way ([autoguidance](https://arxiv.org/abs/2406.02507)). This sharpens pictures without labels.

```mermaid
flowchart LR
    A[Random noise] --> B[Imagine the scene]
    B --> C[Imagine each of<br/>the four regions]
    C --> D[Paint a 4x8x8 latent<br/>256 numbers]
    D --> E[Decode to a<br/>64x64 image]
```

## Does planning help?

Yes, at each step. The same generator was trained three times on the same latents for the same number of steps. Only the plan changed. Lower FID is better.

| What the painter is given | FID | FID with autoguidance |
|---|---|---|
| Nothing | 21.62 | 19.33 |
| A plan for the whole scene | 17.99 | 15.26 |
| **A plan for the scene and its four regions** | **17.04** | **14.87** |

Planning the scene and its regions lowers FID by **21%**, or **23%** when both sides use autoguidance.

## What the small canvas buys

The same UNet design was timed on three canvas sizes, on one RTX A4000.

| Canvas | Values per image | Training speed | Sampling speed | Training memory per image |
|---|---|---|---|---|
| **This project** | **256** | **983 images/s** | **42.8 images/s** | **16 MB** |
| 4x larger latent | 1,024 | 266 images/s | 11.8 images/s | 73 MB |
| Raw pixels | 12,288 | 28 images/s | 1.3 images/s | 846 MB |

That is about **36x faster training and 34x faster sampling than working on pixels**, which puts ImageNet-scale experiments within reach of a few workstation GPUs. The decoder is 24.8 MB at 16-bit.

## How good is the compression?

Rebuilding 50,000 training photos from their 256 numbers now gives a reconstruction FID of **5.07** (6.12 on validation photos). It began at 10.23 and fell with longer training. The generation scores above use an earlier version of the autoencoder (7.50), so the next run starts from a better one.

## More samples

![72 generated images](assets/samples.png)

72 generated images in a row from one fixed-seed batch, without guidance. Simple scenes, animals and objects often work. Faces, hands and text do not yet.

## Run it

```bash
pip install -r requirements.txt
pytest tests          # CPU, no downloads

python -m latent64.train_autoencoder --images data/train64.npy --out runs/ae
python -m latent64.prepare --images data/train64.npy --autoencoder runs/ae/last.pt --moco data/mocov3_vitb.pt --out runs/data
python -m latent64.train_planner --data runs/data --out runs/planner
torchrun --nproc_per_node 3 -m latent64.train_painter --data runs/data --out runs/painter
python -m latent64.generate --autoencoder runs/ae/last.pt --planner runs/planner --painter runs/painter/step_0300000.pt --guide runs/painter/step_0020000.pt --out samples
```

- `train64.npy` holds the ImageNet training images as 8-bit values with shape (N, 64, 64, 3). ImageNet is not included.
- `mocov3_vitb.pt` is the base encoder of the released [MoCo v3](https://github.com/facebookresearch/moco-v3) ViT-B checkpoint, saved as a state dict with the `module.base_encoder.` prefix removed.
- Trained weights are not included.

| File | Role |
|---|---|
| `latent64/planner.py` | The planner and the painter that follows it |
| `latent64/autoencoder.py`, `losses.py` | The 256-number canvas and what makes it easy to generate |
| `latent64/features.py` | Self-supervised descriptions of the scene and its regions |
| `latent64/train_*.py`, `prepare.py`, `generate.py` | The five steps above |
| `results/` | Every number on this page |

## Reading the numbers fairly

- Generation FID uses 10,000 images against statistics of the full training set. It runs higher than a 50,000-image score, so do not compare it with published results. Each row is one training run, and the guidance setting was chosen on the same metric.
- "Label-free" means that no human labels are used to train or sample the generator. The helper networks MoCo v3 and DINOv2 are self-supervised, and DINOv2 saw images outside ImageNet. The perceptual loss (LPIPS) uses a VGG network that was pretrained with ImageNet labels.
- 48x counts values. Stored at 16-bit, the latent is 24x smaller in bytes than the 8-bit image.
- The plan itself is 512 generated numbers that guide the painter. The decoder sees only the 256-number latent.
- Speeds cover the diffusion UNet alone, with 63 evaluations per image. The planner, guidance and decoder add to that.
- This code is a clean rewrite of the research scripts. The rewritten encoder, decoder and painter give exactly the same outputs as the originals with the trained weights, and all five steps were run end to end on a tiny sample. The full training has not been repeated with it. The autoencoder scores come from training in several stages, which the script simplifies into one schedule.

## Author

**Rounak Mazumder**, M.Sc. Computing Science, University of Alberta.

## References

- Li et al., *Return of Unconditional Generation: A Self-supervised Representation Generation Method* (RCG), 2024
- Karras et al., *Elucidating the Design Space of Diffusion-Based Generative Models* (EDM), 2022
- Karras et al., *Guiding a Diffusion Model with a Bad Version of Itself* (autoguidance), 2024
- Chen et al., *An Empirical Study of Training Self-Supervised Vision Transformers* (MoCo v3), 2021
- Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision*, 2023
- Yao et al., *Reconstruction vs. Generation* (VA-VAE), 2025
- Skorokhodov et al., *Improving the Diffusability of Autoencoders*, 2025
