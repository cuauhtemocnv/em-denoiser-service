# EM denoiser service

A denoising model for **simulated** electron-microscopy-style images, quantized to int8 and served with FastAPI. It builds on [EM-Circle-Denoiser](https://github.com/cuauhtemocnv/EM-Circle-Denoiser).

The model takes three noisy frames of a circle, with random triangles as distractors, and returns the clean circle. It has not been trained or tested on real microscope images.

![Examples](docs/examples.png)

## Results

300 simulated test images, one thread of an Intel laptop CPU, median latency:

| Model | PSNR (dB) | SSIM | IoU | Size | 128×128 | 512×512 |
|---|---|---|---|---|---|---|
| Mean of 3 frames | 17.5 | 0.21 | 0.882 | | | |
| Original, float32 | 18.7 | 0.91 | 0.883 | 208 KB | 1.6 ms | 27 ms |
| Original, int8 | 18.7 | 0.92 | 0.885 | 61 KB | 1.6 ms | 27 ms |
| U-Net, float32 | 23.7 | 0.92 | 0.947 | 2702 KB | 10.8 ms | 181 ms |
| **U-Net, int8** | 23.7 | 0.88 | 0.947 | 727 KB | 7.4 ms | 125 ms |

- Quantization makes the U-Net about 1.45 times faster and 3.7 times smaller. IoU and PSNR are unchanged, but SSIM drops from 0.92 to 0.88.
- Quantization makes the original network smaller but not faster.
- The U-Net is more accurate than the original network, but several times slower.
- I lengthened the U-Net training after seeing a low SSIM on these test images, so its scores may be slightly optimistic.

## Run it

```bash
pip install -e ".[train,dev]"
uvicorn em_denoiser.api:app --port 8080
curl -F files=@a.png -F files=@b.png -F files=@c.png "localhost:8080/denoise?precision=int8" -o clean.png
```

Interactive documentation is at `/docs`. With Docker: `docker build -t em-denoiser . && docker run -p 8080:8080 em-denoiser`

## Reproduce the models

```bash
python scripts/train.py --arch original --epochs 10 && python scripts/quantize.py --arch original
python scripts/train.py && python scripts/quantize.py
python scripts/benchmark.py
pytest
```

## Deploy to AWS

`infra/deploy.sh` builds the image, pushes it to ECR and runs it on AWS Lambda using Terraform. The URL accepts only signed requests from your AWS account. Deploying can cost money; `terraform destroy` removes everything.
