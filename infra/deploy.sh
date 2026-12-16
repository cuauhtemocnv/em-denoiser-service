#!/usr/bin/env bash
# Build the image, push it to ECR and point the Lambda function at it.
# Needs Docker, Terraform and the AWS CLI, with credentials already configured.
set -euo pipefail
cd "$(dirname "$0")"

export AWS_REGION="${AWS_REGION:-eu-north-1}"
export TF_VAR_region="$AWS_REGION"
export TF_VAR_image_tag="${1:-$(git rev-parse --short HEAD)}"

terraform init
terraform apply -target=aws_ecr_repository.api
repo=$(terraform output -raw repository_url)

aws ecr get-login-password | docker login --username AWS --password-stdin "${repo%%/*}"
# Lambda does not accept the attestation files that buildx adds by default.
docker build --platform linux/amd64 --provenance=false -t "$repo:$TF_VAR_image_tag" ..
docker push "$repo:$TF_VAR_image_tag"

terraform apply
