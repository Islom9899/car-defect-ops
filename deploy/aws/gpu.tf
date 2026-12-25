# OPTIONAL and expensive: a server with a GPU. It runs vLLM with the LLM we fine-tuned.
#   terraform apply -var gpu=true      switches it on
#   terraform apply                    switches it off, the main server is not touched
variable "gpu" { default = false }

data "aws_ssm_parameter" "gpu_image" { # Ubuntu with NVIDIA driver and Docker already installed
  count = var.gpu ? 1 : 0
  name  = "/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-24.04/latest/ami-id"
}

resource "aws_instance" "gpu" {
  count                                = var.gpu ? 1 : 0
  ami                                  = data.aws_ssm_parameter.gpu_image[0].insecure_value
  instance_type                        = "g6.xlarge" # one NVIDIA L4, 24 GB. $1.17 per hour in Tokyo
  iam_instance_profile                 = aws_iam_instance_profile.server.name
  vpc_security_group_ids               = [aws_security_group.server.id]
  instance_initiated_shutdown_behavior = "terminate" # after its shutdown it disappears completely, and so does the bill
  user_data                            = <<-EOT
    #!/bin/bash
    shutdown -h +180                                          # even if you forget it, it switches off after 3 hours
    command -v aws || snap install aws-cli --classic
    aws s3 cp --recursive s3://${aws_s3_bucket.box.bucket}/model /opt/model
    until docker info > /dev/null 2>&1; do sleep 2; done
    docker run -d --name vllm --gpus all --ipc=host -p 127.0.0.1:8000:8000 -v /opt/model:/model \
      vllm/vllm-openai:v0.35.0 --model /model --served-model-name defect-llm --max-model-len 4096 \
      --default-chat-template-kwargs '{"enable_thinking": false}'
  EOT
  root_block_device {
    volume_size = 150 # the image itself needs almost 100 GB
    volume_type = "gp3"
    encrypted   = true
  }
  metadata_options { http_tokens = "required" }
}

output "gpu" { value = one(aws_instance.gpu[*].id) }
