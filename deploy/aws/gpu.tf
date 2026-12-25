# IXTIYORIY va qimmat: videokartali server. Ichida vLLM, uning ichida o'zimiz o'rgatgan LLM.
#   terraform apply -var gpu=true      yoqadi
#   terraform apply                    o'chiradi, asosiy serverga tegmaydi
variable "gpu" { default = false }

data "aws_ssm_parameter" "gpu_image" { # NVIDIA drayveri va Docker oldindan o'rnatilgan Ubuntu
  count = var.gpu ? 1 : 0
  name  = "/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-24.04/latest/ami-id"
}

resource "aws_instance" "gpu" {
  count                                = var.gpu ? 1 : 0
  ami                                  = data.aws_ssm_parameter.gpu_image[0].insecure_value
  instance_type                        = "g6.xlarge" # bitta NVIDIA L4, 24 GB. Tokioda soatiga 1,17 dollar
  iam_instance_profile                 = aws_iam_instance_profile.server.name
  vpc_security_group_ids               = [aws_security_group.server.id]
  instance_initiated_shutdown_behavior = "terminate" # o'zi o'chsa, butunlay yo'qoladi: puli ham to'xtaydi
  user_data                            = <<-EOT
    #!/bin/bash
    shutdown -h +180                                          # unutib qo'ysangiz ham, 3 soatdan keyin o'chadi
    command -v aws || snap install aws-cli --classic
    aws s3 cp --recursive s3://${aws_s3_bucket.box.bucket}/model /opt/model
    until docker info > /dev/null 2>&1; do sleep 2; done
    docker run -d --name vllm --gpus all --ipc=host -p 127.0.0.1:8000:8000 -v /opt/model:/model \
      vllm/vllm-openai:v0.35.0 --model /model --served-model-name defect-llm --max-model-len 4096 \
      --default-chat-template-kwargs '{"enable_thinking": false}'
  EOT
  root_block_device {
    volume_size = 150 # tayyor Ubuntu'ning o'zi 100 GB ga yaqin joy so'raydi
    volume_type = "gp3"
    encrypted   = true
  }
  metadata_options { http_tokens = "required" }
}

output "gpu" { value = one(aws_instance.gpu[*].id) }
